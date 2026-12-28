// Measured on a B300, 24 December 2026, fp16, ms a launch with 16 / 32 squares (before: lines::flow in flow.cu): 128 channels .032/.062 (.046/.083), with what goes past .045/.082 (.057/.102); 256 channels .031/.054 (.046/.079), with what goes past .032/.063 (.047/.091), SiLU .030/.053 (.046/.078), SiLU and an addition .032/.060 (.047/.082)
// The flat 3x3 layers with 128 and 256 channels (as many out as in), for Blackwell cards. The same step and the same call as flowx in flow.cu: average and bend the numbers on the way in (what goes past a block is added before the bend, and the bent numbers are kept), multiply, add what is still to be added, round once, write, take the averages of the answer.
// One block a compute unit stays and goes from region to region: 16 lines x 32 places with 128 channels, 16 x 16 with 256, all answers at once, so that a region fills the whole memory of the matrix unit. Four kinds of threads work at the same time: loaders lay down 16 inputs of every place of the region and its neighbours, one brings the weights,
// one does nothing but start matrix instructions, and readers take the answers out of the unit's memory, add, round and write them straight from their registers. The last two runs of 16 inputs and the first two of the next region are done for one half of the region first, then for the other: so the unit goes on while the readers read.
// Different from the first version (old/wide.cu), after its clocks: 1. the averages' way through shared memory is spread over all 8 columns; 2. the unit keeps the weights of an instruction for the tiles beside it instead of reading them again; 3. two runs by halves at a change of region, not one; 4. no division by run-time numbers and one fence for all bells at the start; 5. 16 warps instead of 19, so that every thread has 128 registers and nothing goes to the stack.
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static int units(){ return 3; }
DEV U8 anew(U8 v){ return v; } DEV U4 anew4(U4 v){ return v; }
static U8 emu_stay=~0ull;                                                       // the stand-in checks that the weights used again are those of the instruction before
DEV void stay_first(U4 c,U8 a,U8 b,U4 id,bool keep){ emu_stay=b; unit(c,a,b,id,keep); }
DEV void stay_again(U4 c,U8 a,U8 b,U4 id,bool keep){ if(emu_stay!=b){ fprintf(stderr,"emu: other weights than the ones kept\n"); abort(); } unit(c,a,b,id,keep); }
DEV void bar_alone(U8*b,U4 phase){ const int w=emu::cur/32; while(((Bell*)b)->phase==(phase&1)) emu::yield(5); emu_knows[w]=max(emu_knows[w],emu_bell((Bell*)b)); }          // one lane waits, not its warp
DEV void bell_new(U8*b,int n=1){ bar_new(b,n); } DEV void bells_new(){}
#define SHM(n) char*const n=emu_shm;
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
// the unit keeps the weights of this instruction, or works with the kept ones again: they are then read from shared memory only once.
#define KEPT(op) asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.ws.cta_group::1.kind::f16.collector::b0::" #op " [%0], %1, %2, %3, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep))
DEV void stay_first(U4 c,U8 a,U8 b,U4 id,bool keep){ KEPT(fill); } DEV void stay_again(U4 c,U8 a,U8 b,U4 id,bool keep){ KEPT(use); }
DEV U8 anew(U8 v){ U8 r; asm volatile("mov.b64 %0, %1;":"=l"(r):"l"(v)); return r; }                  // the same number, but the compiler doesn't know: it then works addresses out where they are used instead of keeping all of them
DEV U4 anew4(U4 v){ U4 r; asm volatile("mov.u32 %0, %1;":"=r"(r):"r"(v)); return r; }
DEV void bell_new(U8*b,int n=1){ asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(where(b)),"r"(n):"memory"); } DEV void bells_new(){ asm volatile("fence.mbarrier_init.release.cluster;":::"memory"); }          // one fence for all of them
#define bar_alone bar_wait
#define SHM(n) extern __shared__ __align__(128) char n[];
#endif
// for measuring: where each kind of threads spends its time (one thread of each warp counts)
#ifdef CLOCKS
#define CLOCK(n) U4 tick_[n]={}; U4 last_=clock();
#define TICK(i) { const U4 n_=clock(); tick_[i]+=n_-last_; last_=n_; }
#define WAITED(i,...) { const U4 a_=clock(); __VA_ARGS__; tick_[i]+=clock()-a_; }
#define TELL(role) for(int i_=0;i_<8;++i_) atomicAdd(((unsigned long long*)over)+64+(blockIdx.x*4+(role))*8+i_,(unsigned long long)tick_[i_]);      // every block in a place of its own: `over` must then hold 64+148*32 numbers of 64 bits
#else
#define CLOCK(n)
#define TICK(i)
#define WAITED(i,...) { __VA_ARGS__; }
#define TELL(role)
#endif
// totals: a sum in 64 bits (* 2^16), a sum of squares (* 2^32)
#ifdef EMU
DEV I8 fix16(float u){ return (I8)llrintf(u*65536.f); }
DEV U8 fix32(float q){ const float h=floorf(q); return ((U8)h<<32)|(U8)llrintf((q-h)*4294967296.f); }
static float emu_give[1024][32];
template<int S_> DEV void fold_(float*v){ const int t=threadIdx.x; const bool up=t&S_; for(int k=0;k<S_;++k) emu_give[t][k]=up?v[k]:v[k+S_]; emu::yield(2); for(int k=0;k<S_;++k) v[k]=(up?v[k+S_]:v[k])+emu_give[t^S_][k]; emu::yield(2); }
DEV float from_other(float v,int s){ const int t=threadIdx.x; emu_give[t][0]=v; emu::yield(2); const float r=emu_give[t^s][0]; emu::yield(2); return r; }
#else
DEV I8 fix16(float u){ const float h=rintf(u); return ((I8)__float2int_rn(h)<<16)+__float2int_rn((u-h)*65536.f); }          // |u| below 2^31
DEV U8 fix32(float q){ const float h=floorf(q); return ((U8)__float2uint_rn(h)<<32)|__float2uint_rn((q-h)*4294967296.f); }     // 0 <= q < 2^32
template<int S_> DEV void fold_(float*v){ const bool up=threadIdx.x&S_;          // lanes with bit S_ keep the upper half of their numbers, the others the lower: afterwards half as many, each with two lanes' sum
  UNROLL
  for(int k=0;k<S_;++k){ const float give=up?v[k]:v[k+S_]; v[k]=(up?v[k+S_]:v[k])+__shfl_xor_sync(0xffffffffu,give,S_); } }
DEV float from_other(float v,int s){ return __shfl_xor_sync(0xffffffffu,v,s); }
#endif
// division by a number known only at run time costs a warp hundreds of clocks: the host hands over 2^32/d+1 (0: d is 1). Right as long as i*d stays below 2^32
static U4 turned(U4 d){ return d==1?0:(U4)(0x100000000ull/d)+1; } DEV int by(int i,U4 m){ return m?(int)(((U8)(U4)i*m)>>32):i; }
// how an array lies, in pieces of 16 bytes: from place to place, from one block of 16 channels to the next, from square to square. A place's channels lie side by side, or in blocks of 16 channels, each a whole picture
struct Lay{ U4 place,block,square; };
struct Wide{ int H,W,B,Gb,rx,ry,items,skip,gs; U4 mx,my,mb; Lay x,r,u,s,y; };   // ry x rx regions a square; gs: 2^gs channels a group of the averages of X
struct Spot{ int s,y0,x0; };
template<int V_> struct Int{ static const int v=V_; };
static const size_t MOST=232448;                                                // bytes of shared memory a block can get
#ifndef STAY
#define STAY 1                                                                  // 0: the unit reads the weights from shared memory for every instruction
#endif
// 128*HH channels: KX tiles of 16 lines x 8 places side by side in a region, 4 sets of 128 answers. BN buffers for 16 inputs of all places; weights: a piece holds 3 of the 9 neighbours for all answers, three pieces a run, WB of them in shared memory (two runs at least, for the change of region; a piece takes 1,500 to 3,500 clocks to arrive).
// AW warps read, CW channels each, LW warps load. PER: channels a group of the answer's averages (1 or 16)
template<int HH,int PER> struct Plan{ static const int C=128*HH,CI=C/16,KX=4/HH,TX=8*KX,BW=TX+2,BOX=BW*18,NA=BOX*32,BN=3,UB=3*C*32,WB=HH==1?8:6,AW=8,CW=64,NW=CW/16,LW=6,AT=AW*32,LT=LW*32,TH=AT+LT+64,
    NK=CW/16,NN=PER==1?HH*NK:1,QW=PER==1?CW*64:128; static const size_t BYTES=(size_t)BN*NA+(size_t)WB*UB+AW*QW+C*8+8*(2*BN+2*WB+5); };
template<class T,int ACT,bool RES,bool ADD,int HH,int PER> __global__ void __launch_bounds__(Plan<HH,PER>::TH,1) wide(Wide l,Norm o,const uint4*__restrict__ X,const uint4*__restrict__ R,const I8*__restrict__ Px,const char*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,uint4*__restrict__ U,I8*__restrict__ P,int*over){
  SHM(shm) typedef Plan<HH,PER> G; static const int C=G::C,CI=G::CI,KX=G::KX,TX=G::TX,BW=G::BW,BOX=G::BOX,NA=G::NA,BN=G::BN,UB=G::UB,WB=G::WB,AW=G::AW,CW=G::CW,NW=G::NW,LW=G::LW,AT=G::AT,LT=G::LT,NK=G::NK,NN=G::NN,QW=G::QW;
  static_assert(PER==1||(PER==16&&HH==2),"groups of 16 channels only with 256");
  CLOCK(8)
  const int t=threadIdx.x,w=t/32,i0=by(blockIdx.x*l.items,l.mb),i1=by((blockIdx.x+1)*l.items,l.mb);
  char*const B=shm+BN*NA,*const qa=B+WB*UB; float2*const ab=(float2*)(qa+AW*QW); U8*const full=(U8*)(ab+C),*const empty=full+BN,*const got=empty+BN,*const used=got+WB,*const done=used+WB,*const freed=done+2; U4*const tmp=(U4*)(freed+2);
#ifdef CLOCKS
  const int skip=l.skip;                                                        // 1 loaders do nothing, 2 readers, 4 the matrix unit, 8 the weights
#else
  static const int skip=0;
#endif
  auto spot=[&](int i){ Spot p; const int q=by(i,l.mx); p.x0=(i-q*l.rx)*TX; p.s=by(q,l.my); p.y0=(q-p.s*l.ry)*16; return p; };
  auto next=[&](Spot&p){ if((p.x0+=TX)<l.W) return; p.x0=0; if((p.y0+=16)<l.H) return; p.y0=0; ++p.s; };
  auto base=[&](const Lay&a,const Spot&p){ return (U4)p.s*a.square+(U4)(p.y0*l.W+p.x0)*a.place; };
  if(w<AW){                                                                     // ---- readers: 4 warps see the 128 places of a tile, AW/4 teams share the channels: CW numbers of one place in every lane
    const int g=w>>2,q4=w&3,e=t&31,row=q4*32+e; const U4 yx=(U4)((row>>3)*l.W+(row&7)),qw=fixed_at(qa)+w*QW; U4 r[2][CW/2]; float tot[NN]; U4 ph=0;
    const U4 yc=yx*l.y.place+(U4)(g*NW)*l.y.block,sc_=ADD?yx*l.s.place+(U4)(g*NW)*l.s.block:0; auto off=[&](const Lay&a,U4 own,int s){ return own+(U4)(s/HH*8)*a.place+(U4)(s%HH*8)*a.block; };          // where a lane's numbers of set s lie in a region: tile s/HH, half s%HH of the channels
    auto none=[&](){
      UNROLL
      for(int k=0;k<NN;++k) tot[k]=0; };
    auto ask=[&](int z,U4 at){ U4 f=anew4(at);
      UNROLL
      for(int n=0;n<NW;++n){ get32(r[z]+n*8,S+f); f+=l.s.block; } };
    // the averages of a half (two sets). A channel by itself: the numbers go once through shared memory, 8 channels at a time, so that every lane gets 8 places of 8 channels to add up, and two rounds of handing over make it all 32 places of the warp: then a lane has the sums (or squares: bit 3) of NK channels.
    // The pieces lie so (the ^) that the 32 lanes of an access are spread evenly over the 8 columns of shared memory: all in one column take 8 times as long. Groups of 16 channels: each lane adds its own numbers up, and the rounds leave lane i % 16 with one sum or sum of squares
    const bool sq=e>>3&1; const int cg=(e&3)|(e>>4&1)<<2,pl=e>>2&3;
    const U4 wr=qw+(e>>3)*128+(e&7)*16,rd=qw+cg*512+pl*128+cg*16;
    auto count=[&](){
      if(PER==1){ float u[HH][16];
        UNROLL
        for(int h=0;h<HH;++h)
          UNROLL
          for(int k=0;k<16;++k) u[h][k]=0;
        UNROLL
        for(int z=0;z<2;++z){ const U4*const v=r[z]; float*const a_=u[z%HH]; if(z) warp_meet();
          UNROLL
          for(int k=0;k<8;++k) sh_put(wr^(k*16),k*512,make_uint4(v[4*k],v[4*k+1],v[4*k+2],v[4*k+3]));
          warp_meet();
          UNROLL
          for(int i=0;i<8;++i){ const uint4 x=sh_get(rd^(i*16),0); const U4 x4[4]={x.x,x.y,x.z,x.w};
            UNROLL
            for(int k=0;k<8;++k){ const float a=k&1?hi<T>(x4[k/2]):lo<T>(x4[k/2]); a_[k]+=a; a_[8+k]=__fmaf_rn(a,a,a_[8+k]); } } }
        UNROLL
        for(int h=0;h<HH;++h) fold_<8>(u[h]);
        UNROLL
        for(int h=0;h<HH;++h) fold_<4>(u[h]);
        UNROLL
        for(int k=0;k<NN;++k) tot[k]+=u[k/NK%HH][k%NK]; }
      else{ static const int NS=2*NW; float u[2*NS];
        UNROLL
        for(int k=0;k<2*NS;++k) u[k]=0;
        UNROLL
        for(int z=0;z<2;++z)
          UNROLL
          for(int k=0;k<CW;++k){ const U4 v=r[z][k/2]; const float a=k&1?hi<T>(v):lo<T>(v); const int j=z*NW+k/16; u[j]+=a; u[NS+j]=__fmaf_rn(a,a,u[NS+j]); }
        fold_<8>(u); fold_<4>(u); fold_<2>(u); fold_<1>(u); tot[0]+=u[0]+from_other(u[0],16); } };
    // a region's sums of the team's 4 warps together, as whole numbers added to the square's: no number, an endless one or a sum of squares of 2^30 and more is counted for this square
    auto hand=[&](int s){ warp_meet();
      UNROLL
      for(int j=0;j<NN;++j) ((float*)(qa+w*QW))[j*32+e]=tot[j];
      meet(2,AT); U4 bad=0;
      UNROLL
      for(int i=0;i<(NN+3)/4;++i){ const int j=PER==1?q4+4*i:0; if(j<NN&&(PER==1||(q4==0&&e<4*NW))){ float z=0;
          UNROLL
          for(int f=0;f<4;++f) z+=((const float*)(qa+(g*4+f)*QW))[j*32+e];
          const int ch=PER==1?(j/NK)*128+g*CW+cg*8+(e>>2&1)*4+j%NK:(e>>2&1)*8+g*NW+(e&3); I8*const d=P+((size_t)s*l.Gb+ch)*3;
          if(!sq) atomicAdd((U8*)d,(U8)fix16(z)); else{ const U8 q=fix32(z); bad|=!(z<1073741824.f); atomicAdd((U8*)d+1,(U8)(U4)q); atomicAdd((U8*)d+2,q>>32); } } }
      if(bad) atomicAdd(over+s,1); none(); };
    none(); Spot p=spot(i0),nx=p; next(nx); U4 yb=base(l.y,p),sb=ADD?base(l.s,p):0; if(ADD&&i0<i1&&!(skip&2)){
      UNROLL
      for(int z=0;z<2;++z) ask(z,sb+off(l.s,sc_,z)); }
    __syncthreads(); const U4 cb=*tmp+g*CW+((U4)(q4*32)<<16);
    for(int it=i0;it<i1;++it){ const bool more=it+1<i1; const U4 sn=ADD&&more?base(l.s,nx):0;
      UNROLL
      for(int k=0;k<2;++k){ TICK(0) bar_wait(done+k,ph); unit_seen(); TICK(1) if(!(skip&2)){
          UNROLL
          for(int z=0;z<2;++z){ U4*const v=r[z]; const U4 c=cb+(k*2+z)*128;       // first both sets out of the unit's memory, so that the next region can begin
            UNROLL
            for(int n=0;n<NW;++n){ float f[16]; tm_read<16>(f,c+n*16); tm_ready(); if(ADD)
                UNROLL
                for(int j=0;j<8;++j){ const U4 y=v[n*8+j]; f[2*j]+=lo<T>(y); f[2*j+1]+=hi<T>(y); }
              UNROLL
              for(int j=0;j<8;++j) v[n*8+j]=pack<T>(f[2*j],f[2*j+1]); } } }
        unit_free(); warp_meet(); if(e==0) bar_arrive(freed+k);
        TICK(2) if(!(skip&2)){ if(k==0&&it>i0) meet(2,AT);                       // nobody reads the last region's sums any more
          UNROLL
          for(int z=0;z<2;++z){ U4 to=anew4(yb+off(l.y,yc,k*2+z));
            UNROLL
            for(int n=0;n<NW;++n){ put32(Y+to,r[z]+n*8); to+=l.y.block; } }
          TICK(3) count(); if(ADD){
            UNROLL
            for(int z=0;z<2;++z){ if(k==0) ask(z,sb+off(l.s,sc_,z+2)); else if(more) ask(z,sn+off(l.s,sc_,z)); } } }
        TICK(4) }
      if(!(skip&2)) hand(p.s);
      TICK(5) ph^=1; p=nx; next(nx); yb=base(l.y,p); sb=sn; }
    if(e==0){ TELL(1) } }
  else if(w<AW+LW){ const int tl=t-AT,h=tl&1;                                   // ---- loaders: 16 inputs of every place of the region and its neighbours, averaged and bent; zeros outside the picture. A thread does 8 of the 16 inputs of KL places; what it needs for the next 16 is asked for as soon as these are laid down
    static const int ST=LT/2,KL=(BOX+ST-1)/ST; const U4 to=fixed_at(shm)+(h*BOX+(tl>>1))*16,abf=fixed_at(ab)+h*64; int pl[KL]; U4 there=0,up=0,down=0,left=0,right=0; uint4 v[KL],r[RES?KL:1];
    UNROLL
    for(int k=0;k<KL;++k){ const int i=(tl>>1)+k*ST,ly=i/BW-1,lx=i%BW-1; pl[k]=ly*l.W+lx; there|=(U4)(i<BOX)<<k; up|=(U4)(ly<0)<<k; down|=(U4)(ly>=16)<<k; left|=(U4)(lx<0)<<k; right|=(U4)(lx>=TX)<<k; }
    const U4 own=there&~(up|down|left|right);
    auto look=[&](const Spot&p){ U4 in=skip&1?0:there; if(p.y0==0) in&=~up; if(p.x0==0) in&=~left; if(p.y0+16>=l.H) in&=~down; if(p.x0+TX>=l.W) in&=~right; return in; };
    auto ask=[&](U4 xb,U4 rb,U4 in){ if(!(skip&1)){
        UNROLL
        for(int k=0;k<KL;++k){ const int j=in>>k&1?pl[k]:0; v[k]=get16(X+(xb+(U4)(j*(int)l.x.place))); if(RES) r[RES?k:0]=get16(R+(rb+(U4)(j*(int)l.r.place))); } } };          // (places outside the picture ask for the region's first one: so nobody has to wait for a branch)
    auto table=[&](int s){ for(int i=tl;i<C;i+=LT){ float a=1,b=0; if(Px){ float q,m; const float g_=o.g[i],b_=o.b[i]; finish(Px+((size_t)s*o.G+(i>>l.gs))*3,o.N,o.cv,o.cm,o.eps,q,m); a=q*g_; b=__fmaf_rn(a,-m,b_); } ab[i]=make_float2(a,b); } meet(1,LT); };
    Spot p=spot(i0),nx=p; next(nx); U4 xb=base(l.x,p)+h,rb=RES?base(l.r,p)+h:0,ub=RES?base(l.u,p)+h:0,in=look(p),xn=0,rn=0,ni=0,ph=1; int bf=0,n=0; if(i0<i1) ask(xb,rb,in); table(p.s); TICK(5) __syncthreads(); TICK(6)
    for(int it=i0;it<i1;++it){ const bool more=it+1<i1; if(more){ xn=base(l.x,nx)+h; if(RES) rn=base(l.r,nx)+h; ni=look(nx); }
      for(int c=0;c<CI;++c,++n){ float a[8],b[8]; TICK(0)
        UNROLL
        for(int k=0;k<4;++k){ const uint4 q=sh_get(abf+c*128,k*16); a[2*k]=__uint_as_float(q.x); b[2*k]=__uint_as_float(q.y); a[2*k+1]=__uint_as_float(q.z); b[2*k+1]=__uint_as_float(q.w); }
        const U4 A=to+bf*NA; TICK(1) if(n>=BN) bar_wait(empty+bf,ph); TICK(2)
        UNROLL
        for(int k=0;k<KL;++k){ const uint4 x=v[k],y=r[RES?k:0]; const U4 x4[4]={x.x,x.y,x.z,x.w},y4[4]={y.x,y.y,y.z,y.w}; U4 d[4]; float f[8],s[8]; const U4 mask=in>>k&1?~0u:0u;
          UNROLL
          for(int i=0;i<4;++i){ f[2*i]=__fmaf_rn(a[2*i],lo<T>(x4[i]),b[2*i]); f[2*i+1]=__fmaf_rn(a[2*i+1],hi<T>(x4[i]),b[2*i+1]); if(RES) f[2*i]+=lo<T>(y4[i]),f[2*i+1]+=hi<T>(y4[i]); }
          if(ACT==1){                                                            // all e^x first, then all divisions: so they overlap
            UNROLL
            for(int i=0;i<8;++i) s[i]=two(f[i]*-1.44269504f);
            UNROLL
            for(int i=0;i<8;++i) s[i]=over1(1.f+s[i]); }
          UNROLL
          for(int i=0;i<8;++i) f[i]=ACT==1?f[i]*s[i]:bend<ACT>(f[i]);
          UNROLL
          for(int i=0;i<4;++i) d[i]=pack<T>(f[2*i],f[2*i+1])&mask;
          const uint4 z=make_uint4(d[0],d[1],d[2],d[3]); if(k+1<KL||(there>>k&1)) sh_put(A,k*ST*16,z); if(RES&&!(skip&1)&&(own>>k&1)) U[ub+(U4)(pl[k]*(int)l.u.place)+c*l.u.block]=z; }
        TICK(3) to_unit(); warp_meet(); if(t%32==0) bar_arrive(full+bf); if(++bf==BN) bf=0,ph^=1;
        xb+=l.x.block; if(RES) rb+=l.r.block; if(c+1<CI) ask(xb,rb,in); else if(more) ask(xn,rn,ni); TICK(4) }
      if(more){ if(Px&&nx.s!=p.s){ meet(1,LT); table(nx.s); } p=nx; next(nx); xb=xn; rb=rn; in=ni; if(RES) ub=base(l.u,p)+h; } }
    if(t%32==0){ TELL(0) } }
  else if(w==AW+LW){                             // ---- nothing but starting matrix instructions; before that the bells and the unit's memory
    tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<BN;++k) bell_new(full+k,LW),bell_new(empty+k); for(int k=0;k<WB;++k) bell_new(got+k),bell_new(used+k); for(int k=0;k<2;++k) bell_new(done+k),bell_new(freed+k,AW); bells_new(); }
    meet(3,64); TICK(0) __syncthreads(); TICK(1) const bool mul=!(skip&4),stream=!(skip&8); const U4 id=order<T>(C); const U8 A00=matrix(shm,BOX*16,BW*16),B00=matrix(B,C*16,128);
    if(elect()){ const U4 col=*tmp; int bf=0,left=(i1-i0)*CI,s0=0; U4 fp=0,sp=0;   // one thread starts everything: for each neighbour all tiles one after the other with the same weights
      auto slot=[&](int k){ return s0+k>=WB?s0+k-WB:s0+k; }; auto piece=[&](int k){ if(stream) WAITED(7,bar_alone(got+slot(k),s0+k>=WB?sp^1:sp)) };                // piece k from the beginning of this run is there
      // piece q of the weights (3 neighbours) for tiles ka..kb-1; mid0 and mid1 are what has to be waited for meanwhile, while there is still work in the unit's queue
      auto emit=[&](U8 A0_,U8 Bq_,int q,int ka,int kb,bool fresh,auto mid0,auto mid1){ const U8 A0=anew(A0_),Bq=anew(Bq_);          // anew: addresses are worked out here, not kept from an earlier group
        UNROLL
        for(int j=0;j<3;++j){
          UNROLL
          for(int k=ka;k<kb;++k){ const U8 at=A0+(U8)(q*BW+j+8*k),bt=Bq+(U8)(j*256*HH); const bool keep=!(fresh&&q==0&&j==0); if(mul){ if(!STAY) unit(col+k*C,at,bt,id,keep); else if(k==ka) stay_first(col+k*C,at,bt,id,keep); else stay_again(col+k*C,at,bt,id,keep); } }
          if(j==0) mid0(); if(j==1) mid1(); } };
      auto step=[&](int n){ bf+=n; if(bf>=BN) bf-=BN,fp^=1; s0+=3*n; if(s0>=WB) s0-=WB,sp^=1; left-=n; };          // n runs further
      auto inputs=[&](int n){ if(left>n) WAITED(0,bar_alone(full+(bf+n>=BN?bf+n-BN:bf+n),bf+n>=BN?fp^1:fp)) }; auto weights=[&](int n){ if(left>n) piece(3*n); };          // those of the n-th run from here, if there is one
      auto nothing=[&](){};
      auto run=[&](bool fresh){ const U8 A0=anew(A00+(U8)(bf*(NA/16)));          // 16 inputs for the whole region
        UNROLL
        for(int q=0;q<3;++q){ const U8 B0=B00+(U8)(slot(q)*(UB/16)); if(q<2) emit(A0,B0,q,0,KX,fresh,nothing,[&,q](){ piece(q+1); }); else emit(A0,B0,q,0,KX,fresh,[&](){ weights(1); },[&](){ inputs(1); }); bar_after(used+slot(q)); }
        bar_after(empty+bf); step(1); };
      // two runs at once, first for one half of the region, then for the other: at the end of a region the readers get the first half two half runs before the second, and at the beginning of the next the unit has work for as long in the columns they have read
      auto pair=[&](auto kind,int item){ static const bool FIRST=decltype(kind)::v==1; int b1=bf+1; if(b1==BN) b1=0; const U8 A0[2]={anew(A00+(U8)(bf*(NA/16))),anew(A00+(U8)(b1*(NA/16)))};
        UNROLL
        for(int g=0;g<2;++g){ if(FIRST){ bar_alone(freed+g,(U4)(item-1)&1); unit_seen(); }                                     // the readers are through with these columns
          UNROLL
          for(int u=0;u<2;++u){
            UNROLL
            for(int q=0;q<3;++q){ const U8 B0=B00+(U8)(slot(3*u+q)*(UB/16)); const bool fresh=FIRST&&u==0;
              if(g==0&&u*3+q<5) emit(A0[u],B0,q,0,KX/2,fresh,[&](){ if(q==2) inputs(1); },[&,u,q](){ piece(3*u+q+1); }); else if(g==1&&u==1&&q==2) emit(A0[u],B0,q,KX/2,KX,fresh,[&](){ weights(2); },[&](){ inputs(2); }); else emit(A0[u],B0,q,g*KX/2,(g+1)*KX/2,fresh,nothing,nothing);
              if(g==1){ bar_after(used+slot(3*u+q)); } }
            if(g==1){ bar_after(empty+(u?b1:bf)); } }
          if(!FIRST){ bar_after(done+g); } }
        step(2); };
      static_assert(WB>=6&&BN>=3,"two runs in shared memory"); if(left>0){ if(stream) bar_alone(got,0); TICK(5) bar_alone(full,0); TICK(6) }
      for(int it=i0;it<i1;++it){ TICK(3) if(it==i0){ run(true); run(false); } else pair(Int<1>(),it-i0); TICK(1) for(int c=2;c+2<CI;++c) run(false); TICK(2) pair(Int<2>(),0); }
      TICK(3) if(i1>i0)
        for(int g=0;g<2;++g) bar_alone(freed+g,(U4)(i1-i0-1)&1);
      TICK(4) TELL(2) }
    warp_meet(); tm_give(*tmp,512); }
  else{ meet(3,64); const bool me=elect()&&!(skip&8); int s=0,k=0,n=0; const int one=CI*3,all=(i1-i0)*one; U4 ph=1;          // ---- one thread brings the weights, a piece as soon as the unit is through with the one that lay there
    auto fetch=[&](){ bring_expect(got+s,UB); bring(B+s*(size_t)UB,V+(size_t)k*UB,UB,got+s); if(++k==one) k=0; if(++s==WB) s=0,ph^=1; ++n; };
    if(me)
      while(n<WB&&n<all) fetch();
    __syncthreads(); if(me)
      while(n<all){ bar_alone(used+s,ph); fetch(); } } }
// ---- handle: as flowx in flow.cu, C = CO = 128 or 256 channels, one layer (D = kd = 1), H and W multiples of 16 (W of 32 with 128 channels). -1: not a layer this step can do (then use flowx). Weights: [run of 16 inputs][neighbour][half][answer][8], all answers in one part. Asked with X = 0 it answers 1 (128 channels: as flowx) or 5 (256: as 1, but one part of 256 answers instead of two of 128)
// half: float16 (else bfloat16); act: 0, 1 (SiLU; S may be added to the answer), 2 (LeakyReLU; R may be added before the bend, U keeps the bent numbers); way: +16*skip; +256 X, +512 R, +1024 U, +2048 S, +4096 Y lie in blocks of 16 channels, otherwise with a place's channels side by side
struct Args{ ST q; Wide l; Norm o; const void*X,*R; const I8*Px; const void*V,*S; void*Y,*U; I8*P; int*over; };
template<class T,int ACT,bool RES,bool ADD,int HH,int PER> static int go(Args a){ typedef Plan<HH,PER> G; Wide&l=a.l; if(l.H%16||l.W%G::TX||G::C/l.Gb!=PER||G::C%l.Gb) return -1; if(!a.q&&!a.X) return HH==2?5:1; l.rx=l.W/G::TX; l.ry=l.H/16; const I8 all=(I8)l.B*l.ry*l.rx; if(G::BYTES>MOST||all>65536) return -1;
  l.items=(int)all; const int nb=min(units(),l.items); if((U8)l.items*nb*nb>>32) return -1; l.mx=turned(l.rx); l.my=turned(l.ry); l.mb=turned(nb);
  return launch(wide<T,ACT,RES,ADD,HH,PER>,nb,G::TH,G::BYTES,a.q,l,a.o,(const uint4*)a.X,(const uint4*)a.R,a.Px,(const char*)a.V,(const uint4*)a.S,(uint4*)a.Y,(uint4*)a.U,a.P,a.over); }
// for quick builds: -DONLY=bits. 1: 128 channels LeakyReLU, 2: with what goes past, 4: 256 LeakyReLU, 8: with what goes past, 16: 256 SiLU, 32: with an addition, 64: 128 and 256 unbent; 256: float16, 512: bfloat16
#ifndef ONLY
#define ONLY 1023
#endif
#define PICK(bit,...) if constexpr(ON&&(ONLY>>bit&1)) return go<T,__VA_ARGS__>(a); else return -1;
template<class T,bool ON> static int pick(const Args&a,int C,int act){
  if(C==128){ if(act==2&&a.R){ PICK(1,2,true,false,1,1) } if(act==2){ PICK(0,2,false,false,1,1) } if(act==0){ PICK(6,0,false,false,1,1) } }
  if(C==256){ if(act==2&&a.R){ PICK(3,2,true,false,2,1) } if(act==2){ PICK(2,2,false,false,2,1) } if(act==0){ PICK(6,0,false,false,2,1) } if(act==1&&a.S){ PICK(5,1,false,true,2,16) } if(act==1){ PICK(4,1,false,false,2,16) } }
  return -1; }
extern "C" int widex(ST q,int half,int act,int way,int B,int H,int W,int D,int C,int CO,int kd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const void*R,const I8*Px,const void*V,const void*S,void*Y,void*U,I8*P,int*over){
  if(way>>13||kd!=1||D!=1||C!=CO||(C!=128&&C!=256)||B<1||Gb<1||(Px&&(Ga<1||C%Ga||(C/Ga&(C/Ga-1))))||(act==1?R!=0:S!=0)||(R&&act!=2)||(X&&R&&!U)) return -1; Args a={q,{H,W,B,Gb,0,0,0,way>>4&15,0,0,0,0},{0},X,R,Px,V,S,Y,U,P,over};
  while(Px&&Ga<<a.l.gs<C) ++a.l.gs;
  a.o.G=Px?Ga:1; a.o.N=(I8)H*W*(C/(Px?Ga:1)); const double n=(double)a.o.N; a.o.cv=(float)(1./4294967296./n/n); a.o.cm=(float)(1./65536./n); a.o.eps=eps; a.o.g=g; a.o.b=b; a.o.cb=0; const U4 hw=(U4)H*W; auto lay=[&](int bit){ Lay z; const bool blocks=way>>bit&1; z.place=blocks?2:C/8; z.block=blocks?2*hw:2; z.square=hw*(C/8); return z; };
  a.l.x=lay(8); a.l.r=lay(9); a.l.u=lay(10); a.l.s=lay(11); a.l.y=lay(12); return half?pick<HF,(ONLY>>8&1)!=0>(a,C,act):pick<BF,(ONLY>>9&1)!=0>(a,C,act); }
