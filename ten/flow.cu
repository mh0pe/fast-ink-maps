// A wide layer as one flow, for Blackwell cards: average and bend the numbers on the way in, multiply on the matrix unit, add what is still to be added, round once, write, and take the averages of the answer.
// Every compute unit gets one block that stays and works through its share of the pictures, region after region. Three groups of threads work at the same time, each on another region: loaders, one thread that starts the matrix instructions, and readers of the answers.
// So the matrix unit never waits for memory or for an earlier region, and the weights are brought once (or run past in two buffers when there are too many).
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static int units(){ return 3; }
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
#endif
// for measuring: where each group of threads spends its time (one thread of each warp counts)
#ifdef CLOCKS
#define CLOCK(n) U4 tick_[n]={}; U4 last_=clock();
#define TICK(i) { const U4 n_=clock(); tick_[i]+=n_-last_; last_=n_; }
#define TELL(role) if(threadIdx.x%32==0) for(int i_=0;i_<8;++i_) atomicAdd(((unsigned long long*)over)+64+role*8+i_,(unsigned long long)tick_[i_]);
#else
#define CLOCK(n)
#define TICK(i)
#define TELL(role)
#endif
static const size_t MOST=232448;                                                // bytes of shared memory a block can get
static const int UX=8,UY=16;                                                   // one matrix holds 16 lines of 8 places (a tile); a region is KY x KX tiles with one place more on every side
static const int WARPS=20,TH=WARPS*32;                                         // threads of a unit: AW warps read the answers (first, since a warp's number decides which rows it sees), LW warps load, one starts the matrix unit; up to 20 warps leave 96 registers each
#ifndef WEIGHTS1
#define WEIGHTS1(N) ((N)>=160?2:3)
#endif
#ifndef WEIGHTS2
#define WEIGHTS2(N) ((N)>=160?2:3)
#endif
#ifndef ROUND96
#define ROUND96 2
#endif
#ifdef WIDE2
#define WIDE5 SHAPE5
#define WIDE3 SHAPE3
#else
#define WIDE5 LINES5
#define WIDE3 LINES3
#endif
#ifndef READERS
#define READERS(N) ((N)==64||(N)>=128?4:8)
#endif
// eight numbers bent side by side. Written out one after the other the compiler does each e^x and each 1/x by itself, and a lone warp waits some 30 clocks for every one
template<class T,int ACT> DEV void bend8(const float*f,U4 mask,U4*d){ float e[8];
  UNROLL
  for(int i=0;i<8;++i) e[i]=ACT==1?two(f[i]*-1.44269504f):f[i];
  if(ACT==1)
    UNROLL
    for(int i=0;i<8;++i) e[i]=over1(1.f+e[i]);
  UNROLL
  for(int i=0;i<8;++i) e[i]=ACT==1?f[i]*e[i]:bend<ACT>(f[i]);
  UNROLL
  for(int i=0;i<4;++i) d[i]=pack<T>(e[2*i],e[2*i+1])&mask; }
// how an array lies: `last`: a place's channels side by side; otherwise in blocks of 16 channels, each a whole picture [layer][block][y][x][16], so a step that needs 16 channels reads nothing else. In pieces of 16 bytes: a layer, a place, a block
// `m` layers may lie side by side in a picture (a place then holds m times its channels, `side` pieces a layer)
struct Lay{ U4 layer,place,block; bool last; int m; U4 side; };
DEV U4 layers(const Lay&a,int z){ return (U4)(z/a.m)*a.layer+(U4)(z%a.m)*a.side; }
struct Wide{ int H,W,D,B,C,CI,parts,Ga,Gb,rx,ry,zs,tab,items,skip; Lay x,r,u,s,y; };               // D layers of H x W places, C numbers in, CI runs of 16 of them; outputs in `parts` parts; ry x rx regions a layer, zs steps through the layers; tab: where the tables start; skip (only for measuring): 1 loaders do nothing, 2 readers, 4 the matrix unit, 8 the weights
struct Spot{ int part,s,z0,y0,x0,c0,k0; };                                      // c0, k0: with which inputs and which piece of the weights this region starts, so that the units don't all ask for the same piece at the same moment; depends on the place in the square only
struct Sums{ I8 m[8]; U4 a[8],b[8],c[8]; };                                    // whole numbers and their squares (96 bits, so no number of rows is too many)
#ifdef EMU
DEV I8 whole64(float x){ return (I8)llrintf(x); }
#else
DEV I8 whole64(float x){ return __float2ll_rn(x); }
#endif
#ifdef EMU
DEV void add96(U4&a,U4&b,U4&c,U8 z){ const unsigned __int128 v=(((unsigned __int128)c<<64)|((U8)b<<32)|a)+z; a=(U4)v; b=(U4)(v>>32); c=(U4)(v>>64); }
#else
DEV void add96(U4&a,U4&b,U4&c,U8 z){ asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, %4;\n\taddc.u32 %2, %2, 0;":"+r"(a),"+r"(b),"+r"(c):"r"((U4)z),"r"((U4)(z>>32))); }
#endif
// X lies one layer a picture, channels last. RES: r is added before the bend. KEEP: the bent numbers are written to U. ADD: S is added to the answer.
// N: outputs of a part, KD: layers a weight reaches over (1 or 3), Z layers of answers a region, ZA: layers it needs at most, HV: parts of the unit's memory in turn (2: the next region is multiplied while this one is read), STAY: all weights lie in shared memory, QS: tiles read before the averages are taken
// ---- the first kernel: 8 warps read, sums in whole numbers from the start, additions and answers go in copies of a line. Faster where few shapes of the flat kind below win: all layers with depth, 128 and 256 channels
namespace lines{
static const int AW=8,LW=11,AT=AW*32,LT=LW*32,TH=AT+LT+32;
template<class T,int ACT,bool RES,bool KEEP,bool ADD,int N,int KD,int KY,int KX,int Z,int ZA,int HV,bool STAY,int QU> struct Plan{
  static const int HD=KD/2,RK=1,ES=KD/RK,BW=UX*KX+2,BOX=BW*(UY*KY+2),NP=ZA*BOX,NA=NP*32,NB=9*RK*N*32,WB=WEIGHTS1(N),TL=KY*KX,SL=TL*Z,CO=SL*N,CW=CO<=32?32:CO<=64?64:CO<=128?128:CO<=256?256:512,K=N/8,BK=(N+15)/16,QS=AW/4*QU,NQ=QS*128*BK*32;
  static const int ST_=LT/2,K1_=(NP+ST_-1)/ST_,KL_=RES?(K1_+3)/4*4:K1_,WN_=RES?4:KL_>=4?KL_:(5+KL_)/KL_*KL_,AHEAD=WN_>KL_?WN_/KL_:1;          // so many runs of 16 inputs ahead the loaders ask: a layer has to have as many, otherwise they would ask beyond the next region
  static size_t fixed(int CI){ return 2*(size_t)NA+(STAY?CI*ES:WB)*(size_t)NB+(NQ>AT*64?NQ:AT*64); } };
template<class T,int ACT,bool RES,bool KEEP,bool ADD,int N,int KD,int KY,int KX,int Z,int ZA,int HV,bool STAY,int QU> __global__ void __launch_bounds__(TH,1) flow(Wide l,Norm o,const uint4*__restrict__ X,const uint4*__restrict__ R,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,uint4*__restrict__ U,I8*__restrict__ P,int*over){
#ifdef EMU
  char*const shm=emu_shm;
#else
  extern __shared__ __align__(128) char shm[];
#endif
  typedef Plan<T,ACT,RES,KEEP,ADD,N,KD,KY,KX,Z,ZA,HV,STAY,QU> G; static const int HD=G::HD,RK=G::RK,BW=G::BW,BOX=G::BOX,NP=G::NP,NA=G::NA,NB=G::NB,ES=G::ES,WB=G::WB,SL=G::SL,CW=G::CW,K=G::K,BK=G::BK,QS=G::QS;
  const int t=threadIdx.x,w=t/32,C8=l.C/8,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x);
  char*const B=shm+2*NA; uint4*const Q=(uint4*)(B+(STAY?l.CI*ES:WB)*(size_t)NB); float2*const sh=(float2*)(shm+l.tab),*const ab=sh+(l.Ga+1)/2*2; U8*const bar=(U8*)(ab+l.C),*const full=bar,*const empty=bar+2,*const done=bar+4,*const freed=bar+6,*const got=bar+8,*const used=got+WB; U8*const add=used+WB; U4*const tmp=(U4*)(add+1);
  auto spot=[&](int i){ Spot p; p.x0=i%l.rx*(KX*UX); i/=l.rx; p.y0=i%l.ry*(KY*UY); i/=l.ry; p.z0=i%l.zs*Z; i/=l.zs; p.s=i%l.B; p.part=i/l.B; const int rg=p.y0/(KY*UY)*l.rx+p.x0/(KX*UX)+p.z0; p.c0=STAY?0:rg%l.CI; p.k0=STAY?0:rg/l.CI%ES; return p; };
  CLOCK(8)
#ifdef CLOCKS
  const int skip=l.skip;
#else
  static const int skip=0;
#endif
  const bool whole=l.H%(KY*UY)==0&&l.W%(KX*UX)==0;                             // no region reaches over the edge
  auto next=[&](const Spot&p,int i){ Spot q=p; if((q.x0+=KX*UX)>=l.W){ q.x0=0; q.y0+=KY*UY; } if(q.y0>=l.H) return spot(i); if(!STAY&&++q.c0==l.CI){ q.c0=0; if(++q.k0==G::ES) q.k0=0; } return q; };          // the region after p, number i
  if(w==AW+LW){ tm_take(tmp,HV*CW); tm_permit(); if(elect()){ for(int k=0;k<2;++k){ bar_new(full+k,LW); bar_new(empty+k); bar_new(done+k); bar_new(freed+k,AW); } for(int k=0;k<WB;++k){ bar_new(got+k); bar_new(used+k); } bar_new(add,AT); } }
  __syncthreads();
  if(w>=AW&&w<AW+LW){ const int tl=t-AT;                                        // ---- loaders: 16 inputs of every place of the region and its neighbours, averaged and bent; zeros outside the picture
    // piece k of a step: 8 of the 16 inputs of one place. What a piece needs is asked for WN pieces earlier, so that the way from the card's memory is never waited for. Everything that is the same for every region is worked out once
    static const int ST=LT/2,K1=(NP+ST-1)/ST,KL=RES?(K1+3)/4*4:K1,WN=RES?4:KL>=4?KL:(5+KL)/KL*KL,M=WN>KL?WN/KL:1; static_assert(M==G::AHEAD,"what flow_ asks for"); const int h=tl&1; const U4 sb=fixed_at(shm)+(h*NP+(tl>>1))*16,abf=fixed_at(ab); struct At{ int s,c0,z; U4 base,rb,ub,in,own; };
    int loc[KL],rloc[RES?KL:1],uloc[KEEP?KL:1],n=0,sq=-1,zc=0; U4 there=0,up=0,down=0,left=0,right=0;
    UNROLL
    for(int k=0;k<KL;++k){ const int i=(tl>>1)+k*ST,p=i%BOX,ly=p/BW-1,lx=p%BW-1; if(RES) rloc[RES?k:0]=(ly*l.W+lx)*(int)l.r.place; if(KEEP) uloc[KEEP?k:0]=(ly*l.W+lx)*(int)l.u.place;
      there|=(U4)(i<NP)<<k; up|=(U4)(ly<0)<<k; down|=(U4)(ly>=KY*UY)<<k; left|=(U4)(lx<0)<<k; right|=(U4)(lx>=KX*UX)<<k; }
    if(!Px){ for(int c=tl;c<l.C;c+=LT) ab[c]=make_float2(1,0); meet(1,LT); }
    auto lay=[&](int z){ zc=z;
      UNROLL
      for(int k=0;k<KL;++k){ const int i=(tl>>1)+k*ST,p=i%BOX; loc[k]=(int)layers(l.x,z+i/BOX)+((p/BW-1)*l.W+p%BW-1)*(int)l.x.place; } };
    auto look=[&](const Spot&p){ const int zl=max(p.z0-HD,0),nz=min(p.z0+Z-1+HD,l.D-1)-zl+1; At a; const U4 xy=p.y0*l.W+p.x0; a.z=zl%l.x.m; a.base=(p.s*l.D+zl)/l.x.m*l.x.layer+xy*l.x.place+h; if(RES) a.rb=p.s*l.r.layer+xy*l.r.place+h; if(KEEP) a.ub=p.s*l.u.layer+xy*l.u.place+h; a.s=p.s; a.c0=p.c0; a.in=there;
      if(p.y0==0) a.in&=~up; if(p.x0==0) a.in&=~left; if(p.y0+KY*UY>=l.H) a.in&=~down; if(p.x0+KX*UX>=l.W) a.in&=~right; if(!whole||nz<ZA)
        for(int k=0;k<KL;++k){ const int i=(tl>>1)+k*ST,q=i%BOX,y=p.y0+q/BW-1,x=p.x0+q%BW-1; if(y>=l.H||x>=l.W||i>=nz*BOX) a.in&=~(1u<<k); }
      if(KEEP) a.own=p.part==0?a.in&~(up|down|left|right):0; return a; };
    struct Step{ U4 x,r,u,in,own; int c8; };
    auto step=[&](const At&a,int j){ int c=a.c0+j; if(c>=l.CI) c-=l.CI; Step s; s.c8=c*2+h; const bool some=s.c8<C8&&!(skip&1); s.x=a.base+c*l.x.block; s.in=some?a.in:0; if(RES) s.r=a.rb+c*l.r.block; if(KEEP) s.u=a.ub+c*l.u.block,s.own=some?a.own:0; return s; };
    uint4 v[WN],r[RES?WN:1]; auto fetch=[&](const Step&s,int k,uint4&x,uint4&y){ if(s.in>>k&1){ x=X[s.x+loc[k]]; if(RES) y=R[s.r+rloc[k]]; } };
    Spot ps=spot(i0); At me=look(ps),nx=me; Step cu=step(me,0); lay(me.z); if(i0<i1){
      UNROLL
      for(int q=0;q<WN;++q){ const Step s=q/KL?step(me,q/KL):cu; fetch(s,q%KL,v[q],r[RES?q:0]); } }
    for(int it=i0;it<i1;++it){ if(it+1<i1){ ps=next(ps,it+1); nx=look(ps); } else nx.in=0,nx.own=0;
      if(Px&&me.s!=sq){ meet(1,LT); for(int g=tl;g<o.G;g+=LT){ float q,m; finish(Px+((size_t)me.s*o.G+g)*3,o.N,o.cv,o.cm,o.eps,q,m); sh[g]=make_float2(q,m); } meet(1,LT);
        for(int c=tl;c<l.C;c+=LT){ const float2 q=sh[c/(l.C/o.G)]; const float a=q.x*o.g[c]; ab[c]=make_float2(a,__fmaf_rn(a,-q.y,o.b[c])); } meet(1,LT); sq=me.s; }
      for(int j=0;j<l.CI;++j,++n){ if(j+M==l.CI&&nx.z!=zc) lay(nx.z); const Step on=j+M<l.CI?step(me,j+M):step(nx,j+M-l.CI),s1=M==1?on:j+1<l.CI?step(me,j+1):step(nx,0); float a[8],e[8]; const U4 at=abf+(cu.c8<C8?cu.c8*64:0),A=sb+(n&1)*NA;
        UNROLL
        for(int k=0;k<4;++k){ const uint4 q=sh_get(at,k*16); a[2*k]=__uint_as_float(q.x); e[2*k]=__uint_as_float(q.y); a[2*k+1]=__uint_as_float(q.z); e[2*k+1]=__uint_as_float(q.w); }
        TICK(1) if(n>=2) bar_wait(empty+(n&1),((n>>1)-1)&1); TICK(0)
        UNROLL
        for(int k=0;k<KL;++k){ static const int none=0; const int q=k%WN; const uint4 x=v[q],y=r[RES?q:0];
          if(WN<=KL){ if(k+WN<KL) fetch(cu,k+WN,v[q],r[RES?q:0]); else fetch(on,(k+WN)%KL,v[q],r[RES?q:0]); }
          else{                                                                  // several steps ahead: move up, ask for the last
            UNROLL
            for(int m=0;m+1<M;++m){ v[(m*KL+k)%WN]=v[((m+1)*KL+k)%WN]; if(RES) r[RES?(m*KL+k)%WN:0]=r[RES?((m+1)*KL+k)%WN:0]; }
            const int z=((M-1)*KL+k)%WN; fetch(on,k,v[z],r[RES?z:0]); }
          float f8[8]; U4 d[4]; const U4 x4[4]={x.x,x.y,x.z,x.w},z4[4]={y.x,y.y,y.z,y.w};
          UNROLL
          for(int i=0;i<4;++i){ f8[2*i]=__fmaf_rn(a[2*i],lo<T>(x4[i]),e[2*i]); f8[2*i+1]=__fmaf_rn(a[2*i+1],hi<T>(x4[i]),e[2*i+1]); if(RES) f8[2*i]+=lo<T>(z4[i]),f8[2*i+1]+=hi<T>(z4[i]); }
          bend8<T,ACT>(f8,cu.in>>k&1?~0u:0u,d);
          const uint4 b=make_uint4(d[0],d[1],d[2],d[3]); if(there>>k&1) sh_put(A,k*ST*16,b); if(KEEP&&(cu.own>>k&1)) U[cu.u+uloc[KEEP?k:0]]=b; }
        TICK(2) to_unit(); warp_meet(); if(t%32==0) bar_arrive(full+(n&1)); TICK(3) cu=s1; }
      me=nx; }
    TELL(0) }
  else if(w<AW){                                                                // ---- readers: the answers, rounded to 16 bits, laid down in shared memory, sent off from there line by line, and averaged
    static const int TM=AW/4,CH=N%16==0?16:8,RN=(SL+QS-1)/QS; const int ta=t,row=w%4*32+t%32,ry=row/UX,rx=row%UX,tm=w/4,k0=ta%K,rows=AT/K; const bool on=ta<rows*K; Sums a; const U4 col=*tmp; int nadd=0;
    auto none=[&](){
      UNROLL
      for(int k=0;k<8;++k) a.m[k]=0,a.a[k]=a.b[k]=a.c[k]=0; };
    // the numbers lie in shared memory by tile and layer, block of 16 channels, place. A block's line of a tile is 256 bytes in one piece here and in the card's memory: thread i takes lines i, i+AT, ... of a round. An array with a place's channels side by side goes 16 bytes at a time instead
    static const int RU=(QS*BK*UY+AT-1)/AT; const U4 Qb=fixed_at(Q),rb=Qb+tm*BK*4096+row*32; const U4 kb=Qb+k0/2*4096+k0%2*16; U4 yat[RN*RU],sat[RN*RU];
    auto put_at=[&](int e,int k){ return (e*BK+k/2)*4096+k%2*16; };
    auto rest=[&](const Lay&a,int q,int y,int x,int k){ return layers(a,q%Z)+((q/Z/KX*UY+y)*l.W+q/Z%KX*UX+x)*a.place+(U4)(k/2)*a.block+k%2; };
    auto base=[&](const Lay&a,const Spot&p){ return (p.s*l.D+p.z0)/a.m*a.layer+(p.y0*l.W+p.x0)*a.place+(U4)(p.part*K/2)*a.block; };
    auto inside=[&](const Spot&p,int q,int y,int x){ return p.y0+q/Z/KX*UY+y<l.H&&p.x0+q/Z%KX*UX+x<l.W; };
    UNROLL
    for(int r=0;r<RN;++r)
      UNROLL
      for(int m=0;m<RU;++m){ const int i=ta+m*AT,q=r*QS+i/(BK*UY),k=i/UY%BK*2,y=i%UY; const bool some=i<QS*BK*UY&&q<SL; yat[r*RU+m]=some?rest(l.y,q,y,0,k):~0u; sat[r*RU+m]=some&&ADD?rest(l.s,q,y,0,k):~0u; }
    auto size=[&](const Spot&p,int r,int m,U4 at){ if(at==~0u) return 0; if(whole) return UX*32; const int i=ta+m*AT,q=r*QS+i/(BK*UY); return inside(p,q,i%UY,0)?min(UX,l.W-p.x0-q/Z%KX*UX)*32:0; };
    auto from=[&](int m){ const int i=ta+m*AT; return (char*)Q+(i/UY)*4096+i%UY*256; };
    auto ahead=[&](const Spot&p,int r){ if(ADD){ const U4 bs=base(l.s,p);       // what will be added is brought while the matrix unit still works
        if(l.s.last){
          UNROLL
          for(int u=0;u<QU;++u){ const int e=u*TM+tm,q=r*QS+e; if(q<SL&&inside(p,q,ry,rx))
              UNROLL
              for(int k=0;k<K;++k) bring16((char*)Q+put_at(e,k)+row*32,S+bs+rest(l.s,q,ry,rx,k)); } }
        else{ int n[RU],all=0;
          UNROLL
          for(int m=0;m<RU;++m) all+=n[m]=size(p,r,m,sat[r*RU+m]);
          bring_expect(add,all);
          UNROLL
          for(int m=0;m<RU;++m) if(n[m]) bring(from(m),S+bs+sat[r*RU+m],n[m],add); } } };
    none(); Spot p=spot(i0); if(i0<i1&&!(skip&2)) ahead(p,0);
    for(int it=i0;it<i1;++it){ const int j=it-i0,hv=j%HV; bar_wait(done+hv,(j/HV)&1); unit_seen(); TICK(0) if(skip&2){ warp_meet(); if(t%32==0) bar_arrive(freed+hv); continue; }
      for(int r=0;r<RN;++r){ if(ADD){ if(l.s.last) brought(); else{ bar_wait(add,nadd&1); ++nadd; } } TICK(1)
        UNROLL
        for(int u=0;u<QU;++u){ const int e=u*TM+tm,q=r*QS+e; if(q<SL)
            UNROLL
            for(int n=0;n<N;n+=CH){ float f[CH]; uint4 s[CH/8]; tm_read<CH>(f,col+hv*CW+q*N+n+((U4)(w%4*32)<<16)); if(ADD)
                UNROLL
                for(int k=0;k<CH/8;++k) s[k]=sh_get(rb,(u*TM*BK+(n/8+k)/2)*4096+(n/8+k)%2*16);
              tm_ready();
              UNROLL
              for(int k=0;k<CH/8;++k){ float*g=f+8*k; if(ADD){ const uint4 z=s[k]; g[0]+=lo<T>(z.x); g[1]+=hi<T>(z.x); g[2]+=lo<T>(z.y); g[3]+=hi<T>(z.y); g[4]+=lo<T>(z.z); g[5]+=hi<T>(z.z); g[6]+=lo<T>(z.w); g[7]+=hi<T>(z.w); }
                sh_put(rb,(u*TM*BK+(n/8+k)/2)*4096+(n/8+k)%2*16,make_uint4(pack<T>(g[0],g[1]),pack<T>(g[2],g[3]),pack<T>(g[4],g[5]),pack<T>(g[6],g[7]))); } } } TICK(2)
        if(r==RN-1){ unit_free(); warp_meet(); if(t%32==0) bar_arrive(freed+hv); }
        if(!whole)                                                              // places beyond the edge of the picture count as zeros
          for(int u=0;u<QU;++u){ const int e=u*TM+tm,q=r*QS+e; if(q<SL&&!inside(p,q,ry,rx)) for(int k=0;k<K;++k) sh_put(rb,(u*TM*BK+k/2)*4096+k%2*16,make_uint4(0,0,0,0)); }
        const U4 by=base(l.y,p); if(l.y.last){
          UNROLL
          for(int u=0;u<QU;++u){ const int e=u*TM+tm,q=r*QS+e; if(q<SL&&inside(p,q,ry,rx))
              UNROLL
              for(int k=0;k<K;++k) Y[by+rest(l.y,q,ry,rx,k)]=sh_get(rb,(u*TM*BK+k/2)*4096+k%2*16); } }
        to_unit(); meet(2,AT); TICK(3) if(!l.y.last)
          UNROLL
          for(int m=0;m<RU;++m){ const U4 at=yat[r*RU+m]; const int n=size(p,r,m,at); if(n) put(Y+by+at,from(m),n); }
        TICK(4)
        if(on){ const int nr=min(QS,SL-r*QS)*128; int i=ta/K; U4 f=0; U8 z[8];
          UNROLL
          for(int k=0;k<8;++k) z[k]=0;
          for(;i<nr;i+=4*rows){ U4 s8[8]={0,0,0,0,0,0,0,0};
            UNROLL
            for(int u=0;u<4;++u){ if(i+u*rows<nr){ const int y=i+u*rows; const uint4 v=sh_get(kb,y*32+(y>>7)*(BK-1)*4096); const U4 a4[4]={v.x,v.y,v.z,v.w}; f|=(U4)(huge<T>(v.x)||huge<T>(v.y)||huge<T>(v.z)||huge<T>(v.w))<<26;
                UNROLL
                for(int k=0;k<8;++k){ const int x=__float2int_rn((k&1?hi<T>(a4[k/2]):lo<T>(a4[k/2]))*UP); s8[k]+=(U4)x; z[k]+=(U8)((I8)x*x); } }
              if(u&1)                                                           // two squares are below 2^63: a sum that reached 2^58 can't have come round again unseen
                UNROLL
                for(int k=0;k<8;++k) f|=top32(z[k]); }
            UNROLL
            for(int k=0;k<8;++k) a.m[k]+=(int)s8[k]; }
          UNROLL
          for(int k=0;k<8;++k) add96(a.a[k],a.b[k],a.c[k],z[k]);
          if(f>>26){ bool big=false; for(i=ta/K;i<nr;i+=rows){ const uint4 v=sh_get(kb,i*32+(i>>7)*(BK-1)*4096); big|=huge<T>(v.x)||huge<T>(v.y)||huge<T>(v.z)||huge<T>(v.w); } if(big) atomicAdd(over+p.s,1); } }          // as long as a sum of squares stays below 2^58, no number was 8192 or more; otherwise look at each
        TICK(5) put_read(); meet(2,AT); TICK(6) if(r+1<RN) ahead(p,r+1); }
      const Spot q=next(p,it+1); if(it+1==i1||q.s!=p.s||q.part!=p.part){          // the next region belongs to another square: hand in the sums, one of the three numbers after the other
        I8*const sc=(I8*)Q; I8 sum[3]={0,0,0};
        UNROLL
        for(int j3=0;j3<3;++j3){ if(on)
            UNROLL
            for(int k=0;k<8;++k) sc[ta*8+k]=j3==0?a.m[k]:j3==1?(I8)a.a[k]:(I8)(((U8)a.c[k]<<32)|a.b[k]);
          to_unit(); meet(2,AT); if(ta<N) for(int i=0;i<rows;++i) sum[j3]+=sc[(i*K+ta/8)*8+ta%8]; meet(2,AT); }
        if(ta<N){ I8*const d=P+((size_t)p.s*l.Gb+p.part*(l.Gb/l.parts)+ta/(l.parts*N/l.Gb))*3; atomicAdd((U8*)d,(U8)sum[0]); atomicAdd((U8*)d+1,(U8)sum[1]); atomicAdd((U8*)d+2,(U8)sum[2]); }
        none(); }
      p=q; if(it+1<i1) ahead(p,0); TICK(7) }
    put_done(); TELL(1) }
  else{                                                                         // ---- one thread starts the matrix instructions and brings the weights
    const U4 col=*tmp; const int all=l.CI*ES,total=(i1-i0)*all; const bool mul=!(skip&4),copy=!STAY&&!(skip&8); const U8 B0=matrix(B,RK*N*16,128); int n=0,e=0,pw=-1,ph=0;
    // the weights run past in WB buffers: which piece is asked for next (region, 16 inputs, layer step), and into which buffer
    Spot as=spot(i0); int ai=i0,aj=0,ac=as.c0,ak=0,an=0,ab_=0,sl=0,sp=0,back=0,bp=0;
    auto weigh=[&](){ int k=as.k0+ak; if(k>=ES) k-=ES; if(elect()){ bring_expect(got+ab_,NB); bring(B+ab_*(size_t)NB,(const char*)V+(size_t)((as.part*l.CI+ac)*ES+k)*NB,NB,got+ab_); } ++an; if(++ab_==WB) ab_=0; if(++ak==ES){ ak=0; if(++ac==l.CI) ac=0; if(++aj==l.CI){ aj=0; if(++ai<i1){ as=next(as,ai); ac=as.c0; } } } };
    if(copy) for(int x=0;x<min(WB,total);++x) weigh();
    Spot p=spot(i0); for(int it=i0;it<i1;++it){ if(it>i0) p=next(p,it); const int j=it-i0,hv=j%HV,zl=max(p.z0-HD,0),zz=min(p.z0+Z-1+HD,l.D-1); TICK(4) if(j>=HV){ bar_wait(freed+hv,(j/HV-1)&1); unit_seen(); } TICK(0)
      if(STAY&&p.part!=pw){ if(pw>=0) bar_wait(empty+((n-1)&1),((n-1)>>1)&1); if(elect()){ bring_expect(got,all*NB); for(int k=0;k<all;++k){ const int q=(k+blockIdx.x)%all; bring(B+q*(size_t)NB,(const char*)V+(size_t)(p.part*all+q)*NB,NB,got); } } bar_wait(got,ph&1); ++ph; pw=p.part; } TICK(1)
      U4 was=0;                                                                // which layers of answers have got something already
      for(int c=0;c<l.CI;++c,++n){ bar_wait(full+(n&1),(n>>1)&1); TICK(2) const U8 A0=matrix(shm+(n&1)*NA,NP*16,BW*16);
        for(int i=0;i<ES;++i,++e){ int kd=p.k0+i; if(kd>=ES) kd-=ES; const U4 old=was; if(copy){ bar_wait(got+sl,sp); TICK(3) }
          if(elect()){ const U8 Be=B0+(U8)((STAY?c*ES+i:sl)*(NB/16)); const U4 to=col+hv*CW; if(mul)
            UNROLL
            for(int k=0;k<KY*KX;++k){ const U8 At=A0+(U8)(k/KX*UY*BW+k%KX*UX); if(RK==1){
                UNROLL
                for(int z=0;z<Z;++z){ const int zi=p.z0+z+kd-HD; if(zi>=0&&zi<l.D){ const bool fresh=!(old>>z&1); was|=1u<<z; const U8 A1=At+(U8)((zi-zl)*BOX); const U4 id=order<T>(N);
                    UNROLL
                    for(int q=0;q<9;++q) unit(to+(k*Z+z)*N,A1+(U8)(q/3*BW+q%3),Be+(U8)(q*2*N),id,!(fresh&&q==0)); } } }
              else for(int zi=zl;zi<=zz;++zi){ const int za=max(p.z0,zi-HD),zb=min(p.z0+Z-1,zi+HD),nn=zb-za+1; const U8 A1=At+(U8)((zi-zl)*BOX); const U4 at=to+(k*Z+za-p.z0)*N,id=order<T>(nn*N); const U8 B1=Be+(U8)((za-(zi-HD))*N); if(c==0){          // the very first number of every answer replaces what is there
                  for(int z=za;z<=zb;++z) unit(to+(k*Z+z-p.z0)*N,A1,Be+(U8)((z-(zi-HD))*N),order<T>(N),zi!=max(z-HD,0)); } else unit(at,A1,B1,id,true);
                UNROLL
                for(int q=1;q<9;++q) unit(at,A1+(U8)(q/3*BW+q%3),B1+(U8)(q*2*RK*N),id,true); } }
            if(copy) bar_after(used+sl); }
          TICK(4)
          if(copy){ if(++sl==WB) sl=0,sp^=1; if(e>0){ if(an<total){ bar_wait(used+back,bp); weigh(); } if(++back==WB) back=0,bp^=1; } TICK(5) } }
        if(elect()) bar_after(empty+(n&1)); }
      if(elect()) bar_after(done+hv); }
    for(int j=max(i1-i0-HV,0);j<i1-i0;++j) bar_wait(freed+j%HV,(j/HV)&1); tm_give(col,HV*CW); TELL(2) } }
}
// ---- the second kernel: 4 or 8 warps read, 16 channels at a time, straight to the card's memory, sums in 32-bit floats by fixed chunks
template<class T,int ACT,bool RES,bool KEEP,bool ADD,int N,int KD,int KY,int KX,int Z,int ZA,int HV,bool STAY,int QS> struct Plan{
  static const int AW=READERS(N),LW=WARPS-1-AW,AT=AW*32,LT=LW*32,QU=QS*4/AW,HD=KD/2,RK=1,ES=KD/RK,BW=UX*KX+2,BOX=BW*(UY*KY+2),NP=ZA*BOX,NA=NP*32,NB=9*RK*N*32,WB=WEIGHTS2(N),TL=KY*KX,SL=TL*Z,CO=SL*N,CW=CO<=32?32:CO<=64?64:CO<=128?128:CO<=256?256:512,K=N/8,BK=(N+15)/16,NQ=QS*128*BK*32;
  static const int ST_=LT/2,K1_=(NP+ST_-1)/ST_,KL_=RES&&K1_>4?(K1_%3?(K1_+3)/4*4:K1_):K1_,WN_=RES?(KL_<=2?4:KL_<=4?KL_:KL_%4?3:4):KL_>=4?KL_:(5+KL_)/KL_*KL_,AHEAD=WN_>KL_?WN_/KL_:1;          // so many runs of 16 inputs ahead the loaders ask: a layer has to have as many, otherwise they would ask beyond the next region
  static size_t fixed(int CI){ return 2*(size_t)NA+(STAY?CI*ES:WB)*(size_t)NB+(NQ>AT*64?NQ:AT*64); } };
template<class T,int ACT,bool RES,bool KEEP,bool ADD,int N,int KD,int KY,int KX,int Z,int ZA,int HV,bool STAY,int QS> __global__ void __launch_bounds__(TH,1) flow(Wide l,Norm o,const uint4*__restrict__ X,const uint4*__restrict__ R,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,uint4*__restrict__ U,I8*__restrict__ P,int*over){
#ifdef EMU
  char*const shm=emu_shm;
#else
  extern __shared__ __align__(128) char shm[];
#endif
  typedef Plan<T,ACT,RES,KEEP,ADD,N,KD,KY,KX,Z,ZA,HV,STAY,QS> G; static const int AW=G::AW,LW=G::LW,AT=G::AT,LT=G::LT,QU=G::QU,HD=G::HD,RK=G::RK,BW=G::BW,BOX=G::BOX,NP=G::NP,NA=G::NA,NB=G::NB,ES=G::ES,WB=G::WB,SL=G::SL,CW=G::CW,K=G::K,BK=G::BK;
  const int t=threadIdx.x,w=t/32,C8=l.C/8,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x);
  char*const B=shm+2*NA; uint4*const Q=(uint4*)(B+(STAY?l.CI*ES:WB)*(size_t)NB); float2*const sh=(float2*)(shm+l.tab),*const ab=sh+(l.Ga+1)/2*2; U8*const bar=(U8*)(ab+l.C),*const full=bar,*const empty=bar+2,*const done=bar+4,*const freed=bar+6,*const got=bar+8,*const used=got+WB; U4*const tmp=(U4*)(used+WB);
  auto spot=[&](int i){ Spot p; p.x0=i%l.rx*(KX*UX); i/=l.rx; p.y0=i%l.ry*(KY*UY); i/=l.ry; p.z0=i%l.zs*Z; i/=l.zs; p.s=i%l.B; p.part=i/l.B; const int rg=p.y0/(KY*UY)*l.rx+p.x0/(KX*UX)+p.z0; p.c0=STAY?0:rg%l.CI; p.k0=STAY?0:rg/l.CI%ES; return p; };
  CLOCK(8)
#ifdef CLOCKS
  const int skip=l.skip;
#else
  static const int skip=0;
#endif
  const bool whole=l.H%(KY*UY)==0&&l.W%(KX*UX)==0;                             // no region reaches over the edge
  auto next=[&](const Spot&p,int i){ Spot q=p; if((q.x0+=KX*UX)>=l.W){ q.x0=0; q.y0+=KY*UY; } if(q.y0>=l.H) return spot(i); if(!STAY&&++q.c0==l.CI){ q.c0=0; if(++q.k0==G::ES) q.k0=0; } return q; };          // the region after p, number i
  if(w==AW+LW){ tm_take(tmp,HV*CW); tm_permit(); if(elect()){ for(int k=0;k<2;++k){ bar_new(full+k,LW); bar_new(empty+k); bar_new(done+k); bar_new(freed+k,AW); } for(int k=0;k<WB;++k){ bar_new(got+k); bar_new(used+k); } } }
  __syncthreads();
  if(w>=AW&&w<AW+LW){ const int tl=t-AT;                                        // ---- loaders: 16 inputs of every place of the region and its neighbours, averaged and bent; zeros outside the picture
    // piece k of a step: 8 of the 16 inputs of one place. What a piece needs is asked for WN pieces earlier, so that the way from the card's memory is never waited for. Everything that is the same for every region is worked out once
    static const int ST=LT/2,K1=(NP+ST-1)/ST,KL=RES&&K1>4?(K1%3?(K1+3)/4*4:K1):K1,WN=RES?(KL<=2?4:KL<=4?KL:KL%4?3:4):KL>=4?KL:(5+KL)/KL*KL,M=WN>KL?WN/KL:1; static_assert(M==G::AHEAD,"what flow_ asks for"); const int h=tl&1; const U4 sb=fixed_at(shm)+(h*NP+(tl>>1))*16,abf=fixed_at(ab); struct At{ int s,c0,z; U4 base,rb,ub,in,own; };
    int loc[KL],rloc[RES?KL:1],uloc[KEEP?KL:1],n=0,sq=-1,zc=0; U4 there=0,up=0,down=0,left=0,right=0;
    UNROLL
    for(int k=0;k<KL;++k){ const int i=(tl>>1)+k*ST,p=i%BOX,ly=p/BW-1,lx=p%BW-1; if(RES) rloc[RES?k:0]=(ly*l.W+lx)*(int)l.r.place; if(KEEP) uloc[KEEP?k:0]=(ly*l.W+lx)*(int)l.u.place;
      there|=(U4)(i<NP)<<k; up|=(U4)(ly<0)<<k; down|=(U4)(ly>=KY*UY)<<k; left|=(U4)(lx<0)<<k; right|=(U4)(lx>=KX*UX)<<k; }
    if(!Px){ for(int c=tl;c<l.C;c+=LT) ab[c]=make_float2(1,0); meet(1,LT); }
    auto lay=[&](int z){ zc=z;
      UNROLL
      for(int k=0;k<KL;++k){ const int i=(tl>>1)+k*ST,p=i%BOX; loc[k]=(int)layers(l.x,z+i/BOX)+((p/BW-1)*l.W+p%BW-1)*(int)l.x.place; } };
    auto look=[&](const Spot&p){ const int zl=max(p.z0-HD,0),nz=min(p.z0+Z-1+HD,l.D-1)-zl+1; At a; const U4 xy=p.y0*l.W+p.x0; a.z=zl%l.x.m; a.base=(p.s*l.D+zl)/l.x.m*l.x.layer+xy*l.x.place+h; if(RES) a.rb=p.s*l.r.layer+xy*l.r.place+h; if(KEEP) a.ub=p.s*l.u.layer+xy*l.u.place+h; a.s=p.s; a.c0=p.c0; a.in=there;
      if(p.y0==0) a.in&=~up; if(p.x0==0) a.in&=~left; if(p.y0+KY*UY>=l.H) a.in&=~down; if(p.x0+KX*UX>=l.W) a.in&=~right; if(!whole||nz<ZA)
        for(int k=0;k<KL;++k){ const int i=(tl>>1)+k*ST,q=i%BOX,y=p.y0+q/BW-1,x=p.x0+q%BW-1; if(y>=l.H||x>=l.W||i>=nz*BOX) a.in&=~(1u<<k); }
      if(KEEP) a.own=p.part==0?a.in&~(up|down|left|right):0; return a; };
    struct Step{ U4 x,r,u,in,own; int c8; };
    auto step=[&](const At&a,int j){ int c=a.c0+j; if(c>=l.CI) c-=l.CI; Step s; s.c8=c*2+h; const bool some=s.c8<C8&&!(skip&1); s.x=a.base+c*l.x.block; s.in=some?a.in:0; if(RES) s.r=a.rb+c*l.r.block; if(KEEP) s.u=a.ub+c*l.u.block,s.own=some?a.own:0; return s; };
    uint4 v[WN],r[RES?WN:1]; auto fetch=[&](const Step&s,int k,uint4&x,uint4&y){ const bool in=s.in>>k&1; x=get16(X+(in?s.x+loc[k]:0)); if(RES) y=get16(R+(in?s.r+rloc[k]:0)); };          // places outside the picture ask for any number: it is not used
    Spot ps=spot(i0); At me=look(ps),nx=me; Step cu=step(me,0); lay(me.z); if(i0<i1){
      UNROLL
      for(int q=0;q<WN;++q){ const Step s=q/KL?step(me,q/KL):cu; fetch(s,q%KL,v[q],r[RES?q:0]); } }
    for(int it=i0;it<i1;++it){ if(it+1<i1){ ps=next(ps,it+1); nx=look(ps); } else nx.in=0,nx.own=0;
      if(Px&&me.s!=sq){ meet(1,LT); for(int g=tl;g<o.G;g+=LT){ float q,m; finish(Px+((size_t)me.s*o.G+g)*3,o.N,o.cv,o.cm,o.eps,q,m); sh[g]=make_float2(q,m); } meet(1,LT);
        for(int c=tl;c<l.C;c+=LT){ const float2 q=sh[c/(l.C/o.G)]; const float a=q.x*o.g[c]; ab[c]=make_float2(a,__fmaf_rn(a,-q.y,o.b[c])); } meet(1,LT); sq=me.s; }
      for(int j=0;j<l.CI;++j,++n){ if(j+M==l.CI&&nx.z!=zc) lay(nx.z); const Step on=j+M<l.CI?step(me,j+M):step(nx,j+M-l.CI),s1=M==1?on:j+1<l.CI?step(me,j+1):step(nx,0); float a[8],e[8]; const U4 at=abf+(cu.c8<C8?cu.c8*64:0),A=sb+(n&1)*NA;
        UNROLL
        for(int k=0;k<4;++k){ const uint4 q=sh_get(at,k*16); a[2*k]=__uint_as_float(q.x); e[2*k]=__uint_as_float(q.y); a[2*k+1]=__uint_as_float(q.z); e[2*k+1]=__uint_as_float(q.w); }
        TICK(1) if(n>=2) bar_wait(empty+(n&1),((n>>1)-1)&1); TICK(0)
        if(!(skip&1))
        UNROLL
        for(int k=0;k<KL;++k){ const int q=k%WN; const uint4 x=v[q],y=r[RES?q:0]; float f[8]; const U4 x4[4]={x.x,x.y,x.z,x.w},z4[4]={y.x,y.y,y.z,y.w};
          UNROLL
          for(int i=0;i<4;++i){ f[2*i]=__fmaf_rn(a[2*i],lo<T>(x4[i]),e[2*i]); f[2*i+1]=__fmaf_rn(a[2*i+1],hi<T>(x4[i]),e[2*i+1]); if(RES) f[2*i]+=lo<T>(z4[i]),f[2*i+1]+=hi<T>(z4[i]); }
          if(WN<=KL){ if(k+WN<KL) fetch(cu,k+WN,v[q],r[RES?q:0]); else fetch(on,(k+WN)%KL,v[q],r[RES?q:0]); }
          else{                                                                  // several steps ahead: move up, ask for the last
            UNROLL
            for(int m=0;m+1<M;++m){ v[(m*KL+k)%WN]=v[((m+1)*KL+k)%WN]; if(RES) r[RES?(m*KL+k)%WN:0]=r[RES?((m+1)*KL+k)%WN:0]; }
            const int z=((M-1)*KL+k)%WN; fetch(on,k,v[z],r[RES?z:0]); }
          warp_meet();                                                          // the compiler would put all requests of a step together at its end, too late: so each stays with its piece
          U4 d[4]; bend8<T,ACT>(f,cu.in>>k&1?~0u:0u,d);
          const uint4 b=make_uint4(d[0],d[1],d[2],d[3]); if(there>>k&1) sh_put(A,k*ST*16,b); if(KEEP&&(cu.own>>k&1)) U[cu.u+uloc[KEEP?k:0]]=b; }
        TICK(2) to_unit(); warp_meet(); if(t%32==0) bar_arrive(full+(n&1)); TICK(3) cu=s1; }
      me=nx; }
    TELL(0) }
  else if(w<AW){                                                                // ---- readers: the answers and what is to be added, rounded once to 16 bits, written, and laid down in shared memory for the averages
    // a thread holds one place of a tile and works through its tiles of a round, 16 channels at a time (a `unit` below)
    static const int TM=AW/4,RN=(SL+QS-1)/QS,NU=QU*BK,WS=!ADD?1:NU%4==0?4:NU%3==0?3:NU<4?NU:1; const int ta=t,row=w%4*32+t%32,ry=row/UX,rx=row%UX,tm=w/4,k0=ta%K,rows=AT/K; const bool on=ta<rows*K; Sums a; const U4 col=*tmp+((U4)(w%4*32)<<16);
    auto none=[&](){
      UNROLL
      for(int k=0;k<8;++k) a.m[k]=0,a.a[k]=a.b[k]=a.c[k]=0; };
    const U4 Qb=fixed_at(Q),rb=Qb+tm*BK*4096+row*32,kb=Qb+k0/2*4096+k0%2*16; U4 yat[RN*QU],sat[RN*QU];
    auto rest=[&](const Lay&a,int q){ return layers(a,q%Z)+((q/Z/KX*UY+ry)*l.W+q/Z%KX*UX+rx)*a.place; };
    auto base=[&](const Lay&a,const Spot&p){ return (p.s*l.D+p.z0)/a.m*a.layer+(p.y0*l.W+p.x0)*a.place+(U4)(p.part*K/2)*a.block; };
    auto inside=[&](const Spot&p,int q){ return whole||(p.y0+q/Z/KX*UY+ry<l.H&&p.x0+q/Z%KX*UX+rx<l.W); };
    UNROLL
    for(int e=0;e<RN*QU;++e){ const int q=e/QU*QS+e%QU*TM+tm; yat[e]=q<SL?rest(l.y,q):0; sat[e]=ADD&&q<SL?rest(l.s,q):0; }
    U4 z[WS][8]; Spot p=spot(i0); U4 bs=ADD?base(l.s,p):0;
    // what is added to unit m of round r (blocks of 16 channels: 32 bytes at once), asked for WS units earlier
    auto ask=[&](const Spot&p,U4 bs,int r,int m,U4*d){ const int e=r*QU+m/BK,b=m%BK,q=r*QS+m/BK*TM+tm; const U4 at=q<SL&&inside(p,q)?bs+sat[e]+b*l.s.block:0; if(!l.s.last) get32(d,S+at); else{ uint4 v=get16(S+at); d[0]=v.x; d[1]=v.y; d[2]=v.z; d[3]=v.w; if(2*b+1<K){ v=get16(S+at+1); d[4]=v.x; d[5]=v.y; d[6]=v.z; d[7]=v.w; } } };
    none(); if(ADD&&i0<i1&&!(skip&2))
      UNROLL
      for(int m=0;m<WS;++m) ask(p,bs,0,m,z[m]);
    for(int it=i0;it<i1;++it){ const int j=it-i0,hv=j%HV; const bool more=it+1<i1; const Spot nx=more?next(p,it+1):p; const U4 bn=ADD?base(l.s,nx):0,by=base(l.y,p);
      bar_wait(done+hv,(j/HV)&1); unit_seen(); TICK(0) if(skip&2){ warp_meet(); if(t%32==0) bar_arrive(freed+hv); continue; }
      for(int r=0;r<RN;++r){
        UNROLL
        for(int m=0;m<NU;++m){ const int u=m/BK,b=m%BK,q=r*QS+u*TM+tm; const bool two=2*b+1<K; if(q>=SL) continue; float f[16]; U4 d[8],s[8]; const U4 at=col+hv*CW+q*N+b*16;
          if(two) tm_read<16>(f,at); else tm_read<8>(f,at);
          if(ADD){
            UNROLL
            for(int k=0;k<8;++k) s[k]=z[m%WS][k];
            if(m+WS<NU) ask(p,bs,r,m+WS,z[m%WS]); else if(r+1<RN) ask(p,bs,r+1,m+WS-NU,z[m%WS]); else if(more) ask(nx,bn,0,m+WS-NU,z[m%WS]); }
          tm_ready();
          UNROLL
          for(int k=0;k<8;++k){ if(k>=4&&!two){ d[k]=0; continue; } float g=f[2*k],h=f[2*k+1]; if(ADD) g+=lo<T>(s[k]),h+=hi<T>(s[k]); d[k]=pack<T>(g,h); }
          const bool in=inside(p,q); if(!whole&&!in)                             // places beyond the edge of the picture count as zeros
            UNROLL
            for(int k=0;k<8;++k) d[k]=0;
          sh_put(rb,(u*TM*BK+b)*4096,make_uint4(d[0],d[1],d[2],d[3])); if(two) sh_put(rb,(u*TM*BK+b)*4096+16,make_uint4(d[4],d[5],d[6],d[7]));
          if(in){ uint4*const to=Y+by+yat[r*QU+u]+b*l.y.block; if(!l.y.last) put32(to,d); else{ to[0]=make_uint4(d[0],d[1],d[2],d[3]); if(two) to[1]=make_uint4(d[4],d[5],d[6],d[7]); } } }
        TICK(2) if(r==RN-1){ unit_free(); warp_meet(); if(t%32==0) bar_arrive(freed+hv); }
        meet(2,AT); TICK(3)
        // the averages: a thread adds 8 channels of its rows of this round in 32 bits (a square of a 16-bit number is exact there), and turns the two sums into whole numbers once. Which rows go together depends on the place in the square only
        if(on){ const int nr=min(QS,SL-r*QS)*128; float m8[8],q8[8]; bool far=false;
          UNROLL
          for(int k=0;k<8;++k) m8[k]=q8[k]=0;
          for(int i=ta/K;i<nr;i+=4*rows){ uint4 v[4];
            UNROLL
            for(int u=0;u<4;++u){ const int y=i+u*rows; v[u]=y<nr?sh_get(kb,y*32+(y>>7)*(BK-1)*4096):make_uint4(0,0,0,0); }
            UNROLL
            for(int u=0;u<4;++u){ const U4 a4[4]={v[u].x,v[u].y,v[u].z,v[u].w};
              UNROLL
              for(int k=0;k<8;++k){ const float x=k&1?hi<T>(a4[k/2]):lo<T>(a4[k/2]); m8[k]+=x; q8[k]=__fmaf_rn(x,x,q8[k]); } } }
          UNROLL
          for(int k=0;k<8;++k){ far|=!(q8[k]<1073741824.f); a.m[k]+=whole64(m8[k]*UP); add96(a.a[k],a.b[k],a.c[k],(U8)whole64(q8[k]*4294967296.f)); }          // below 2^30 a sum of squares fits, and every number was below 2^15
          if(far) atomicAdd(over+p.s,1); }
        TICK(5) meet(2,AT); TICK(6) }
      if(!more||nx.s!=p.s||nx.part!=p.part){                                    // the next region belongs to another square: hand in the sums, one of the three numbers after the other
        I8*const sc=(I8*)Q; static const int CN=(N+AT-1)/AT; I8 sum[CN][3]={};
        UNROLL
        for(int j3=0;j3<3;++j3){ if(on)
            UNROLL
            for(int k=0;k<8;++k) sc[ta*8+k]=j3==0?a.m[k]:j3==1?(I8)a.a[k]:(I8)(((U8)a.c[k]<<32)|a.b[k]);
          meet(2,AT);
          UNROLL
          for(int n=0;n<CN;++n){ const int c=ta+n*AT; if(c<N) for(int i=0;i<rows;++i) sum[n][j3]+=sc[(i*K+c/8)*8+c%8]; }
          meet(2,AT); }
        
        UNROLL
        for(int n=0;n<CN;++n){ const int c=ta+n*AT; if(c<N){ I8*const d=P+((size_t)p.s*l.Gb+p.part*(l.Gb/l.parts)+c/(l.parts*N/l.Gb))*3; atomicAdd((U8*)d,(U8)sum[n][0]); atomicAdd((U8*)d+1,(U8)sum[n][1]); atomicAdd((U8*)d+2,(U8)sum[n][2]); } }
        none(); }
      p=nx; bs=bn; TICK(7) }
    TELL(1) }
  else{                                                                         // ---- one thread starts the matrix instructions and brings the weights
    const U4 col=*tmp; const int all=l.CI*ES,total=(i1-i0)*all; const bool mul=!(skip&4),copy=!STAY&&!(skip&8); const U8 B0=matrix(B,RK*N*16,128); int n=0,e=0,pw=-1,ph=0;
    // the weights run past in WB buffers: which piece is asked for next (region, 16 inputs, layer step), and into which buffer
    Spot as=spot(i0); int ai=i0,aj=0,ac=as.c0,ak=0,an=0,ab_=0,sl=0,sp=0,back=0,bp=0;
    auto weigh=[&](){ int k=as.k0+ak; if(k>=ES) k-=ES; if(elect()){ bring_expect(got+ab_,NB); bring(B+ab_*(size_t)NB,(const char*)V+(size_t)((as.part*l.CI+ac)*ES+k)*NB,NB,got+ab_); } ++an; if(++ab_==WB) ab_=0; if(++ak==ES){ ak=0; if(++ac==l.CI) ac=0; if(++aj==l.CI){ aj=0; if(++ai<i1){ as=next(as,ai); ac=as.c0; } } } };
    if(copy) for(int x=0;x<min(WB,total);++x) weigh();
    Spot p=spot(i0); for(int it=i0;it<i1;++it){ if(it>i0) p=next(p,it); const int j=it-i0,hv=j%HV,zl=max(p.z0-HD,0),zz=min(p.z0+Z-1+HD,l.D-1); TICK(4) if(j>=HV){ bar_wait(freed+hv,(j/HV-1)&1); unit_seen(); } TICK(0)
      if(STAY&&p.part!=pw){ if(pw>=0) bar_wait(empty+((n-1)&1),((n-1)>>1)&1); if(elect()){ bring_expect(got,all*NB); for(int k=0;k<all;++k){ const int q=(k+blockIdx.x)%all; bring(B+q*(size_t)NB,(const char*)V+(size_t)(p.part*all+q)*NB,NB,got); } } bar_wait(got,ph&1); ++ph; pw=p.part; } TICK(1)
      U4 was=0;                                                                // which layers of answers have got something already
      for(int c=0;c<l.CI;++c,++n){ bar_wait(full+(n&1),(n>>1)&1); TICK(2) const U8 A0=matrix(shm+(n&1)*NA,NP*16,BW*16);
        for(int i=0;i<ES;++i,++e){ int kd=p.k0+i; if(kd>=ES) kd-=ES; const U4 old=was; if(copy){ bar_wait(got+sl,sp); TICK(3) }
          if(elect()){ const U8 Be=B0+(U8)((STAY?c*ES+i:sl)*(NB/16)); const U4 to=col+hv*CW; if(mul)
            UNROLL
            for(int k=0;k<KY*KX;++k){ const U8 At=A0+(U8)(k/KX*UY*BW+k%KX*UX); if(RK==1){
                UNROLL
                for(int z=0;z<Z;++z){ const int zi=p.z0+z+kd-HD; if(zi>=0&&zi<l.D){ const bool fresh=!(old>>z&1); was|=1u<<z; const U8 A1=At+(U8)((zi-zl)*BOX); const U4 id=order<T>(N);
                    UNROLL
                    for(int q=0;q<9;++q) unit(to+(k*Z+z)*N,A1+(U8)(q/3*BW+q%3),Be+(U8)(q*2*N),id,!(fresh&&q==0)); } } }
              else for(int zi=zl;zi<=zz;++zi){ const int za=max(p.z0,zi-HD),zb=min(p.z0+Z-1,zi+HD),nn=zb-za+1; const U8 A1=At+(U8)((zi-zl)*BOX); const U4 at=to+(k*Z+za-p.z0)*N,id=order<T>(nn*N); const U8 B1=Be+(U8)((za-(zi-HD))*N); if(c==0){          // the very first number of every answer replaces what is there
                  for(int z=za;z<=zb;++z) unit(to+(k*Z+z-p.z0)*N,A1,Be+(U8)((z-(zi-HD))*N),order<T>(N),zi!=max(z-HD,0)); } else unit(at,A1,B1,id,true);
                UNROLL
                for(int q=1;q<9;++q) unit(at,A1+(U8)(q/3*BW+q%3),B1+(U8)(q*2*RK*N),id,true); } }
            if(copy) bar_after(used+sl); }
          TICK(4)
          if(copy){ if(++sl==WB) sl=0,sp^=1; if(e>0){ if(an<total){ bar_wait(used+back,bp); weigh(); } if(++back==WB) back=0,bp^=1; } TICK(5) } }
        if(elect()) bar_after(empty+(n&1)); }
      if(elect()) bar_after(done+hv); }
    for(int j=max(i1-i0-HV,0);j<i1-i0;++j) bar_wait(freed+j%HV,(j/HV)&1); tm_give(col,HV*CW); TELL(2) } }
// ---- handle. way: 0 as chosen for this layer; others for measuring; +16*skip; +256 X, +512 R, +1024 U, +2048 S, +4096 Y lie in blocks of 16 channels; +8192 X, +16384 S: two layers side by side in a picture. -1: not a layer this step can do. V: weights laid down for RK layer steps side by side (see rkx)
static int ce2(size_t a,size_t b){ return (int)((a+b-1)/b); }
struct Args{ ST q; int B; Wide l; Norm o; const void*X,*R,*V,*S; const I8*Px; void*Y,*U; I8*P; int*over; };
template<class T,int ACT,bool RES,bool KEEP,bool ADD,int N,int KD,int KY,int KX,int Z,int ZA,int HV,bool STAY,int QS> static int flow_(const Args&a,int CO){ typedef Plan<T,ACT,RES,KEEP,ADD,N,KD,KY,KX,Z,ZA,HV,STAY,QS> G; static_assert(HV*G::CW<=512&&(KD==1||KD==3)&&G::SL>0&&G::QU*G::AW==QS*4,"unit"); if((!STAY&&(a.l.C+15)/16<4)||(a.l.C+15)/16<G::AHEAD) return -1; Wide l=a.l; if(l.D%Z||CO%N||l.Gb%(CO/N)||l.D%l.x.m||Z%l.s.m) return -1;
  { int most=0; for(int z=0;z<l.D;z+=Z) most=max(most,min(z+Z-1+G::HD,l.D-1)-max(z-G::HD,0)+1); if(most>ZA) return -1; }
  l.parts=CO/N; l.CI=(l.C+15)/16; l.rx=ce2(l.W,UX*KX); l.ry=ce2(l.H,UY*KY); l.zs=l.D/Z; l.items=l.parts*l.B*l.zs*l.ry*l.rx; size_t n=(G::fixed(l.CI)+127)/128*128; l.tab=(int)n; n+=((a.o.G+1)/2*2+l.C+9+2*G::WB)*8; if(n>MOST) return -1; if(!a.q&&!a.X) return G::RK;
  return launch(flow<T,ACT,RES,KEEP,ADD,N,KD,KY,KX,Z,ZA,HV,STAY,QS>,min(units(),l.items),TH,n,a.q,l,a.o,(const uint4*)a.X,(const uint4*)a.R,a.Px,(const uint4*)a.V,(const uint4*)a.S,(uint4*)a.Y,(uint4*)a.U,a.P,a.over); }
// ---- the third kernel: 48 channels with depth, as one flow along the depth. A unit takes a column of 2 tiles through all D layers of a square. Every layer of inputs is loaded once and goes to the answers of the layer before, its own and the next, in one instruction.
// What the card showed: the matrix unit runs dry whenever the thread that feeds it has to work something out first; bells cost it nothing. Two instructions that fill some of the same columns, but not exactly the same ones, may pass each other (PTX ISA 9.7.18.6.2), and that is so from one layer
// of inputs to the next: a tile's next layer waits until its last one is done. So each tile has a thread of its own that feeds the unit, and while one waits or works out addresses, the unit works for the other. The unit's memory is a ring of RS layers of answers for each tile; the readers leave zeros
// where they have read, so every instruction only adds and none has to be narrower
namespace deep{
static const int N=48,RS=5,KX=2,AW=12,LW=10,AT=AW*32,LT=LW*32,TH=AT+LT+64,BW=UX*KX+2,BH=UY+2,NP=BW*BH,NA=NP*96,NB=9*3*N*32,AB=3,BN=8,K=6;          // AB buffers of a layer of inputs: one at the unit, one being bent, one on its way
template<class T,bool ADD> __global__ void __launch_bounds__(TH,1) flow(Wide l,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
#ifdef EMU
  char*const shm=emu_shm;
#else
  extern __shared__ __align__(128) char shm[];
#endif
  const int t=threadIdx.x,w=t/32,D=l.D,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),total=(i1-i0)*D;
  char*const B=shm+AB*NA; float2*const sh=(float2*)(shm+l.tab),*const ab=sh+(l.Ga+1)/2*2; U8*const full=(U8*)(ab+l.C),*const raw=full+AB,*const freed=raw+AB,*const turn=freed+2*RS,*const got=turn+2*BN; U4*const tmp=(U4*)(got+1);
  struct Col{ int s,y0,x0; }; auto spot=[&](int i){ Col p; p.x0=i%l.rx*(KX*UX); i/=l.rx; p.y0=i%l.ry*UY; p.s=i/l.ry; return p; }; auto next=[&](const Col&p){ Col q=p; if((q.x0+=KX*UX)>=l.W){ q.x0=0; if((q.y0+=UY)>=l.H) q.y0=0,++q.s; } return q; };
  auto through=[&](int k,int g){ bar_wait(turn+k*BN+g%BN,(g/BN)&1); };           // the unit is through with tile k of layer g of this unit's share
  auto lay=[&](const Lay&a,int z){ return (U4)(z>>(a.m-1))*a.layer+(U4)(z&(a.m-1))*a.side; };          // a.m is 1 or 2: dividing by a number the compiler doesn't know takes a lone warp some 250 clocks
  CLOCK(8)
#ifdef CLOCKS
  const int skip=l.skip;
#else
  static const int skip=0;
#endif
  if(w==AW+LW){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<AB;++k){ bar_new(full+k,LW); bar_new(raw+k,3*BH); } for(int k=0;k<2*RS;++k) bar_new(freed+k,AW); for(int k=0;k<2*BN;++k) bar_new(turn+k); bar_new(got); } }
  __syncthreads();
  if(w>=AW&&w<AW+LW){                                                           // ---- loaders. A step is a layer of the column and its neighbours, 48 inputs. It comes line by line in big copies, which nobody has to wait for, one step ahead and into the very buffer where the bent numbers will lie
    // a thread holds 8 inputs (j) of KL places. The raw numbers lie 16 side by side, the matrix unit wants 8: so everybody first takes its own out, and only then anybody writes
    const int tl=t-AT,j=tl%K,c=j/2,h=j%2,pi=tl/K,u=w-AW+t%32*LW,cc=u/BH,cy=u%BH; static const int PT=LT/K,KL=(NP+PT-1)/PT; const bool mine=pi<PT,copier=u<3*BH,tail=(tl/32*32)/K+(KL-1)*PT<NP;          // tail: somebody in this warp has a last piece
     const int C8=l.C/8; const U4 sb=fixed_at(shm),abf=fixed_at(ab); int sq=-1; U4 there=0,up=0,down=0,left=0,right=0; float a[8],e[8];
    UNROLL
    for(int k=0;k<KL;++k){ const int i=pi+k*PT,ly=i/BW-1,lx=i%BW-1; there|=(U4)(mine&&i<NP)<<k; up|=(U4)(ly<0)<<k; down|=(U4)(ly>=UY)<<k; left|=(U4)(lx<0)<<k; right|=(U4)(lx>=KX*UX)<<k; }
    if(!Px){ for(int c=tl;c<l.C;c+=LT) ab[c]=make_float2(1,0); }
    auto look=[&](const Col&p){ U4 in=j<C8?there:0; if(p.y0==0) in&=~up; if(p.x0==0) in&=~left; if(p.y0+UY>=l.H) in&=~down; if(p.x0+KX*UX>=l.W) in&=~right; if(p.y0+UY>l.H||p.x0+KX*UX>l.W)
        for(int k=0;k<KL;++k){ const int i=pi+k*PT; if(p.y0+i/BW-1>=l.H||p.x0+i%BW-1>=l.W) in&=~(1u<<k); }
      return in; };
    auto ask=[&](const Col&p,int z,int g){ if(g>=AB){ through(0,g-AB); through(1,g-AB); } if(copier){ const int y=p.y0+cy-1,xa=max(p.x0-1,0),wide=min(p.x0+KX*UX,l.W-1)-xa+1,at=cy*BW+xa-p.x0+1; const bool last=l.x.last,some=y>=0&&y<l.H&&!(skip&1)&&(!last||cc==0); const int n=some?(last?wide*C8*16:wide*32):0;
        bring_expect(raw+g%AB,n); if(some) bring(shm+g%AB*NA+(last?at*C8*16:(cc*NP+at)*32),X+(U4)(p.s*D+z)*l.x.layer+(U4)cc*l.x.block+(U4)(y*l.W+xa)*l.x.place,n,raw+g%AB); } };
    Col p=spot(i0),f=p; int z=0,fz=0; U4 in=look(p); if(total>0) ask(f,0,0);
    for(int g=0;g<total;++g){ if(++fz==D) fz=0,f=next(f); if(g+1<total) ask(f,fz,g+1); TICK(0) bar_wait(raw+g%AB,(g/AB)&1); TICK(1)
      if(p.s!=sq){ meet(1,LT); if(Px){ for(int g=tl;g<o.G;g+=LT){ float q,m; finish(Px+((size_t)p.s*o.G+g)*3,o.N,o.cv,o.cm,o.eps,q,m); sh[g]=make_float2(q,m); } meet(1,LT);
          for(int c=tl;c<l.C;c+=LT){ const float2 q=sh[c/(l.C/o.G)]; const float a=q.x*o.g[c]; ab[c]=make_float2(a,__fmaf_rn(a,-q.y,o.b[c])); } meet(1,LT); } sq=p.s;
        UNROLL
        for(int k=0;k<4;++k){ const uint4 q=sh_get(abf+(j<C8?j*64:0),k*16); a[2*k]=__uint_as_float(q.x); e[2*k]=__uint_as_float(q.y); a[2*k+1]=__uint_as_float(q.z); e[2*k+1]=__uint_as_float(q.w); } }
      if(!(skip&1)){ uint4 v[KL]; const U4 A=sb+g%AB*NA,fr=A+(l.x.last?j*16:c*NP*32+h*16),st=l.x.last?C8*16:32,to=A+j*NP*16;
        UNROLL
        for(int k=0;k<KL;++k) if(k<KL-1||tail) v[k]=sh_get(in>>k&1?fr+(pi+k*PT)*st:sb,0);
        meet(1,LT);
        UNROLL
        for(int k=0;k<KL;++k){ if(k==KL-1&&!tail) break; const uint4 x=v[k]; float f[8]; const U4 x4[4]={x.x,x.y,x.z,x.w}; U4 d[4];
          UNROLL
          for(int i=0;i<4;++i){ f[2*i]=__fmaf_rn(a[2*i],lo<T>(x4[i]),e[2*i]); f[2*i+1]=__fmaf_rn(a[2*i+1],hi<T>(x4[i]),e[2*i+1]); }
          bend8<T,1>(f,in>>k&1?~0u:0u,d); if(there>>k&1) sh_put(to+(pi+k*PT)*16,0,make_uint4(d[0],d[1],d[2],d[3])); } }
      TICK(2) to_unit(); warp_meet(); if(t%32==0) bar_arrive(full+g%AB); if(++z==D){ z=0; p=next(p); in=look(p); } TICK(3) }
    TELL(0) }
  else if(w<AW){                                                                // ---- readers: all of them one tile of one layer at a time; a warp has 16 channels of 32 places, a thread one place
    const int b=w/4,row=w%4*32+t%32,ry=row/UX,rx=row%UX,lane=t%32; const U4 col=*tmp+b*16+((U4)(w%4*32)<<16); float m[32]; U4 r[8]; I8 sm=0; U4 sa=0,sb=0,sc=0;          // m: sums of 16 channels and of their squares over a column
    auto zero=[&](){
      UNROLL
      for(int k=0;k<32;++k) m[k]=0; };
    auto place=[&](const Lay&a,const Col&p,int k){ return (U4)((p.y0+ry)*l.W+p.x0+k*UX+rx)*a.place+(U4)b*a.block; }; auto inside=[&](const Col&p,int k){ return p.y0+ry<l.H&&p.x0+k*UX+rx<l.W; };
    auto ask=[&](const Col&p,int z,int k){ if(!ADD||(skip&2)) return; const uint4*const f=S+(inside(p,k)?lay(l.s,p.s*D+z)+place(l.s,p,k):0); if(!l.s.last) get32(r,f); else{ const uint4 u=get16(f),v=get16(f+1); r[0]=u.x; r[1]=u.y; r[2]=u.z; r[3]=u.w; r[4]=v.x; r[5]=v.y; r[6]=v.z; r[7]=v.w; } };
    UNROLL
    for(int s=0;s<2*RS;++s) tm_zero(col+s*N);
    tm_zeroed(); unit_free(); warp_meet(); if(lane==0) for(int s=0;s<2*RS;++s) bar_arrive(freed+s);
    zero(); Col p=spot(i0); if(total>0) ask(p,0,0); int A=0,s=0;
    for(int it=i0;it<i1;++it){ const bool more=it+1<i1; const Col nx=more?next(p):p; for(int z=0;z<D;++z,++A,s=s+1==RS?0:s+1) for(int k=0;k<KX;++k){ const U4 at=col+(k*RS+s)*N; TICK(0) through(k,z+1<D?A+1:A); unit_seen(); TICK(1)
          float f[16]; if(!(skip&2)) tm_read<16>(f,at); tm_ready(); tm_zero(at); if(!(skip&2)){ const bool in=inside(p,k); const U4 mask=in?~0u:0u; U4 d[8];          // places beyond the edge of the picture count as zeros
            UNROLL
            for(int k=0;k<8;++k){ if(ADD) f[2*k]+=lo<T>(r[k]),f[2*k+1]+=hi<T>(r[k]); d[k]=pack<T>(f[2*k],f[2*k+1])&mask; }
            uint4*const y=Y+lay(l.y,p.s*D+z)+place(l.y,p,k); if(in){ if(!l.y.last) put32(y,d); else{ y[0]=make_uint4(d[0],d[1],d[2],d[3]); y[1]=make_uint4(d[4],d[5],d[6],d[7]); } }
            if(k+1<KX) ask(p,z,k+1); else if(z+1<D) ask(p,z+1,0); else if(more) ask(nx,0,0);
            // the averages: a thread adds its 16 channels over all tiles and layers of a column in 32 bits (a square of a 16-bit number is exact there)
            UNROLL
            for(int k=0;k<8;++k){ const float x=lo<T>(d[k]),z=hi<T>(d[k]); m[2*k]+=x; m[2*k+1]+=z; m[16+2*k]=__fmaf_rn(x,x,m[16+2*k]); m[17+2*k]=__fmaf_rn(z,z,m[17+2*k]); } }
          TICK(2) tm_zeroed(); unit_free(); warp_meet(); if(lane==0) bar_arrive(freed+k*RS+s); TICK(3) }
      if(!(skip&2)){                                                            // then the 32 threads of a warp add up: in five steps each hands half of its sums to a partner, until everyone holds one sum of all 32 places; it becomes a whole number here. Which numbers go together depends on the place in the square only
        UNROLL
        for(int h=16;h;h>>=1){ const bool up=lane&h;
          UNROLL
          for(int i=0;i<h;++i){ const float keep=up?m[i+h]:m[i],give=up?m[i]:m[i+h]; m[i]=keep+other(give,h); } }
        if(lane<16) sm+=whole64(m[0]*UP); else{ if(!(m[0]<1073741824.f)) atomicAdd(over+p.s,1); add96(sa,sb,sc,(U8)whole64(m[0]*4294967296.f)); }          // below 2^30 a sum of squares fits, and every number was below 2^15
        zero(); if(!more||nx.s!=p.s){ I8*const d=P+((size_t)p.s*l.Gb+(b*16+lane%16)/(N/l.Gb))*3; if(lane<16) atomicAdd((U8*)d,(U8)sm); else{ atomicAdd((U8*)d+1,(U8)sa); atomicAdd((U8*)d+2,((U8)sc<<32)|sb); } sm=0; sa=sb=sc=0; } }          // the next column belongs to another square: hand in
      p=nx; TICK(4) }
    TELL(1) }
  else{                                                                         // ---- two threads feed the matrix unit, one for each tile
    const int k=w-AW-LW; const U4 to=*tmp+k*RS*N; const U8 B0=matrix(B,3*N*16,128); const bool mul=!(skip&4); if(k==0&&elect()){ bring_expect(got,3*NB); for(int e=0;e<3;++e){ const int q=(e+blockIdx.x)%3; bring(B+q*(size_t)NB,(const char*)V+q*(size_t)NB,NB,got); } } bar_wait(got,0); TICK(0)
    for(int g=0,z=0;g<total;++g,z=z+1==D?0:z+1){ const int za=max(z-1,0),zb=min(z+1,D-1),sa=(g-z+za)%RS,all=zb-za+1,one=min(all,RS-sa);          // answers za..zb; the ring may cut them in two pieces
      const U8 A0=matrix(shm+g%AB*NA,NP*16,BW*16)+(U8)(k*UX),b1=B0+(U8)((za-(z-1))*N),b2=b1+(U8)(one*N); const U4 i1_=order<T>(one*N),i2=order<T>((all-one)*N);
      for(int f=z?z+1:0;f<=zb;++f){ const int A=g-z+f; bar_wait(freed+k*RS+A%RS,(A/RS)&1); } TICK(1) bar_wait(full+g%AB,(g/AB)&1); TICK(2) if(g) through(k,g-1); unit_seen(); TICK(3)
      if(elect()){ if(mul)
          UNROLL
          for(int c=0;c<3;++c)
            UNROLL
            for(int q=0;q<9;++q){ const U8 A1=A0+(U8)(c*NP*2+q/3*BW+q%3),o=(U8)(c*(NB/16)+q*6*N); unit(to+sa*N,A1,b1+o,i1_,true); if(one<all) unit(to,A1,b2+o,i2,true); }
        bar_after(turn+k*BN+g%BN); } TICK(4) }
    for(int A=max(total-RS,0);A<total;++A) bar_wait(freed+k*RS+A%RS,(A/RS+1)&1); meet(3,64); if(k==0) tm_give(*tmp,512); TELL(2) } }
template<class T> static int flow_(const Args&a,int CO){ Wide l=a.l; if(CO!=N||N%l.Gb||(l.C+15)/16!=3||l.x.m!=1||l.D%l.s.m) return -1; l.parts=1; l.CI=3; l.rx=ce2(l.W,UX*KX); l.ry=ce2(l.H,UY); l.items=l.B*l.ry*l.rx;
  size_t n=(AB*(size_t)NA+3*(size_t)NB+127)/128*128; l.tab=(int)n; n+=((a.o.G+1)/2*2+l.C+2*AB+2*RS+2*BN+2)*8; if(n>MOST) return -1; if(!a.q&&!a.X) return 3;
#define DEEP(ADD) launch(flow<T,ADD>,min(units(),l.items),TH,n,a.q,l,a.o,(const uint4*)a.X,a.Px,(const uint4*)a.V,(const uint4*)a.S,(uint4*)a.Y,a.P,a.over)
  return a.S?DEEP(true):DEEP(false); }
}
namespace lines{
template<class T,int ACT,bool RES,bool KEEP,bool ADD,int N,int KD,int KY,int KX,int Z,int ZA,int HV,bool STAY,int QU> static int flow_(const Args&a,int CO){ typedef Plan<T,ACT,RES,KEEP,ADD,N,KD,KY,KX,Z,ZA,HV,STAY,QU> G; static_assert(HV*G::CW<=512&&(KD==1||KD==3)&&G::SL>0,"unit"); if((!STAY&&(a.l.C+15)/16<4)||(a.l.C+15)/16<G::AHEAD) return -1; Wide l=a.l; if(l.D%Z||CO%N||l.Gb%(CO/N)||l.D%l.x.m||Z%l.s.m) return -1;
  { int most=0; for(int z=0;z<l.D;z+=Z) most=max(most,min(z+Z-1+G::HD,l.D-1)-max(z-G::HD,0)+1); if(most>ZA) return -1; }
  l.parts=CO/N; l.CI=(l.C+15)/16; l.rx=ce2(l.W,UX*KX); l.ry=ce2(l.H,UY*KY); l.zs=l.D/Z; l.items=l.parts*l.B*l.zs*l.ry*l.rx; size_t n=(G::fixed(l.CI)+127)/128*128; l.tab=(int)n; n+=((a.o.G+1)/2*2+l.C+10+2*G::WB)*8; if(n>MOST) return -1; if(!a.q&&!a.X) return G::RK;
  return launch(flow<T,ACT,RES,KEEP,ADD,N,KD,KY,KX,Z,ZA,HV,STAY,QU>,min(units(),l.items),TH,n,a.q,l,a.o,(const uint4*)a.X,(const uint4*)a.R,a.Px,(const uint4*)a.V,(const uint4*)a.S,(uint4*)a.Y,(uint4*)a.U,a.P,a.over); }
}
#define SHAPE5(...) (a.S?flow_<T,1,false,false,true,__VA_ARGS__>(a,CO):flow_<T,1,false,false,false,__VA_ARGS__>(a,CO))
#define LINES5(...) (a.S?lines::flow_<T,1,false,false,true,__VA_ARGS__>(a,CO):lines::flow_<T,1,false,false,false,__VA_ARGS__>(a,CO))
#define LINES3(...) (a.R?lines::flow_<T,2,true,true,false,__VA_ARGS__>(a,CO):act==2?lines::flow_<T,2,false,false,false,__VA_ARGS__>(a,CO):lines::flow_<T,0,false,false,false,__VA_ARGS__>(a,CO))
#define SHAPE3(...) (a.R?flow_<T,2,true,true,false,__VA_ARGS__>(a,CO):act==2?flow_<T,2,false,false,false,__VA_ARGS__>(a,CO):flow_<T,0,false,false,false,__VA_ARGS__>(a,CO))
// for quick builds: -DSHAPES=bits compiles only some of the shapes (bit 0..2 the volume's 48, 96, 256 channels, 3..6 its flat 24, 48, 96, 256, 7..11 the flat network's 32, 64, 128, 256, 320); the others then say -1
#ifndef SHAPES
#define SHAPES 4095
#endif
#if SHAPES>>0&1
#define S0(...) __VA_ARGS__
#else
#define S0(...) -1
#endif
#if SHAPES>>1&1
#define S1(...) __VA_ARGS__
#else
#define S1(...) -1
#endif
#if SHAPES>>2&1
#define S2(...) __VA_ARGS__
#else
#define S2(...) -1
#endif
#if SHAPES>>3&1
#define S3(...) __VA_ARGS__
#else
#define S3(...) -1
#endif
#if SHAPES>>4&1
#define S4(...) __VA_ARGS__
#else
#define S4(...) -1
#endif
#if SHAPES>>5&1
#define S5(...) __VA_ARGS__
#else
#define S5(...) -1
#endif
#if SHAPES>>6&1
#define S6(...) __VA_ARGS__
#else
#define S6(...) -1
#endif
#if SHAPES>>7&1
#define S7(...) __VA_ARGS__
#else
#define S7(...) -1
#endif
#if SHAPES>>8&1
#define S8(...) __VA_ARGS__
#else
#define S8(...) -1
#endif
#if SHAPES>>9&1
#define S9(...) __VA_ARGS__
#else
#define S9(...) -1
#endif
#if SHAPES>>10&1
#define S10(...) __VA_ARGS__
#else
#define S10(...) -1
#endif
#if SHAPES>>11&1
#define S11(...) __VA_ARGS__
#else
#define S11(...) -1
#endif
template<class T> static int five(const Args&a,int CO,int kd,int way){
  if(kd==3) switch(CO){ case 48: if(way!=1&&(a.l.C+15)/16==3) return S0(deep::flow_<T>(a,CO)); return S0(LINES5(48,3,1,1,4,5,2,true,2));          // the two want their weights laid down differently, so a layer asked for with way 0 never changes over
    case 96: return S1(way==1?LINES5(96,3,1,1,2,3,2,false,1):LINES5(96,3,1,1,4,4,1,false,ROUND96)); case 256: return S2(LINES5(128,3,1,2,2,2,1,false,1)); }
  if(kd==1) switch(CO){ case 24: return S3(SHAPE5(24,1,2,4,1,1,2,true,8)); case 48: return S4(SHAPE5(48,1,2,2,1,1,2,true,4)); case 96: return S5(SHAPE5(96,1,1,2,1,1,2,false,2)); case 256: return S6(WIDE5(128,1,1,2,1,1,2,false,1)); }
  return -1; }
template<class T> static int three(const Args&a,int act,int CO,int way){ switch(CO){ case 32: return S7(SHAPE3(32,1,2,4,1,1,2,true,8)); case 64: return S8(SHAPE3(64,1,2,2,1,1,2,true,4)); case 128: return S9(WIDE3(128,1,1,2,1,1,2,false,1)); case 256: return S10(WIDE3(128,1,1,2,1,1,2,false,1)); case 320: return S11(SHAPE3(160,1,1,1,1,1,2,false,1)); } return -1; }
extern "C" int flowx(ST q,int half,int act,int way,int B,int H,int W,int D,int C,int CO,int kd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const void*R,const I8*Px,const void*V,const void*S,void*Y,void*U,I8*P,int*over){ if(C%8||CO%8||Gb<1||CO%Gb||(Px&&(Ga<1||C%Ga))||act<0||act>2||(act==1?R!=0:S!=0)||(R&&act!=2)||(X&&R&&!U)) return -1; Args a={q,B,{H,W,D,B,C,0,0,Px?Ga:0,Gb,0,0,0,0,0,way>>4&15},{0},X,R,V,S,Px,Y,U,P,over};
  a.o.G=Ga; a.o.N=(I8)H*W*D*(Ga>0?C/Ga:1); const double n=(double)a.o.N; a.o.cv=(float)(1./4294967296./n/n); a.o.cm=(float)(1./65536./n); a.o.eps=eps; a.o.g=g; a.o.b=b; a.o.cb=0;
  const U4 hw=(U4)H*W; auto lay=[&](int bit,int c){ Lay l; const U4 blocks=(c+15)/16; l.last=!(way>>bit&1); l.m=l.last&&((bit==8&&(way>>13&1))||(bit==11&&(way>>14&1)))?2:1; l.side=c/8; l.place=l.last?l.m*(c/8):2; l.block=l.last?2:2*hw; l.layer=l.last?hw*l.m*(c/8):hw*blocks*2; return l; }; a.l.x=lay(8,C); a.l.r=lay(9,C); a.l.u=lay(10,C); a.l.s=lay(11,CO); a.l.y=lay(12,CO);
  way&=15; if(act==1) return half?five<HF>(a,CO,kd,way):five<BF>(a,CO,kd,way); if(D!=1||kd!=1) return -1; return half?three<HF>(a,act,CO,way):three<BF>(a,act,CO,way); }
