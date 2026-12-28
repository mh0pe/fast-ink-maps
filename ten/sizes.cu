// The planar net's changes between picture sizes, for Blackwell cards (Reader V3 in 16-bit floats, and inside Reader V5 in bfloat16):
//   rise:  one level of the way up in one step: the level below averaged, bent, through its 1x1 convolution (four places each, a shift), beside what comes across, through the 3x3 convolution, with averages
//   last:  the end of the net: average, bend, one weighted sum a place in 32 bits
// Averages: 32-bit float sums over chunks that depend on the place in the square only, then whole numbers.
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static int units(){ return 3; }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ const unsigned __int128 v=(((unsigned __int128)c<<64)|((U8)b<<32)|a)+z; a=(U4)v; b=(U4)(v>>32); c=(U4)(v>>64); }
static inline long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; return (long long)rint((double)x); }
#define SHM(name) char*const name=emu_shm;
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); full(f)<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, %4;\n\taddc.u32 %2, %2, 0;":"+r"(a),"+r"(b),"+r"(c):"r"((U4)z),"r"((U4)(z>>32))); }
#define SHM(name) extern __shared__ __align__(128) char name[];
#endif
#ifdef CLOCKS                                                                   // for measuring: how long the first thread of every job takes from mark to mark
__device__ unsigned long long clk[64]; extern "C" void clocksx(unsigned long long*o){ cudaMemcpyFromSymbol(o,clk,sizeof clk); unsigned long long z[64]={0}; cudaMemcpyToSymbol(clk,z,sizeof clk); }
#define START U4 c_[8]={0,0,0,0,0,0,0,0}; U4 l_=clock();
#define TICK(n) { const U4 n_=clock(); c_[n]+=n_-l_; l_=n_; }
#define TELL(job) if(threadIdx.x%32==0) for(int k=0;k<8;++k) atomicAdd(clk+(job)*8+k,(unsigned long long)c_[k]);
#else
#define START
#define TICK(n)
#define TELL(n)
#endif
static int most=2; extern "C" void sizeways(int n){ most=n; }                     // blocks a compute unit (for measuring)
#ifndef EMU
__host__ __device__
#endif
static int ce2(size_t a,size_t b){ return (int)((a+b-1)/b); }
// ---- sums over a warp: 32 numbers in every lane -> lane i holds the sum of all lanes' number i (31 exchanges)
#ifdef EMU
static float emu_give[1024][32];
DEV void fold(float*v){ const int t=threadIdx.x,l=t%32; for(int s=16;s;s>>=1){ for(int k=0;k<s;++k) emu_give[t][k]=l&s?v[k]:v[k+s]; emu::yield(2); for(int k=0;k<s;++k) v[k]=(l&s?v[k+s]:v[k])+emu_give[t^s][k]; emu::yield(2); } }
#else
template<int S> DEV void fold_(float*v){ const bool up=threadIdx.x&S;
  UNROLL
  for(int k=0;k<S;++k){ const float give=up?v[k]:v[k+S]; v[k]=(up?v[k+S]:v[k])+__shfl_xor_sync(0xffffffffu,give,S); } }
DEV void fold(float*v){ fold_<16>(v); fold_<8>(v); fold_<4>(v); fold_<2>(v); fold_<1>(v); }
#endif
// a lane's total: either a sum (kept in 64 bits, * 2^16) or a sum of squares (* 2^32, in 96 bits)
struct One{ I8 m; U4 c,bad; }; DEV void clear(One&o){ o={0,0,0}; }
DEV void add_sum(One&o,float s){ o.m+=__float2ll_rn(s*UP); }
DEV void add_squares(One&o,float q){ U4 x=(U4)o.m,y=(U4)((U8)o.m>>32); add96(x,y,o.c,(U8)__float2ll_rn(q*4294967296.f)); o.m=(I8)(((U8)y<<32)|x); o.bad|=!(q<1073741824.f); }
// totals of the block's 8 warps together, then into the square's. The warps are in `sets` halves with channels of their own, or all hold the same ones; which(j,set) tells a lane's channel and whether it is a sum of squares
template<int NB,class W> DEV void hand_in(One*a,I8*sc,int sets,W which,I8*P,int per,int*over){ const int t=threadIdx.x; __syncthreads();
  UNROLL
  for(int j=0;j<NB;++j){ sc[(j*256+t)*2]=a[j].m; sc[(j*256+t)*2+1]=a[j].c; } __syncthreads();
  if(t/32<sets)
    UNROLL
    for(int j=0;j<NB;++j){ I8 s=0; U8 lo2=0,hi2=0; const int set=t/32,at=(j*256+set*(256/sets)+t%32)*2; for(int w=0;w<8/sets;++w){ const I8 x=sc[at+w*64]; s+=x; lo2+=(U4)x; hi2+=((U8)sc[at+w*64+1]<<32)|((U8)x>>32); } int ch; bool sq; which(j,set,ch,sq); I8*const d=P+ch/per*3; if(sq){ atomicAdd((U8*)d+1,lo2); atomicAdd((U8*)d+2,hi2); } else atomicAdd((U8*)d,(U8)s); }
  bool bad=false;
  UNROLL
  for(int j=0;j<NB;++j) bad|=a[j].bad!=0,clear(a[j]);
  if(bad) atomicAdd(over,1); __syncthreads(); }
struct Rise{ int H,W,B,items; };                                                // squares of H x W places (the larger size)
// 16 bytes from the card's memory to a 32-bit address of shared memory, without waiting
#ifdef EMU
DEV void bring16at(U4 to,const void*from){ bring16(emu_shm+to,from); }
#else
DEV void bring16at(U4 to,const void*from){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(to),"l"(from):"memory"); }
#endif
// totals of a team of four warps together, then into the square's: tot[j] of lane i holds the sum (i < 16) or the squares of channel 16 j + i % 16; k: a meeting place of these 128 threads; sc: 2 KB
template<int NB> DEV void hand_in4(One*a,I8*sc,int u,int k,I8*P,int*over){ bool bad=false;
  UNROLL
  for(int j=0;j<NB;++j){ meet(k,128); sc[u*2]=a[j].m; sc[u*2+1]=a[j].c; meet(k,128);
    if(u<32){ I8 s=0; U8 lo2=0,hi2=0; for(int w=0;w<4;++w){ const I8 x=sc[(u+w*32)*2]; s+=x; lo2+=(U4)x; hi2+=((U8)sc[(u+w*32)*2+1]<<32)|((U8)x>>32); } I8*const d=P+(j*16+u%16)*3; if(u>=16){ atomicAdd((U8*)d+1,lo2); atomicAdd((U8*)d+2,hi2); } else atomicAdd((U8*)d,(U8)s); }
    bad|=a[j].bad!=0; clear(a[j]); }
  if(bad) atomicAdd(over,1); }
// four neighbouring lanes have four pieces of 32 bytes each: afterwards lane i has piece i of all four, so that what a warp writes at once lies side by side. (The card writes 128 bytes of one line as quickly as 32.)
DEV void swap_(U4*lower,U4*upper,int X){ const bool up=threadIdx.x&X;                         // the lower lane gives lower and takes what the upper one had as upper
#ifdef EMU
  static U4 emu_sw[1024][8]; const int t=threadIdx.x; for(int k=0;k<8;++k) emu_sw[t][k]=up?upper[k]:lower[k]; warp_meet(); for(int k=0;k<8;++k) (up?upper:lower)[k]=emu_sw[t^X][k]; warp_meet();
#else
  UNROLL
  for(int k=0;k<8;++k){ const U4 got=__shfl_xor_sync(0xffffffffu,up?upper[k]:lower[k],X); upper[k]=up?got:upper[k]; lower[k]=up?lower[k]:got; }
#endif
}
DEV void turn4(U4 (*p)[8]){ swap_(p[2],p[0],2); swap_(p[3],p[1],2); swap_(p[1],p[0],1); swap_(p[3],p[2],1); }
struct Walk{ int s,ny,nx,y,x; }; DEV Walk walk(int i,int ny,int nx){ const int r=i%(ny*nx); return {i/(ny*nx),ny,nx,r/nx,r%nx}; } DEV void next(Walk&a){ if(++a.x==a.nx){ a.x=0; if(++a.y==a.ny){ a.y=0; ++a.s; } } } DEV bool ends(const Walk&a){ return a.x==a.nx-1&&a.y==a.ny-1; }          // region after region, square after square
// ---- a region is 16 x 16 places. CI channels below, C from there, CK that come across (already bent). The box of the 3x3 convolution: 18 x 18 places, first the C channels, then the CK; every second place of a line side by side, then the ones between.
// One row of the matrix unit gives the answers of two places next to each other (from 3 x 4 neighbours): 20 % less of its time than one place a row, because it reads its places from shared memory much more slowly than it multiplies.
// Every warp has one job, region after region: five bring what comes across straight into the box, five average and bend the level below, four write the answers of the 1x1 convolution into the box, two teams of four read the 3x3 convolution's answers, one starts the unit.
// Two inputs of the 1x1, two sets of answers, two boxes, so nobody has to wait for the step behind
template<class T,int ACT,int CI,int C,int CK> __global__ void __launch_bounds__(736,1) rise(Rise l,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V1,const float*__restrict__ sh,const uint4*__restrict__ K,const uint4*__restrict__ V3,uint4*__restrict__ S,I8*__restrict__ P,int*over){
  SHM(shm) static const int BX=18,HX=BX/2,NP=BX*BX,GR=NP/2,LX=10,LP=LX*LX,LR=104,C4=4*C,CP=2*C,KX=CI/8,KC=C/8,KK=CK/8,P1=CI/16,P3=(C+CK)/16,N1=P1*2*C4,N3=P3*24*CP,NA=KX*LR,NB=(KC+KK)*NP,BOX=2; static_assert(BX*KK*2<=160&&LX*KX*2<=160&&C==32,"five warps; 32 channels"); const int t=threadIdx.x,w=t/32,lane=t%32,ry=l.H/16,rx=l.W/16,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),J=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)-i0,hl=l.H/2,wl=l.W/2;
  uint4*const W3=(uint4*)shm,*const W1=W3+N3,*const box=W1+N1,*const A=box+BOX*NB; I8*const sc=(I8*)(A+2*NA+32); U8*const bells=(U8*)(sc+512),*const afull=bells,*const aempty=bells+2,*const up=bells+4,*const upfree=bells+6,*const done=bells+8,*const freed=bells+10,*const kfull=bells+12,*const ufull=bells+14,*const empty=bells+16; U4*const tmp=(U4*)(bells+18);
  if(w==22){ tm_take(tmp,512); tm_permit(); if(elect()) for(int k=0;k<2;++k){ bar_new(afull+k,5); bar_new(aempty+k); bar_new(up+k); bar_new(upfree+k,4); bar_new(done+k); bar_new(freed+k,4); bar_new(kfull+k,5); bar_new(ufull+k,4); bar_new(empty+k); } }
  for(int k=t;k<N1+N3;k+=2944){ uint4 v[4];
    UNROLL
    for(int j=0;j<4;++j){ const int q=k+j*736; if(q<N1+N3) v[j]=q<N3?V3[q]:V1[q-N3]; }
    UNROLL
    for(int j=0;j<4;++j) if(k+j*736<N1+N3) W3[k+j*736]=v[j]; }
  to_unit(); __syncthreads(); const U4 col=*tmp; Walk at=walk(i0,ry,rx); START
  if(w<5){                                                                      // what comes across: a thread has one piece of a place and every second line
    static const int LN=BX*KK; const int c=t%LN%KK,bx=t%LN/KK,l0=t/LN; const bool some=t<2*LN; const U4 to=fixed_at(box)+((KC+c)*NP+(bx&1)*GR+l0*HX+(bx>>1))*16; const uint4 none=make_uint4(0,0,0,0); const size_t two=(size_t)2*l.W*KK;
    for(int j=0;j<J;++j,next(at)){ if(j>=BOX) bar_wait(empty+(j&1),((j>>1)-1)&1); TICK(0) const int x=at.x*16+bx-1,y=at.y*16+l0-1; const bool inx=some&&x>=0&&x<l.W; const uint4*from=K+(((I8)at.s*l.H+y)*l.W+x)*KK+c; const U4 here=to+(j&1)*NB*16;
      UNROLL
      for(int n=0;n<BX/2;++n){ const int yy=y+2*n; if(inx&&(U4)yy<(U4)l.H) bring16at(here+n*2*HX*16,from+n*two); else if(some) sh_put(here,n*2*HX*16,none); }
      TICK(1) brought(); to_unit(); warp_meet(); if(lane==0) bar_arrive(kfull+(j&1)); TICK(2) } TELL(0) }
  else if(w<10){                                                                // the level below: a thread has 8 channels of a place and every second line; the next region's numbers are asked for before this one's are bent
    static const int LN=LX*KX,ST=LX/2; const int u=t-160,c8=u%LN%KX,lx=u%LN/KX,l0=u/LN; const bool some=u<2*LN; const U4 to=fixed_at(A)+(c8*LR+l0*LX+lx)*16; float a[8],e[8]; int sq=-1; uint4 v[ST]; const size_t line_=(size_t)wl*KX; Walk ahead=at;
    auto ask=[&](){ const int x=min(max(ahead.x*8-1+lx,0),wl-1),y=ahead.y*8-1+l0; const uint4*const xs=X+((size_t)((U4)ahead.s*hl)*wl+x)*KX+c8;
      UNROLL
      for(int n=0;n<ST;++n) if(some) v[n]=xs[(size_t)min(max(y+2*n,0),hl-1)*line_]; };
    if(J>0) ask();
    for(int j=0;j<J;++j,next(at)){ if(at.s!=sq){ sq=at.s;
        UNROLL
        for(int k=0;k<8;++k){ const int c=c8*8+k; float r,m; finish(Px+((size_t)sq*CI+c)*3,o.N,o.cv,o.cm,o.eps,r,m); a[k]=r*o.g[c]; e[k]=__fmaf_rn(a[k],-m,o.b[c]); } }
      uint4 z[ST];
      UNROLL
      for(int n=0;n<ST;++n) z[n]=v[n];
      if(j+1<J){ next(ahead); ask(); } TICK(0) if(j>=2) bar_wait(aempty+(j&1),((j>>1)-1)&1); TICK(1) const U4 here=to+(j&1)*NA*16;
      UNROLL
      for(int n=0;n<ST;++n){ const U4 z4[4]={z[n].x,z[n].y,z[n].z,z[n].w}; U4 d[4];
        UNROLL
        for(int q=0;q<4;++q) d[q]=pack<T>(bend<ACT>(__fmaf_rn(a[2*q],lo<T>(z4[q]),e[2*q])),bend<ACT>(__fmaf_rn(a[2*q+1],hi<T>(z4[q]),e[2*q+1])));
        if(some) sh_put(here,n*2*LX*16,make_uint4(d[0],d[1],d[2],d[3])); }
      to_unit(); warp_meet(); if(lane==0) bar_arrive(afull+(j&1)); TICK(2) } TELL(1) }
  else if(w<14){ const int row=w%4*32+lane,ly=row/LX,lx=row%LX; const U4 rows=(U4)(w%4*32)<<16; float b32[32]; U4 to[4]; bool ok[4];            // a lane: one place below, the four places above
    UNROLL
    for(int k=0;k<32;++k) b32[k]=sh[k];
    UNROLL
    for(int n=0;n<4;++n){ const int by=2*ly+n/2-1,bx=2*lx+n%2-1; to[n]=fixed_at(box)+((bx&1)*GR+by*HX+(bx>>1))*16; ok[n]=row<LP&&by>=0&&bx>=0&&by<BX&&bx<BX; }
    for(int j=0;j<J;++j,next(at)){ if(j>=BOX) bar_wait(empty+(j&1),((j>>1)-1)&1); TICK(0) bar_wait(up+(j&1),(j>>1)&1); unit_seen(); TICK(1) const int y0=at.y*16+2*ly-2,x0=at.x*16+2*lx-2,more=(j&1)*NB*16;
      UNROLL
      for(int n=0;n<4;++n){ const int y=y0+n/2,x=x0+n%2; const bool in=y>=0&&x>=0&&y<l.H&&x<l.W;
        UNROLL
        for(int h=0;h<2;++h){ float f[16]; tm_read<16>(f,(col+(j&1)*C4+n*C+h*16)|rows); tm_ready(); U4 d[8];
          UNROLL
          for(int k=0;k<8;++k) d[k]=pack<T>(f[2*k]+b32[h*16+2*k],f[2*k+1]+b32[h*16+2*k+1]);
          if(!in)
            UNROLL
            for(int k=0;k<8;++k) d[k]=0;
          if(ok[n]){ sh_put(to[n]+more,h*2*NP*16,make_uint4(d[0],d[1],d[2],d[3])); sh_put(to[n]+more,(h*2+1)*NP*16,make_uint4(d[4],d[5],d[6],d[7])); } } }
      unit_free(); to_unit(); warp_meet(); if(lane==0){ bar_arrive(upfree+(j&1)); bar_arrive(ufull+(j&1)); } TICK(2) } TELL(2) }
  else if(w<22){ const int team=(w-14)/4,u=(t-448)%128,row=w%4*32+lane,m0=row&4,me=row&3; const U4 rows=(U4)(w%4*32)<<16; One tot[C/16];   // two teams take turns. (Warp w sees the 32 rows from 32 (w % 4) only.) A lane: two places side by side, all channels
    UNROLL
    for(int k=0;k<C/16;++k) clear(tot[k]);
    if(team) next(at);
    for(int j=team;j<J;j+=2){ bar_wait(done+team,(j>>1)&1); unit_seen(); TICK(0) uint4*const to=S+((size_t)((U4)at.s*l.H+at.y*16+row/8)*l.W+at.x*16+m0*2)*KC+me*2; U4 p[4][8];
      UNROLL
      for(int h=0;h<2;++h){ float v[32];
        UNROLL
        for(int q=0;q<2;++q){ float f[16]; tm_read<16>(f,(col+2*C4+team*CP+q*C+h*16)|rows); tm_ready(); if(h+q==2){ unit_free(); warp_meet(); if(lane==0) bar_arrive(freed+team); }
          UNROLL
          for(int k=0;k<8;++k){ const U4 d=pack<T>(f[2*k],f[2*k+1]); p[q*2+h][k]=d; const float g=lo<T>(d),z=hi<T>(d); if(q==0){ v[2*k]=g; v[2*k+1]=z; v[16+2*k]=g*g; v[17+2*k]=z*z; } else{ v[2*k]+=g; v[2*k+1]+=z; v[16+2*k]=__fmaf_rn(g,g,v[16+2*k]); v[17+2*k]=__fmaf_rn(z,z,v[17+2*k]); } } }
        fold(v); if(lane<16) add_sum(tot[h],v[0]); else add_squares(tot[h],v[0]); }
      turn4(p);
      UNROLL
      for(int n=0;n<4;++n) put32(to+n*2*KC,p[n]);
      TICK(1) const int s=at.s; next(at); next(at); if(j+2>=J||at.s!=s) hand_in4<C/16>(tot,sc+team*256,u,2+team,P+(size_t)s*C*3,over+s); TICK(2) } TELL(3) }
  else{ for(int j=0;j<=J;++j){                                                  // the 1x1 convolution of a region, then the 3x3 convolution of the one before
      if(j<J){ bar_wait(afull+(j&1),(j>>1)&1); TICK(0) if(j>=2) bar_wait(upfree+(j&1),((j>>1)-1)&1); unit_seen(); TICK(1)
        if(elect()){ const U8 A0=matrix(A+(j&1)*NA,LR*16,128),B0=matrix(W1,C4*16,128);
          UNROLL
          for(int p=0;p<P1;++p) unit(col+(j&1)*C4,A0+(U8)(p*2*LR),B0+(U8)(p*2*C4),order<T>(C4),p>0);
          bar_after(up+(j&1)); bar_after(aempty+(j&1)); } }
      if(j>0){ const int g=j-1; TICK(2) bar_wait(kfull+(g&1),(g>>1)&1); TICK(3) bar_wait(ufull+(g&1),(g>>1)&1); TICK(4) if(g>=2) bar_wait(freed+(g&1),((g>>1)-1)&1); unit_seen(); TICK(5)
        if(elect()){ const U8 A0=matrix(box+(g&1)*NB,NP*16,HX*16),B0=matrix(W3,CP*16,128);
          for(int p=0;p<P3;++p)
            UNROLL
            for(int q=0;q<12;++q) unit(col+2*C4+(g&1)*CP,A0+(U8)(p*2*NP+q/4*HX+(q&1)*GR+(q>>1&1)),B0+(U8)((p*12+q)*2*CP),order<T>(CP),p+q>0);
          bar_after(done+(g&1)); bar_after(empty+(g&1)); } TICK(6) } }
    for(int j=max(J-2,0);j<J;++j){ bar_wait(upfree+(j&1),(j>>1)&1); bar_wait(freed+(j&1),(j>>1)&1); } tm_give(col,512); TELL(4) } }
// ---- the last step: average, bend, one weighted sum a place, in 32 bits throughout
template<class T,int ACT> __global__ void last(int HW,int C,Norm o,int nb,const uint4*__restrict__ X,const I8*__restrict__ Px,const float*__restrict__ v,float shift,float*__restrict__ Y){
  __shared__ float2 nm[64]; __shared__ float ab[64]; const int t=threadIdx.x,s=blockIdx.x/nb,b=blockIdx.x%nb; all_groups(nm,Px,o,s); __syncthreads(); if(t<C) line(nm,o,C/o.G,t,ab[2*t],ab[2*t+1]); __syncthreads(); float a[32],e[32];
  UNROLL
  for(int k=0;k<32;++k) a[k]=ab[2*k],e[k]=ab[2*k+1];
  for(int p=(int)((I8)b*HW/nb)+t;p<(int)((I8)(b+1)*HW/nb);p+=blockDim.x){ const size_t at=(size_t)s*HW+p; float y=shift; uint4 u[4];
    UNROLL
    for(int k=0;k<4;++k) u[k]=X[at*4+k];
    UNROLL
    for(int k=0;k<4;++k){ const U4 v4[4]={u[k].x,u[k].y,u[k].z,u[k].w};
      UNROLL
      for(int j=0;j<4;++j){ const int c=k*8+2*j; y=__fmaf_rn(v[c],bend<ACT>(__fmaf_rn(a[c],lo<T>(v4[j]),e[c])),y); y=__fmaf_rn(v[c+1],bend<ACT>(__fmaf_rn(a[c+1],hi<T>(v4[j]),e[c+1])),y); } }
    Y[at]=y; } }
// ---- handles. All arrays channels last, one group a channel in all averages. act: 2 LeakyReLU. V1, V3: weights as sizes.py lays them. -1: not a shape these steps can do
static Norm norm_(I8 N,int G,float eps,const float*g,const float*b){ Norm o; o.G=G; o.N=N; const double n=(double)N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0; return o; }
template<class T> static int rise_(ST q,Rise l,int CI,int C,int CK,const Norm&o,const void*X,const I8*Px,const void*V1,const float*sh,const void*K,const void*V3,void*S,I8*P,int*over){
#define UPTO(I,O,A) if(CI==I&&C==O&&CK==A){ const size_t n=((size_t)(O+A)/16*48*O+(size_t)I/16*8*O+(size_t)2*((O+A)/8*324)+2*(I/8*104)+32)*16+4096+20*8; if(n>232448) return -1; return launch(rise<T,2,I,O,A>,min(units(),l.items),736,n,q,l,o,(const uint4*)X,Px,(const uint4*)V1,sh,(const uint4*)K,(const uint4*)V3,(uint4*)S,P,over); }
  UPTO(64,32,32) return -1; }
extern "C" int risex(ST q,int half,int B,int H,int W,int CI,int C,int CK,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V1,const float*sh,const void*K,const void*V3,void*S,I8*P,int*over){ if(H%16||W%16) return -1; const Rise l={H,W,B,B*(H/16)*(W/16)}; const Norm o=norm_((I8)(H/2)*(W/2),CI,eps,g,b); return half?rise_<HF>(q,l,CI,C,CK,o,X,Px,V1,sh,K,V3,S,P,over):rise_<BF>(q,l,CI,C,CK,o,X,Px,V1,sh,K,V3,S,P,over); }
extern "C" int lastx(ST q,int half,int B,int H,int W,int C,float eps,const float*g,const float*b,const void*X,const I8*Px,const float*v,float shift,float*Y){ if(C!=32) return -1; const int HW=H*W,nb=max(1,HW/2048); const Norm o=norm_(HW,C,eps,g,b); if(half) GO(B*nb,256,q,last<HF,2>)(HW,C,o,nb,(const uint4*)X,Px,v,shift,Y); else GO(B*nb,256,q,last<BF,2>)(HW,C,o,nb,(const uint4*)X,Px,v,shift,Y); return (int)cudaGetLastError(); }
