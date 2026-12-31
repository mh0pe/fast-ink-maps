// A wide 3x3 or 3x3x3 layer as one flow, for Ampere cards (A100: sm_80, A10: sm_86): average and bend the numbers on the way in, multiply on the matrix units, add what is still to be added, round once, write, take the averages of the answer.
// Every compute unit gets one block of eight warps that stays and works through its share of the pictures, region after region, inputs in runs of 16 channels. A matrix instruction (16 places x 8 outputs x 16 inputs) keeps a quarter unit busy for 8 clocks and takes one clock to start,
// so a warp has seven clocks left for each. Everything else a run needs is therefore cut into small slices that lie between the matrix instructions: the numbers of the next run are bent while the present one is multiplied, the raw numbers of the run after that arrive in the background.
// Two kernels: `flow` for any size (this file compiled alone), `flown` for the sizes the two readers have (known80.cu; written later, the same numbers up to the order in which 32-bit products are added; 15 to 25% faster).
#include "base.h"
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
// how an array lies, as in flow.cu: `last`: a place's channels side by side (m layers a picture, `side` pieces a layer); otherwise blocks of 16 channels, each a whole picture. In pieces of 16 bytes
struct Lay{ U4 layer,place,block; bool last; int m; U4 side; };
DEV U4 layers(const Lay&a,int z){ return (U4)(z>>(a.m-1))*a.layer+(U4)(z&(a.m-1))*a.side; }
struct Wide{ int H,W,D,B,C,CI,parts,Ga,Gb,rx,ry,items,tab; Lay x,r,u,s,y; };
DEV U4 where(const void*p){ return (U4)__cvta_generic_to_shared(p); }
// one matrix instruction: d (16 places x 8 outputs) += a (16 places x 16 inputs) * b (16 inputs x 8 outputs). Lane l holds of d: places l/4 and l/4+8, outputs 2(l%4) and the next
template<class T> DEV void mma(float*d,const U4*a,const U4*b);
#define MMA(K) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." K "." K ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]))
template<> DEVX void mma<HF>(float*d,const U4*a,const U4*b){ MMA("f16"); }
template<> DEVX void mma<BF>(float*d,const U4*a,const U4*b){ MMA("bf16"); }
// four (two) grids of 8x8 numbers from shared memory: lane 8j+r names row r of grid j, any place that is a multiple of 16 bytes
DEV void grid4(U4*r,U4 at){ asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(at)); }
DEV void grid2(U4*r,U4 at){ asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(r[0]),"=r"(r[1]):"r"(at)); }
DEV void ask16(U4 to,const uint4*from){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(to),"l"(from):"memory"); }
DEV void asked(){ asm volatile("cp.async.commit_group;":::"memory"); }
DEV void arrived(){ asm volatile("cp.async.wait_group 0;":::"memory"); }
DEV void arrived1(){ asm volatile("cp.async.wait_group 1;":::"memory"); }        // all but the last group asked for
template<int K> struct Int{ static const int v=K; };
DEV void sh_put(U4 at,uint4 v){ asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"::"r"(at),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory"); }
DEV uint4 sh_get(U4 at){ uint4 v; asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(at)); return v; }
// a number the compiler must not know anything about: otherwise it works out every address that depends on it once, before the loop, runs out of registers and keeps them in the card's slow memory (measured: twice the time)
DEV U4 fresh(U4 x){ asm volatile("":"+r"(x)); return x; }
DEV I8 whole64(float x){ return __float2ll_rn(x); }
#ifndef SKIP
#define SKIP 0                                                              // only for measuring: 1 no bends, 2 no raw numbers, 4 no matrix instructions, 8 answers not written
#endif
#ifdef STAMPS
__device__ U4 stamps[8][512]; extern "C" void stampsx(U4*o){ cudaMemcpyFromSymbol(o,stamps,sizeof stamps); }
#define T_(k) if(blockIdx.x==5&&i==0&&ns<510){ stamps[threadIdx.x/32][ns++]=(U4)clock()<<4|(k); }
#else
#define T_(k)
#endif
// N: outputs of a part. KD: layers a weight reaches over. TWO: two layers only, both kept from the start (otherwise the three layers a layer of inputs goes to). TY x TX places a region (the picture is a whole number of regions); a warp holds MB x 16 of them and NB x 8 outputs.
// STAY: all weights lie in shared memory; otherwise those of a run and of the next one
template<int N,int KD,bool TWO,int TY,int TX,int MB,int NB,bool STAY> struct Plan{
  static const int MW=8,TH=256,LAY=KD==1?1:TWO?2:3,KV=STAY?KD:LAY,WM=TY*TX/(16*MB),WN=N/(8*NB),BW=TX+2,NP=(TY+2)*BW,NA=NP*32,NW=KV*N*32,LX=TX/16,BP=(2*NP+TH-1)/TH;
  static_assert(WM*WN==MW&&WM*MB*16==TY*TX&&WN*NB*8==N&&TX%16==0,"plan"); };
// sizes known when the step is compiled: fewer registers for addresses, fewer whole-number operations. Any: from the launch
struct Any{ static __host__ __device__ __forceinline__ void set(Wide&){} static bool fits(const Wide&,int){ return true; } };
template<int H_,int W_,int D_,int C_,int CO_,int TY,int TX,int N> struct Known{ static __host__ __device__ __forceinline__ Lay lay(int c){ Lay l; const U4 hw=(U4)H_*W_,blocks=(c+15)/16; l.last=false; l.m=1; l.side=c/8; l.place=2; l.block=2*hw; l.layer=hw*blocks*2; return l; }
  static __host__ __device__ __forceinline__ void set(Wide&l){ l.H=H_; l.W=W_; l.D=D_; l.C=C_; l.CI=C_/16; l.parts=CO_/N; l.rx=W_/TX; l.ry=H_/TY; l.x=lay(C_); l.s=lay(CO_); l.y=lay(CO_); }
  static bool fits(const Wide&l,int CO){ const Lay a=lay(C_),b=lay(CO_); auto same=[](const Lay&p,const Lay&q){ return p.last==q.last&&p.m==q.m&&p.place==q.place&&p.block==q.block&&p.layer==q.layer; }; return l.H==H_&&l.W==W_&&l.D==D_&&l.C==C_&&CO==CO_&&same(l.x,a)&&same(l.y,b); } };
// a place in a block's work: region, layer and run of 16 inputs, counted on without dividing
struct Way{ int st,z,g,x0,y0,s,part,turn; };
template<int TY,int TX> DEV Way on(Way p,const Wide&l){ ++p.st; if(++p.g==l.CI){ p.g=0; if(++p.z==l.D){ p.z=0; if((p.x0+=TX)>=l.W){ p.x0=0; if((p.y0+=TY)>=l.H){ p.y0=0; p.turn^=1; if(++p.s==l.B){ p.s=0; if(l.parts>1) ++p.part; } } } } } return p; }
DEV void sh_put2(U4 at,U4 a,U4 b){ asm volatile("st.shared.v2.b32 [%0], {%1,%2};"::"r"(at),"r"(a),"r"(b):"memory"); }
DEV void sh_get2(U4 at,U4&a,U4&b){ asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];":"=r"(a),"=r"(b):"r"(at)); }
// e^x and 1/x that stay where they are written
DEV float two_(float x){ float y; asm volatile("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x)); return y; }
DEV float over_(float x){ float y; asm volatile("rcp.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x)); return y; }
template<class T,int ACT,bool ADD,class Z,int N,int KD,bool TWO,int TY,int TX,int MB,int NB,bool STAY>
__global__ void __launch_bounds__(256,1) flow(Wide l_,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  typedef Plan<N,KD,TWO,TY,TX,MB,NB,STAY> G; static const int TH=G::TH,LAY=G::LAY,BW=G::BW,NP=G::NP,NA=G::NA,NW=G::NW,WM=G::WM,LX=G::LX,BP=G::BP,BU=2*BP;
  Wide l=l_; Z::set(l); extern __shared__ __align__(128) char shm[]; const int t=threadIdx.x,w=t/32,i=t%32,D=l.D,CI=l.CI,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),total=(i1-i0)*D*CI; if(!total) return;
  const U4 A0=where(shm),W0=A0+3*NA; float2*const ab=(float2*)(shm+l.tab);
  Way now; { int k=i0; now.st=now.z=now.g=0; now.x0=k%l.rx*TX; k/=l.rx; now.y0=k%l.ry*TY; k/=l.ry; now.s=k%l.B; now.part=k/l.B; now.turn=0; }
  auto at=[&](const Lay&a,int z,int c8){ return layers(a,z)+(U4)(c8>>1)*a.block+(U4)(c8&1); };
  // ---- a run of 16 inputs: the raw numbers of a layer of the region and its neighbours, in two planes of 8 inputs, 16 bytes a place. A thread asks for its BP pieces (places t/2, t/2+128, ..), and bends the same ones when they are there. in: one bit a piece, whether its place lies in the picture; it changes only from region to region
  U4 in_n=0,in_f=0;
  auto inside=[&](const Way&p){ U4 b=0;
    UNROLL
    for(int j=0;j<BP;++j){ const int c=t/2+j*(TH/2),y=p.y0-1+c/BW,x=p.x0-1+c%BW; b|=(U4)(c<NP&&(unsigned)y<(unsigned)l.H&&(unsigned)x<(unsigned)l.W)<<j; } return b; };
  auto fetch=[&](const Way&p){ in_n=in_f; if(p.st>=total) return; if(p.z==0&&p.g==0||p.st==0) in_f=inside(p); if(SKIP&2) return; const U4 to=A0+(U4)(p.st%3)*NA+(U4)((t&1)*NP+t/2)*16,pl=l.x.place,row=(U4)l.W*pl; const uint4*const x0=X+at(l.x,p.s*D+p.z,2*p.g+(t&1));
    UNROLL
    for(int j=0;j<BP;++j) if(in_f>>j&1){ const int c=t/2+j*(TH/2); ask16(to+(U4)(j*(TH/2)*16),x0+((U4)(p.y0-1+c/BW)*row+(U4)(p.x0-1+c%BW)*pl)); }
    if(p.z==0&&p.g==0&&(p.st==0||(p.x0==0&&p.y0==0))) for(int c=t;c<l.C;c+=TH){ const int gr=c/(l.C/o.G); float r,m; finish(Px+((size_t)p.s*o.G+gr)*3,o.N,o.cv,o.cm,o.eps,r,m); const float a=r*o.g[c]; ab[p.turn*l.C+c]=make_float2(a,__fmaf_rn(a,-m,o.b[c])); } };
  // ---- the bends of the run after this one, in slices: unit v is four channels of a piece (first four channels of all pieces, then the other four) and passes four stations: fetch from shared memory; scale and e^x; 1/(1+e^x); multiply, round, put back. q: which slice of Q
  float co[4][2],f_[BU][4],h_[BU][4]; U4 raw[BU][2]; U4 to_=0,q_=0;
  auto slice=[&](auto Q_,int q){ static const int Q=decltype(Q_)::v,SP=(Q-3)/BU>0?(Q-3)/BU:1; if(SKIP&1) return;
    UNROLL
    for(int v=0;v<BU;++v){ const int s=q-v*SP,j=v%BP,u=v/BP; const U4 pc=to_+(U4)(j*(TH/2)*16+u*8);
      if(s==0){ if(j==0){ const uint4 a=sh_get(q_+u*32),b=sh_get(q_+u*32+16); co[0][0]=__uint_as_float(a.x); co[0][1]=__uint_as_float(a.y); co[1][0]=__uint_as_float(a.z); co[1][1]=__uint_as_float(a.w); co[2][0]=__uint_as_float(b.x); co[2][1]=__uint_as_float(b.y); co[3][0]=__uint_as_float(b.z); co[3][1]=__uint_as_float(b.w); } sh_get2(pc,raw[v][0],raw[v][1]); }
      if(s==1){ UNROLL
        for(int k=0;k<4;++k){ const U4 r=raw[v][k/2]; f_[v][k]=__fmaf_rn(co[k][0],k&1?hi<T>(r):lo<T>(r),co[k][1]); if(ACT==1) h_[v][k]=two_(f_[v][k]*-1.44269504f); } }
      if(s==2&&ACT==1){ UNROLL
        for(int k=0;k<4;++k) h_[v][k]=over_(1.f+h_[v][k]); }
      if(s==3){ U4 d[2]; UNROLL
        for(int k=0;k<4;++k) f_[v][k]=ACT==1?f_[v][k]*h_[v][k]:bend<ACT>(f_[v][k]);
        const bool in=in_n>>j&1; d[0]=in?pack<T>(f_[v][0],f_[v][1]):0; d[1]=in?pack<T>(f_[v][2],f_[v][3]):0; if((j+1)*TH<=2*NP||t/2+j*(TH/2)<NP) sh_put2(pc,d[0],d[1]); } } };
  auto aim=[&](const Way&p){ to_=A0+(U4)(p.st%3)*NA+(U4)((t&1)*NP+t/2)*16; q_=where(ab+p.turn*l.C)+(U4)(2*p.g+(t&1))*64; };
  // ---- weights: [part][16 inputs][neighbour][layer][8 outputs][half][output][8 inputs]
  auto weigh=[&](const Way&p){ if(STAY||p.st>=total) return; const uint4*const f=V+(size_t)((p.part*CI+p.g)*9)*(KD*N*2)+(TWO?p.z*N*2:0); const U4 to=W0+(U4)(p.st&1)*(9*NW);
    UNROLL
    for(int j=0;j<(9*NW/16+TH-1)/TH;++j){ const int c=t+j*TH; if(c<9*NW/16) ask16(to+(U4)c*16,f+c/(NW/16)*(KD*N*2)+c%(NW/16)); } };
  auto all=[&](int part){ for(int c=t;c<CI*9*NW/16;c+=TH) ask16(W0+c*16,V+(size_t)part*(CI*9*NW/16)+c); asked(); arrived(); __syncthreads(); };
  int ns=0; (void)ns; int pw=now.part; if(STAY) all(pw);
  fetch(now); in_n=in_f; { const Way nx=on<TY,TX>(now,l); weigh(now); fetch(nx); } asked(); arrived(); __syncthreads();
  { const U4 keep=in_n; const Way nx=on<TY,TX>(now,l); in_n=inside(now); aim(now); UNROLL
    for(int q=0;q<BU+3;++q) slice(Int<BU+3>(),q); in_n=in_f; (void)keep; (void)nx; }
  // ---- the running answers: layer slot, 16 places, 8 outputs, a lane's four
  const int wm=w%WM,wn=w/WM; float C[LAY][MB][NB][4],m[NB][4]; const U4 row=(U4)((i>>4)*NP+(i>>3&1)*8+i%8)*16; const int k0=wm*MB;
  UNROLL
  for(int n=0;n<NB;++n)
    UNROLL
    for(int v=0;v<4;++v) m[n][v]=0;
#define SLOT(k,E) UNROLL \
    for(int b=0;b<MB;++b) \
      UNROLL \
      for(int n=0;n<NB;++n) \
        UNROLL \
        for(int h=0;h<2;++h){ E; }
  // ---- what is added to layer zo of the answers is where slot k starts from. seed(): asked for, two numbers in one register; open(): taken apart, just before the first product
  auto seed=[&](const Way&p,int zo,auto k_){ static const int k=decltype(k_)::v; if(!ADD||p.st>=total){ SLOT(k,(C[k][b][n][2*h]=0,C[k][b][n][2*h+1]=0)) return; }
    const U4 sp=l.s.place,sr=(U4)l.W*sp,bk=l.s.block; const int c8=(p.part*N+wn*NB*8)/8,odd=c8&1; const U4*const s0=(const U4*)(S+at(l.s,p.s*D+zo,c8)+((U4)(p.y0+k0/LX)*sr+(U4)(p.x0+i/4)*sp))+i%4;
    SLOT(k,(C[k][b][n][2*h]=__uint_as_float(s0[(size_t)((U4)((odd+n)>>1)*bk+(U4)((odd+n)&1)-(U4)odd)*4+(size_t)((U4)(b/LX)*sr+(U4)(b%LX*16+h*8)*sp)*4]))) };
  auto open=[&](auto k_){ static const int k=decltype(k_)::v; if(ADD){ SLOT(k,(C[k][b][n][2*h+1]=hi<T>(__float_as_uint(C[k][b][n][2*h])),C[k][b][n][2*h]=lo<T>(__float_as_uint(C[k][b][n][2*h])))) } };
  // ---- a finished layer of answers, in slot K: round once, average, hand each lane whole pieces of 16 bytes, write. Four pieces of 16 bytes make a group: both halves of 16 outputs for two places, so that whole lines are written (with an odd NB: one half for four places)
  static const bool EV=NB%2==0; static const int GB=EV?1:2,GN=EV?2:1;
  auto leave=[&](const Way&p,int zo,auto k_){ static const int K=decltype(k_)::v; if(SKIP&8) return; const bool u1=i&1,u2=i&2; const U4 yp=l.y.place,yr=(U4)l.W*yp,bk=l.y.block; const int c8=(p.part*N+wn*NB*8)/8,odd=c8&1; const int h_=EV?(i%4)>>1:i&1,b_=EV?0:(i%4)>>1,n_=EV?i&1:0;
    uint4*const y0=Y+at(l.y,p.s*D+zo,c8)+((U4)(p.y0+(k0+b_)/LX)*yr+(U4)(p.x0+i/4+(k0+b_)%LX*16+h_*8)*yp);
    UNROLL
    for(int n=0;n<NB;n+=GN)
      UNROLL
      for(int b=0;b<MB;b+=GB){ U4 d[4];
        UNROLL
        for(int j=0;j<4;++j){ const int bb=b+(EV?0:j>>1),h=EV?j>>1:j&1,nn=n+(EV?j&1:0); const float f0=C[K][bb][nn][h*2],f1=C[K][bb][nn][h*2+1];
          d[j]=pack<T>(f0,f1); const float g0=lo<T>(d[j]),g1=hi<T>(d[j]); m[nn][0]+=g0; m[nn][1]+=g1; m[nn][2]=__fmaf_rn(g0,g0,m[nn][2]); m[nn][3]=__fmaf_rn(g1,g1,m[nn][3]); }
        UNROLL
        for(int j=0;j<4;j+=2){ const U4 got=__shfl_xor_sync(0xffffffffu,u1?d[j]:d[j+1],1); if(u1) d[j]=got; else d[j+1]=got; }
        UNROLL
        for(int j=0;j<2;++j){ const U4 got=__shfl_xor_sync(0xffffffffu,u2?d[j]:d[j+2],2); if(u2) d[j]=got; else d[j+2]=got; }
        const int e8=odd+n+n_; y0[(size_t)((U4)(e8>>1)*bk+(U4)(e8&1)-(U4)odd)+(LX==1?(U4)b*yr:(U4)(b/LX)*yr+(U4)(b%LX*16)*yp)]=make_uint4(d[0],d[1],d[2],d[3]); } };
  // ---- the products of a run with the layers K0..K1-1 of answers, slices Q0.. of its Q. Weights are asked for half a turn before they are needed, places as soon as the last instruction with the ones before them has started
  auto mult=[&](auto k0_,auto k1_,auto q0_,auto Q_,int z,U4 A,U4 wb){ static const int K0=decltype(k0_)::v,K1=decltype(k1_)::v,Q0=decltype(q0_)::v; if(SKIP&4) return; U4 a[MB][4],r[2][(NB+1)/2][4];
      auto places=[&](int d,int b){ grid4(a[b],A+(U4)((d/3+b/LX)*BW+d%3+b%LX*16)*16); };
      auto weights=[&](int e,int d,int k){ const U4 wk=wb+(U4)d*NW+(U4)(KD==1?0:TWO?(STAY?z-k+1:1-k):2-k)*(N*32);
        UNROLL
        for(int n=0;n<NB;n+=2) if(n+1<NB) grid4(r[e][n/2],wk+n*256); else grid2(r[e][n/2],wk+n*256); };
      UNROLL
      for(int b=0;b<MB;++b) places(0,b); weights(0,0,K0);
      UNROLL
      for(int d=0;d<9;++d)
        UNROLL
        for(int k=K0;k<K1;++k){ const int s=d*(K1-K0)+k-K0,e=s&1; slice(Q_,Q0+s);
          UNROLL
          for(int b=0;b<MB;++b){
            UNROLL
            for(int n=0;n<NB;++n) mma<T>(C[k][b][n],a[b],r[e][n/2]+(n&1)*2);
            if(k==K1-1&&d<8) places(d+1,b); if(b==(MB-1)/2){ if(k+1<K1) weights(e^1,d,k+1); else if(d<8) weights(e^1,d+1,K0); } } } };
  if(KD==1) seed(now,0,Int<0>()); else if(TWO){ seed(now,0,Int<0>()); seed(now,1,Int<LAY-1>()); } else{ seed(now,0,Int<1%LAY>()); seed(now,1,Int<LAY-1>()); }
  while(now.st<total){ const int z=now.z,g=now.g; const bool full=g==CI-1,end=full&&z==D-1; T_(0) arrived(); T_(1) __syncthreads();               // every thread's copies are there before any warp reads them: the wait has to come before the barrier
    { const Way nx=on<TY,TX>(now,l); T_(2) weigh(nx); fetch(on<TY,TX>(nx,l)); asked(); aim(nx); if(STAY&&now.part!=pw){ pw=now.part; __syncthreads(); all(pw); } } T_(3)
    const U4 A=A0+(U4)(now.st%3)*NA+(U4)(k0/LX*BW)*16+row,wb=(STAY?W0+(U4)(g*9)*NW:W0+(U4)(now.st&1)*(9*NW))+(U4)(wn*NB*256+i*16);
    if(LAY==1){ if(g==0) open(Int<0>()); mult(Int<0>(),Int<1>(),Int<0>(),Int<9>(),z,A,wb); }
    else if(TWO){ if(z==0&&g==0){ open(Int<0>()); open(Int<LAY-1>()); } mult(Int<0>(),Int<LAY>(),Int<0>(),Int<18>(),z,A,wb); }
    else if(g==0){                                                              // the slot that was filled anew comes last, when what is added has long arrived
      if(z==0){ open(Int<1%LAY>()); mult(Int<1%LAY>(),Int<LAY-1>(),Int<0>(),Int<18>(),z,A,wb); open(Int<LAY-1>()); mult(Int<LAY-1>(),Int<LAY>(),Int<9>(),Int<18>(),z,A,wb); }
      else if(z==D-1) mult(Int<0>(),Int<LAY-1>(),Int<0>(),Int<18>(),z,A,wb);
      else{ mult(Int<0>(),Int<LAY-1>(),Int<0>(),Int<27>(),z,A,wb); open(Int<LAY-1>()); mult(Int<LAY-1>(),Int<LAY>(),Int<18>(),Int<27>(),z,A,wb); } }
    else if(z==0) mult(Int<1%LAY>(),Int<LAY>(),Int<0>(),Int<18>(),z,A,wb); else if(z==D-1) mult(Int<0>(),Int<LAY-1>(),Int<0>(),Int<18>(),z,A,wb); else mult(Int<0>(),Int<LAY>(),Int<0>(),Int<27>(),z,A,wb);
    T_(6) if(full){ const Way nx=on<TY,TX>(now,l);
      if(TWO){ if(end){ leave(now,0,Int<0>()); leave(now,1,Int<LAY-1>()); seed(nx,0,Int<0>()); seed(nx,1,Int<LAY-1>()); } }
      else if(KD==1){ leave(now,z,Int<0>()); seed(nx,0,Int<0>()); }
      else{ if(z>0) leave(now,z-1,Int<0>()); if(end) leave(now,z,Int<1%LAY>());
        if(!end){ SLOT(0,(C[0][b][n][2*h]=C[1%LAY][b][n][2*h],C[0][b][n][2*h+1]=C[1%LAY][b][n][2*h+1])) } SLOT(1%LAY,(C[1%LAY][b][n][2*h]=C[LAY-1][b][n][2*h],C[1%LAY][b][n][2*h+1]=C[LAY-1][b][n][2*h+1]))
        // layer z+2 comes next; behind the last but one it is the first layer of the next region, which then waits in the last slot
        if(end) seed(nx,1,Int<LAY-1>()); else if(z+2<D) seed(now,z+2,Int<LAY-1>()); else{ Way far=nx; far.g=CI-1; seed(on<TY,TX>(far,l),0,Int<LAY-1>()); } } 
      if(end){ const Way p=now;                                                 // the region is through: the sums of its places, first over the lanes that hold the same outputs, then as whole numbers into the square's table
        UNROLL
        for(int n=0;n<NB;++n){
          UNROLL
          for(int v=0;v<4;++v){ float f=m[n][v]; f+=__shfl_xor_sync(0xffffffffu,f,4); f+=__shfl_xor_sync(0xffffffffu,f,8); f+=__shfl_xor_sync(0xffffffffu,f,16); m[n][v]=f; }
          if(i<4){
            UNROLL
            for(int v=0;v<2;++v){ if(!(m[n][2+v]<1073741824.f)) atomicAdd(over+p.s,1); const int c=p.part*N+(wn*NB+n)*8+i*2+v; I8*const d=P+((size_t)p.s*l.Gb+c/(N*l.parts/l.Gb))*3; const U8 q=(U8)whole64(m[n][2+v]*4294967296.f); atomicAdd((U8*)d,(U8)whole64(m[n][v]*UP)); atomicAdd((U8*)d+1,q&0xffffffffull); atomicAdd((U8*)d+2,q>>32); } }
          UNROLL
          for(int v=0;v<4;++v) m[n][v]=0; } } T_(7) }
    now=on<TY,TX>(now,l); } }
// ---- the same step once more for the sizes the readers have, known when it is compiled, everything in blocks of 16 channels: nothing but matrix instructions is left standing by itself. What the step above does between two runs (asking for the raw numbers and weights of the runs to come,
// rounding, averaging and writing a finished layer, asking for what is added to the next) goes in slices between the matrix instructions of the next run. The loops over layers and runs are written out, so that the compiler sees which registers are free when
#define UN1 _Pragma("unroll 1")
#ifndef WE
#define WE 1                                                                // after which quarter of a slice the weights of the next one are loaded; -1: before the first
#endif
struct Area{ U4 rb,eb; int s,part,turn; };                                       // a region: its first place in pieces of 16 bytes (layer 0, channel 0), the borders it touches (a byte for each piece of a thread), square, part, parity of the square
// LY: the answers lie with a place's channels side by side (the last layer of a level), otherwise in blocks of 16 channels like everything else
template<class T,int ACT,bool ADD,int H,int W,int D,int C,int N,int MB,int NB,bool STAY,bool LY>
__global__ void __launch_bounds__(256,1) flown(int B,int Gb,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  static const bool TWO=D==2; typedef Plan<N,3,TWO,16,16,MB,NB,STAY> G; static const int KD=3,TH=G::TH,LAY=G::LAY,BW=G::BW,NP=G::NP,NA=G::NA,NW=G::NW,WM=G::WM,BP=G::BP,BU=2*BP,CI=C/16,PARTS=C/N,RX=W/16,RY=H/16,WP=STAY?0:(9*NW/16+TH-1)/TH;
  static const U4 PL=2,RW=2*W,BK=2*H*W,LR=BK*CI,PY=LY?C/8:2,WY=W*PY,BY=LY?2:BK,AB=3*NA+(STAY?CI*9:2*9)*NW,TB=AB+2*C*8; static_assert(BP<=3&&CI>=3&&C%16==0,"plan"); static_assert(!STAY||PARTS==1,"weights that stay");
  extern __shared__ __align__(128) char shm[]; const int t=threadIdx.x,w=t/32,i=t%32,items=PARTS*B*RY*RX,i0=(int)((I8)blockIdx.x*items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*items/gridDim.x); if(i0==i1) return;
  const U4 A0=where(shm),W0=A0+3*NA; float2*const ab=(float2*)(shm+AB);
  auto area=[&](int k){ Area a; const int e=k/(RX*RY),r=k-e*(RX*RY),y=r/RX,x=r-y*RX; a.part=PARTS>1?e/B:0; a.s=e-a.part*B; a.turn=e&1; a.rb=(U4)a.s*(D*LR)+(U4)y*(16*RW)+(U4)x*(16*PL); a.eb=(U4)(16|(y==0)|(y==RY-1)<<1|(x==0)<<2|(x==RX-1)<<3)*0x010101u; return a; };
  // ---- where a thread's pieces lie in a region: x, y, z: pieces of 16 bytes from the first; w: a byte for each piece: 1 the row above the region, 2 below, 4 left, 8 right, 16 no such place
  { U4 o_[3]={0,0,0},f_=0; UNROLL
    for(int j=0;j<BP;++j){ const int c=t/2+j*(TH/2),y=c/BW,x=c%BW; o_[j]=(U4)y*RW+(U4)x*PL; f_|=(U4)((y==0)|(y==17)<<1|(x==0)<<2|(x==17)<<3|(c>=NP)<<4)<<(8*j); }
    sh_put(A0+TB+(U4)t*16,make_uint4(o_[0],o_[1],o_[2],f_)); }
  auto scales=[&](const Area&a){ for(int c=t;c<C;c+=TH){ const int gr=c/(C/o.G); float r,m; finish(Px+((size_t)a.s*o.G+gr)*3,o.N,o.cv,o.cm,o.eps,r,m); const float q=r*o.g[c]; ab[a.turn*C+c]=make_float2(q,__fmaf_rn(q,-m,o.b[c])); } };
  // ---- in slices: asking. fb: the first piece of a run; fm: which pieces lie outside; ft, vt: where to
  uint4 tb; U4 fb=0,fm=0,ft=0,vt=0,to_=0,q_=0,out_=0; const uint4*vf=0; float co[4][2],f_[BU][4],h_[BU][4]; U4 raw[BU][2];
  auto ask=[&](int q){ if(SKIP&2) return; if(q==0){ tb=sh_get(A0+TB+(U4)t*16); fm&=tb.w; out_&=tb.w; }
    if(q==1&&!(fm&0xffu)) ask16(ft,X+(size_t)(fb+tb.x)); if(q==2&&!(fm&0xff00u)) ask16(ft+(U4)(TH/2)*16,X+(size_t)(fb+tb.y)); if(q==3&&BP>2&&!(fm&0xff0000u)) ask16(ft+(U4)TH*16,X+(size_t)(fb+tb.z));
    if(!STAY&&q>=3&&q<3+WP){ const int c=t+(q-3)*TH; if((q-3)*TH+TH<=9*NW/16||c<9*NW/16) ask16(vt+(U4)c*16,KD==LAY?vf+c:vf+c/(NW/16)*(KD*N*2)+c%(NW/16)); } if(q==(STAY?3:2+WP)) asked(); };
  // what the coming turn asks for: raw numbers of run (z2, g2) of region a2 into buffer b2; bends run (z1, g1) of region a1 in buffer b1; not STAY: weights of run 1 into place v1
  auto aim=[&](const Area&a1,int z1,int g1,U4 b1,const Area&a2,int z2,int g2,U4 b2,U4 v1){ const U4 mine=(U4)((t&1)*NP+t/2)*16; to_=b1+mine; q_=A0+AB+(U4)(a1.turn*C)*8+(U4)(2*g1+(t&1))*64; out_=a1.eb; ft=b2+mine; fm=a2.eb; fb=a2.rb+(U4)z2*LR+(U4)g2*BK+(U4)(t&1)-RW-PL;
    if(!STAY){ vf=V+(size_t)((U4)((a1.part*CI+g1)*9)*(KD*N*2)+(TWO?(U4)z1*(N*2):0)); vt=v1; } };
  // the bends of the run after this one, as above
  auto slice=[&](auto Q_,int q){ static const int Q=decltype(Q_)::v,SP=(Q-3)/BU>0?(Q-3)/BU:1; if(SKIP&1) return;
    UNROLL
    for(int v=0;v<BU;++v){ const int s=q-v*SP,j=v%BP,u=v/BP; const U4 pc=to_+(U4)(j*(TH/2)*16+u*8);
      if(s==0){ if(j==0){ const uint4 a=sh_get(q_+u*32),b=sh_get(q_+u*32+16); co[0][0]=__uint_as_float(a.x); co[0][1]=__uint_as_float(a.y); co[1][0]=__uint_as_float(a.z); co[1][1]=__uint_as_float(a.w); co[2][0]=__uint_as_float(b.x); co[2][1]=__uint_as_float(b.y); co[3][0]=__uint_as_float(b.z); co[3][1]=__uint_as_float(b.w); } sh_get2(pc,raw[v][0],raw[v][1]); }
      if(s==1){ UNROLL
        for(int k=0;k<4;++k){ const U4 r=raw[v][k/2]; f_[v][k]=__fmaf_rn(co[k][0],k&1?hi<T>(r):lo<T>(r),co[k][1]); if(ACT==1) h_[v][k]=two_(f_[v][k]*-1.44269504f); } }
      if(s==2&&ACT==1){ UNROLL
        for(int k=0;k<4;++k) h_[v][k]=over_(1.f+h_[v][k]); }
      if(s==3){ U4 d[2]; UNROLL
        for(int k=0;k<4;++k) f_[v][k]=ACT==1?f_[v][k]*h_[v][k]:bend<ACT>(f_[v][k]);
        const bool in=!(out_&(0xffu<<(8*j))); d[0]=in?pack<T>(f_[v][0],f_[v][1]):0; d[1]=in?pack<T>(f_[v][2],f_[v][3]):0; if((j+1)*TH<=2*NP||t/2+j*(TH/2)<NP) sh_put2(pc,d[0],d[1]); } } };
  // ---- the running answers: layer slot, 16 places, 8 outputs, a lane's four; averages of what has left
  const int wm=w%WM,wn=w/WM; float C_[LAY][MB][NB][4],m[NB][4]; const U4 row=(U4)((i>>4)*NP+(i>>3&1)*8+i%8)*16+(U4)(wm*MB*BW)*16; const int k0=wm*MB;
  UNROLL
  for(int n=0;n<NB;++n)
    UNROLL
    for(int v=0;v<4;++v) m[n][v]=0;
#undef SLOT
#define SLOT(k,E) UNROLL \
    for(int b=0;b<MB;++b) \
      UNROLL \
      for(int n=0;n<NB;++n) \
        UNROLL \
        for(int h=0;h<2;++h){ E; }
  // what is added: let() asks for layer z of region a into slot k (two numbers a register), step by step: 0 where, then 16 places each; open() takes them apart just before the first product
  const int c8=wn*NB,odd=c8&1; const U4 cb=(U4)(c8>>1)*BK+(U4)odd; auto piece=[&](int n){ return (U4)((odd+n)>>1)*BK+(U4)((odd+n)&1)-(U4)odd; }; auto piecey=[&](int n){ return (U4)((odd+n)>>1)*BY+(U4)((odd+n)&1)-(U4)odd; }; const U4*sq=0; const uint4*yq=0; (void)sq;
  auto let=[&](const Area&a,int z,auto k_,int q){ static const int k=decltype(k_)::v; if(!ADD) return; if(q==0) sq=(const U4*)(S+(size_t)(a.rb+(U4)z*LR+(U4)a.part*(N/16*BK)+cb+(U4)k0*RW+(U4)(i/4)*PL))+i%4;
    if(q>=1&&q<=MB){ const int b=q-1; UNROLL
      for(int n=0;n<NB;++n)
        UNROLL
        for(int h=0;h<2;++h) C_[k][b][n][2*h]=__uint_as_float(sq[((size_t)piece(n)+(size_t)((U4)b*RW+(U4)(h*8)*PL))*4]); } };
  auto lets=[&](const Area&a,int z,auto k_){ UNROLL
    for(int q=0;q<=MB;++q) let(a,z,k_,q); };
  auto open=[&](auto k_){ static const int k=decltype(k_)::v; if(ADD) SLOT(k,(C_[k][b][n][2*h+1]=hi<T>(__float_as_uint(C_[k][b][n][2*h])),C_[k][b][n][2*h]=lo<T>(__float_as_uint(C_[k][b][n][2*h])))) else SLOT(k,(C_[k][b][n][2*h]=0,C_[k][b][n][2*h+1]=0)) };
  // a finished layer: round_() at once, gone() in slices, three for each group of four pieces of 16 bytes: averages and first exchange, second exchange, writing. Groups as above: both halves of 16 outputs for two places, or with an odd NB one half for four places
  static const bool EV=NB%2==0; static const int GB=EV?1:2,GN=EV?2:1,GR=(NB/GN)*(MB/GB); U4 dd[GR][4]; const bool u1=i&1,u2=i&2; const int h_y=EV?(i%4)>>1:i&1,b_y=EV?0:(i%4)>>1,n_y=EV?i&1:0;
  auto round_=[&](auto k_,bool none){ static const int k=decltype(k_)::v; UNROLL
    for(int r=0;r<GR;++r){ const int n=r/(MB/GB)*GN,b=r%(MB/GB)*GB; UNROLL
      for(int j=0;j<4;++j){ const int bb=b+(EV?0:j>>1),h=EV?j>>1:j&1,nn=n+(EV?j&1:0); dd[r][j]=none?0:pack<T>(C_[k][bb][nn][h*2],C_[k][bb][nn][h*2+1]); } } };
  auto gone=[&](const Area&a,int z,bool wr,int q){ if(SKIP&8) return; if(q==0) { const U4 sq_=(U4)a.s*(D*LR); yq=Y+(size_t)((LY?sq_+((a.rb-sq_)>>1)*PY:a.rb)+(U4)z*LR+(U4)a.part*(N/16*BY)+(U4)(c8>>1)*BY+(U4)odd+(U4)(k0+b_y)*WY+(U4)(i/4+h_y*8)*PY); } const int r=q/3,s=q%3; if(r>=GR) return; const int n=r/(MB/GB)*GN,b=r%(MB/GB)*GB; U4*const d=dd[r];
    if(s==0){ UNROLL
      for(int j=0;j<4;++j){ const int nn=n+(EV?j&1:0); const float g0=lo<T>(d[j]),g1=hi<T>(d[j]); m[nn][0]+=g0; m[nn][1]+=g1; m[nn][2]=__fmaf_rn(g0,g0,m[nn][2]); m[nn][3]=__fmaf_rn(g1,g1,m[nn][3]); }
      UNROLL
      for(int j=0;j<4;j+=2){ const U4 got=__shfl_xor_sync(0xffffffffu,u1?d[j]:d[j+1],1); if(u1) d[j]=got; else d[j+1]=got; } }
    if(s==1){ UNROLL
      for(int j=0;j<2;++j){ const U4 got=__shfl_xor_sync(0xffffffffu,u2?d[j]:d[j+2],2); if(u2) d[j]=got; else d[j+2]=got; } }
    if(s==2&&wr) ((uint4*)yq)[(size_t)piecey(n+n_y)+(size_t)((U4)b*WY)]=make_uint4(d[0],d[1],d[2],d[3]); };
  auto leave=[&](const Area&a,int z,auto k_){ round_(k_,false); UNROLL
    for(int q=0;q<3*GR;++q) gone(a,z,true,q); };
  // ---- the products of a run with the layers K0..K1-1 of answers, slices Q0.. of its Q. between(q): what else goes into slice q
  auto mult=[&](auto k0_,auto k1_,auto q0_,auto Q_,U4 A,U4 wb,auto between){ static const int K0=decltype(k0_)::v,K1=decltype(k1_)::v,Q0=decltype(q0_)::v; if(SKIP&4) return; U4 a[MB][4],r[2][(NB+1)/2][4];
      static_assert(MB==4,"rows of a warp");
      // a[] holds four rows of places at one step sideways (dx); one step down needs only one new row, which takes the register of the row that is through: 6 loads for three steps down instead of 12. The rows that were loaded last are used last
      auto places=[&](int y,int dx,int q){ grid4(a[q],A+(U4)(y*BW+dx)*16); };
      auto weights=[&](int e,int s,int k){ const U4 wk=wb+(U4)(s%3*3+s/3)*NW+(U4)(TWO?1-k:2-k)*(N*32);
        UNROLL
        for(int n=0;n<NB;n+=2) if(n+1<NB) grid4(r[e][n/2],wk+n*256); else grid2(r[e][n/2],wk+n*256); };
      auto next=[&](int e,int d,int k){ if(k+1<K1) weights(e^1,d,k+1); else if(d<8) weights(e^1,d+1,K0); };
      UNROLL
      for(int b=0;b<4;++b) places(b,0,b); weights(0,0,K0);
      UNROLL
      for(int d=0;d<9;++d)                                                      // d: neighbour, columns outside, rows inside
        UNROLL
        for(int k=K0;k<K1;++k){ const int s=d*(K1-K0)+k-K0,e=s&1,dx=d/3,dy=d%3; slice(Q_,Q0+s); ask(Q0+s); between(Q0+s);
          if(WE<0) next(e,d,k);
          UNROLL
          for(int p=0;p<4;++p){ const int q=dy==2||(dy==0&&dx>0)?(p+2)&3:dy==0?p:dx==0?(p+1)&3:p==0?2:p==1?3:p==2?1:0,b=(q-dy)&3,y=dy+b;          // q: which register; b: which row of the answers; y: which row of the region
            UNROLL
            for(int n=0;n<NB;++n) mma<T>(C_[k][b][n],a[q],r[e][n/2]+(n&1)*2);
            if(k==K1-1){ if(dy<2){ if(b==0) places(dy+4,dx,q); } else if(dx<2) places(y-(y>3?4:0)+(0),dx+1,q); }
            if(p==WE) next(e,d,k); } } };
  int ns=0; (void)ns; U4 a0=A0,a1=A0+NA,a2=A0+2*NA,v0=W0; Area R=area(i0),R2=R; scales(R);
  if(STAY){ for(int c=t;c<CI*9*NW/16;c+=TH) ask16(W0+c*16,V+c); } 
  { const U4 mine=(U4)((t&1)*NP+t/2)*16; aim(R,0,0,a0,R,0,0,a0,v0); UNROLL
    for(int q=0;q<(STAY?4:3+WP);++q) ask(q);
    fm=R.eb&tb.w; ft=a1+mine; fb+=BK; if(!(fm&0xffu)) ask16(ft,X+(size_t)(fb+tb.x)); if(!(fm&0xff00u)) ask16(ft+(U4)(TH/2)*16,X+(size_t)(fb+tb.y)); if(BP>2&&!(fm&0xff0000u)) ask16(ft+(U4)TH*16,X+(size_t)(fb+tb.z)); asked(); arrived(); __syncthreads(); UNROLL
    for(int q=0;q<BU+3;++q) slice(Int<BU+3>(),q); }
  lets(R,0,Int<TWO?0:1%LAY>()); lets(R,1,Int<LAY-1>());
  auto nothing=[&](int){};
  // a turn: every thread's copies are there before any warp reads them (first the wait, then the barrier); then the runs to come are aimed at, and the products begin
#define TURN(...) TURN_(__VA_ARGS__)
#define TURN_(A1,Z1,G1,A2,Z2,G2,...) { T_(0) arrived(); T_(1) __syncthreads(); T_(2) const U4 v1=2*W0+9*NW-v0; aim(A1,Z1,G1,a1,A2,Z2,G2,a2,v1); T_(3) const U4 A=a0+row,wb=(STAY?W0+(U4)(g*9)*NW:v0)+(U4)(wn*NB*256+i*16); __VA_ARGS__ T_(6) const U4 a_=a0; a0=a1; a1=a2; a2=a_; v0=v1; }
#define M_(K0,K1,Q0,Q,F) mult(Int<K0>(),Int<K1>(),Int<Q0>(),Int<Q>(),A,wb,F);
  // the run after this one and the one after that, in a layer that isn't the last of its region
#define NEXT R,(g+1<CI?z:z+1),(g+1<CI?g+1:0),R,(g+2<CI?z:z+1),(g+2<CI?g+2:g+2-CI)
#define LAST (g+1<CI?R:R2),(g+1<CI?z:0),(g+1<CI?g+1:0),(g+2<CI?R:R2),(g+2<CI?z:0),(g+2<CI?g+2:g+2-CI)
  auto shift=[&](){ SLOT(0,(C_[0][b][n][2*h]=C_[1%LAY][b][n][2*h],C_[0][b][n][2*h+1]=C_[1%LAY][b][n][2*h+1])) SLOT(1%LAY,(C_[1%LAY][b][n][2*h]=C_[LAY-1][b][n][2*h],C_[1%LAY][b][n][2*h+1]=C_[LAY-1][b][n][2*h+1])) };
  for(int k=i0;k<i1;++k){ const bool more=k+1<i1; R2=more?area(k+1):R; if(more&&R2.s!=R.s||more&&PARTS>1&&R2.part!=R.part) scales(R2);
    if(TWO){ open(Int<0>()); open(Int<LAY-1>()); { const int z=0; UN1 for(int g=0;g<CI;++g) TURN(NEXT,M_(0,LAY,0,18,nothing)) } { const int z=1; UN1 for(int g=0;g<CI;++g) TURN(LAST,M_(0,LAY,0,18,nothing)) } leave(R,0,Int<0>()); leave(R,1,Int<LAY-1>()); }
    else{
      { const int z=0; { const int g=0; open(Int<1%LAY>()); TURN(NEXT,M_(1%LAY,LAY-1,0,18,nothing) open(Int<LAY-1>()); M_(LAY-1,LAY,9,18,nothing)) } UN1 for(int g=1;g<CI;++g) TURN(NEXT,M_(1%LAY,LAY,0,18,nothing)) round_(Int<0>(),true); shift(); }
      UN1 for(int z=1;z<D-1;++z){ { const int g=0; TURN(NEXT,M_(0,LAY-1,0,27,[&](int q){ gone(R,z-2,z>1,q); let(R,z+1,Int<LAY-1>(),q); }) open(Int<LAY-1>()); M_(LAY-1,LAY,18,27,nothing)) }          // the slot that is filled anew comes last, when the layer before it has left and what is added has arrived
        UN1 for(int g=1;g<CI;++g) TURN(NEXT,M_(0,LAY,0,27,nothing)) round_(Int<0>(),false); shift(); }
      { const int z=D-1; { const int g=0; TURN(LAST,M_(0,LAY-1,0,18,[&](int q){ gone(R,z-2,true,q); let(R2,0,Int<LAY-1>(),q); })) } UN1 for(int g=1;g<CI;++g) TURN(LAST,M_(0,LAY-1,0,18,nothing))
        leave(R,z-1,Int<0>()); leave(R,z,Int<1%LAY>()); if(ADD) SLOT(1%LAY,C_[1%LAY][b][n][2*h]=C_[LAY-1][b][n][2*h]) } }
    T_(7) UNROLL                                                                // the region is through: the sums of its places, first over the lanes that hold the same outputs, then as whole numbers into the square's table
    for(int n=0;n<NB;++n){ UNROLL
      for(int v=0;v<4;++v){ float f=m[n][v]; f+=__shfl_xor_sync(0xffffffffu,f,4); f+=__shfl_xor_sync(0xffffffffu,f,8); f+=__shfl_xor_sync(0xffffffffu,f,16); m[n][v]=f; }
      if(i<4){ UNROLL
        for(int v=0;v<2;++v){ if(!(m[n][2+v]<1073741824.f)) atomicAdd(over+R.s,1); const int c=R.part*N+(c8+n)*8+i*2+v; I8*const d=P+((size_t)R.s*Gb+c/(C/Gb))*3; const U8 q=(U8)whole64(m[n][2+v]*4294967296.f); atomicAdd((U8*)d,(U8)whole64(m[n][v]*UP)); atomicAdd((U8*)d+1,q&0xffffffffull); atomicAdd((U8*)d+2,q>>32); } }
      UNROLL
      for(int v=0;v<4;++v) m[n][v]=0; }
    lets(R2,TWO?0:1,Int<TWO?0:LAY-1>()); if(TWO) lets(R2,1,Int<LAY-1>()); R=R2; }
  arrived(); }                                                                  // the last turns asked for numbers nobody needs any more; no thread leaves while its copies are on their way into shared memory
// ---- handle, called as flowx in flow.cu. -1: not a layer this step can do. With neither stream nor X: 5, the way the weights have to lie: [part][16 inputs][neighbour][layer][8 outputs][half][output][8 inputs]
static int ce2(size_t a,size_t b){ return (int)((a+b-1)/b); }
struct Args{ ST q; int B; Wide l; Norm o; const void*X,*V,*S; const I8*Px; void*Y; I8*P; int*over; };
template<class T,int ACT,bool ADD,class Z,int N,int KD,bool TWO,int TY,int TX,int MB,int NB,bool STAY> static int flow_(const Args&a,int CO){ typedef Plan<N,KD,TWO,TY,TX,MB,NB,STAY> G; Wide l=a.l; if(CO%N||l.Gb%(CO/N)&&CO/N>1||(TWO&&l.D!=2)||(!TWO&&KD==1&&l.D!=1)||(!TWO&&KD==3&&l.D<3)||l.H%TY||l.W%TX||l.C%16||(a.X&&!a.Px)) return -1;
  l.parts=CO/N; l.CI=l.C/16; l.rx=l.W/TX; l.ry=l.H/TY; l.items=l.parts*l.B*l.ry*l.rx; const size_t n=3*(size_t)G::NA+(STAY?(size_t)l.CI*9:2*(size_t)9)*G::NW; l.tab=(int)n; const size_t all=n+2*(size_t)l.C*8; if(all>163840) return -1; if(!a.q&&!a.X) return 5+256*N;
  return launch(flow<T,ACT,ADD,Z,N,KD,TWO,TY,TX,MB,NB,STAY>,min(units(),l.items),G::TH,all,a.q,l,a.o,(const uint4*)a.X,a.Px,(const uint4*)a.V,(const uint4*)a.S,(uint4*)a.Y,a.P,a.over); }
#define F80(...) (a.S?flow_<T,ACT,true,__VA_ARGS__>(a,CO):flow_<T,ACT,false,__VA_ARGS__>(a,CO))
template<class T,int ACT,int H,int W,int D,int C,int N,int MB,int NB,bool STAY> static int known(const Args&a,int CO,bool&did){ typedef Plan<N,3,D==2,16,16,MB,NB,STAY> G; const Wide&l=a.l; auto lies=[](const Lay&p){ const U4 hw=(U4)H*W; return !p.last&&p.place==2&&p.block==2*hw&&p.layer==hw*(C/16)*2; }; const bool ly=l.y.last&&l.y.m==1;
  did=l.H==H&&l.W==W&&l.D==D&&l.C==C&&CO==C&&lies(l.x)&&(ly?a.S!=0:lies(l.y))&&(!a.S||lies(l.s))&&a.X&&a.Px&&C%l.Gb==0; if(!did) return 0; const size_t all=3*(size_t)G::NA+(STAY?C/16*9:2*9)*(size_t)G::NW+2*C*8+G::TH*16; const int items=C/N*a.B*(H/16)*(W/16),nb=min(units(),items);
#define KN(A,LY) launch(flown<T,ACT,A,H,W,D,C,N,MB,NB,STAY,LY>,nb,G::TH,all,a.q,a.B,l.Gb,a.o,(const uint4*)a.X,a.Px,(const uint4*)a.V,(const uint4*)a.S,(uint4*)a.Y,a.P,a.over)
  if(all>163840) return -1; return ly?KN(true,true):a.S?KN(true,false):KN(false,false); }
#ifndef ONLYNEW                                                                // the two kernels are compiled apart: this file alone gives `flow`, known80.cu `flown`
#define FIXED(...)
#else
#define FIXED(...) if constexpr(ACT==1){ bool did; const int e=known<T,ACT,__VA_ARGS__>(a,CO,did); if(did) return e; }
#endif
#ifndef FORM48
#define FORM48 48,3,false,16,16,4,3,true
#endif
#ifndef FORM96
#define FORM96 48,3,false,16,16,4,3,false
#endif
#ifndef FORM256
#define FORM256 64,3,true,16,16,4,4,false
#endif
#ifndef SHAPES
#define SHAPES 4095
#endif
#ifdef ONLYNEW                                                                 // only the known sizes
#define OTHER(N,...) return !a.q&&!a.X?5+256*N:-1;
#else
#define OTHER(N,...) return F80(Any,__VA_ARGS__);
#endif
template<class T,int ACT> static int pick(const Args&a,int CO,int kd,int way){ const int D=a.l.D;
#if SHAPES&1
  if(kd==3&&CO==48&&D>2){ FIXED(192,192,8,48,48,4,3,true) OTHER(48,FORM48) }
#endif
#if SHAPES&2
  if(kd==3&&CO==96&&D>2){ FIXED(96,96,4,96,48,4,3,false) OTHER(48,FORM96) }
#endif
#if SHAPES&4
  if(kd==3&&CO==256&&D==2){ FIXED(48,48,2,256,64,4,4,false) OTHER(64,FORM256) }
#endif
  return -1; }
extern "C" int flowx(ST q,int half,int act,int way,int B,int H,int W,int D,int C,int CO,int kd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const void*R,const I8*Px,const void*V,const void*S,void*Y,void*U,I8*P,int*over){ if(C%8||CO%8||Gb<1||CO%Gb||(Px&&(Ga<1||C%Ga))||act<0||act>2||R||(X&&!Px&&act)) return -1; Args a={q,B,{H,W,D,B,C,0,0,Px?Ga:0,Gb,0,0,0,0},{0},X,V,S,Px,Y,P,over};
  a.o.G=Ga; a.o.N=(I8)H*W*D*(Ga>0?C/Ga:1); const double n=(double)a.o.N; a.o.cv=(float)(1./4294967296./n/n); a.o.cm=(float)(1./65536./n); a.o.eps=eps; a.o.g=g; a.o.b=b; a.o.cb=0;
  const U4 hw=(U4)H*W; auto lay=[&](int bit,int c){ Lay l; const U4 blocks=(c+15)/16; l.last=!(way>>bit&1); l.m=l.last&&((bit==8&&(way>>13&1))||(bit==11&&(way>>14&1)))?2:1; l.side=c/8; l.place=l.last?l.m*(c/8):2; l.block=l.last?2:2*hw; l.layer=l.last?hw*l.m*(c/8):hw*blocks*2; return l; }; a.l.x=lay(8,C); a.l.r=lay(9,C); a.l.u=lay(10,C); a.l.s=lay(11,CO); a.l.y=lay(12,CO);
  way&=15;
#ifdef QUICK
  if(half&&act==1) return pick<HF,1>(a,CO,kd,way); return -1;                 // for trying things out: one format, one bend
#else
  if(act==1) return half?pick<HF,1>(a,CO,kd,way):pick<BF,1>(a,CO,kd,way); if(act==2) return half?pick<HF,2>(a,CO,kd,way):-1; return half?pick<HF,0>(a,CO,kd,way):-1;
#endif
}
