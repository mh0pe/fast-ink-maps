// Reader V5 and Reader V3, the steps around the card's own convolutions. Shared pieces: base.h
#include "base.h"
// y = bend(a*x + b [+ r]), laid down as the next convolution wants it
template<class T,int ACT,bool RES> __global__ void apply(Lie l,Next w,int nb,int J,const U4*__restrict__ X,const U4*__restrict__ R,const I8*__restrict__ P,Norm o,U4*__restrict__ Y){
  __shared__ float2 sh[512]; const int K=l.C*l.m/8,rows=blockDim.x/K,t=threadIdx.x,k0=t%K,i=blockIdx.x/nb,b=blockIdx.x%nb,s=i/l.imgs,ly=k0*8/l.C,c0=k0*8%l.C,z0=i%l.imgs*l.m+ly,p0=b*rows*J+t/K,n=p0<l.HW&&z0<l.deep?min(J,(l.HW-1-p0)/rows+1):0;
  all_groups(sh,P,o,s); __syncthreads(); float A[8],E[8];
  UNROLL
  for(int k=0;k<8;++k) line(sh,o,l.C/o.G,c0+k,A[k],E[k]);
  uint4*y[3]={0,0,0},*e[2]={0,0}; int ny=0,ne=0; const int Kw=w.width/8;            // where this layer goes, and the zero layers it looks after
  auto to=[&](int v,bool zero){ for(int k=0;k<w.imgs;++k){ const int q=v+w.pad-k*w.step; if(q>=0&&q<w.L){ uint4*d=(uint4*)Y+((size_t)(s*w.imgs+k)*l.HW+p0)*Kw+(w.off+q*l.C+c0)/8; if(zero){ if(ne<2) e[ne++]=d; } else if(ny<3) y[ny++]=d; } } };
  if(n){ to(z0,false); if(z0<w.pad) to(-1-z0,true); const int v=2*l.deep-1-z0; if(v<=(w.imgs-1)*w.step-w.pad+w.L-1) to(v,true); }
  const size_t at=((size_t)i*l.HW+p0)*K+k0,st=(size_t)rows*K,sy=(size_t)rows*Kw; const uint4*__restrict__ x=(const uint4*)X+at,*__restrict__ r=(const uint4*)R+at; int j=0;
  auto one=[&](uint4 v,uint4 z,size_t q){ U4 a4[4]={v.x,v.y,v.z,v.w},z4[4]={z.x,z.y,z.z,z.w};
    UNROLL
    for(int k=0;k<4;++k){ float u=__fmaf_rn(A[2*k],lo<T>(a4[k]),E[2*k]),f=__fmaf_rn(A[2*k+1],hi<T>(a4[k]),E[2*k+1]); if(RES) u+=lo<T>(z4[k]),f+=hi<T>(z4[k]); a4[k]=pack<T>(bend<ACT>(u),bend<ACT>(f)); }
    const uint4 d=make_uint4(a4[0],a4[1],a4[2],a4[3]); if(ny>0) y[0][q]=d; if(ny>1) y[1][q]=d; if(ny>2) y[2][q]=d; const uint4 o0=make_uint4(0,0,0,0); if(ne>0) e[0][q]=o0; if(ne>1) e[1][q]=o0; };
  for(;j+4<=n;j+=4){ uint4 v[4],z[4]; const size_t q=(size_t)j*st;
    UNROLL
    for(int u=0;u<4;++u) v[u]=x[q+u*st]; if(RES){
      UNROLL
      for(int u=0;u<4;++u) z[u]=r[q+u*st]; }
    UNROLL
    for(int u=0;u<4;++u) one(v[u],RES?z[u]:v[u],(size_t)(j+u)*sy); }
  for(;j<n;++j){ const size_t q=(size_t)j*st; one(x[q],RES?r[q]:x[q],(size_t)j*sy); } }
// ---- the 16-bit matrix units: one multiplication of a warp, 16 places x 8 outputs x 16 inputs, answers in 32-bit floats
#ifdef EMU
template<class T> DEV void mma(float*d,const U4*a,const U4*b);
template<> DEVX void mma<HF>(float*d,const U4*a,const U4*b){ emu_mma<true>(d,a,b); }
template<> DEVX void mma<BF>(float*d,const U4*a,const U4*b){ emu_mma<false>(d,a,b); }
#else
template<class T> DEV void mma(float*d,const U4*a,const U4*b);
template<> DEVX void mma<HF>(float*d,const U4*a,const U4*b){ asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); }
template<> DEVX void mma<BF>(float*d,const U4*a,const U4*b){ asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); }
#endif
// who holds what: lane t of a warp looks after places r=t/4 and r+8 of 16, and a quarter j=t%4 of the channels: C/4 inputs in pieces of 4 (one 8-byte read), O/4 outputs, two from each multiplication.
// A table of weights lies ready for the lanes: [layer step][piece of inputs][pair of outputs][lane] -> 4 weights (host: lanes())
static const int UNITS=8;                                                      // 8 warps a block, each takes every 8th run of 16 places
struct Few{ I8 m,l,h; U8 q; };                                                 // sums of one group
template<int GL> DEV void hand4(const Few*f,int G,I8*P,I8*sh){                 // GL groups a lane, G = 4*GL; sh: shared memory for 256*GL*3 numbers
  const int t=threadIdx.x;
  UNROLL
  for(int g=0;g<GL;++g){ I8*p=sh+(t*GL+g)*3; p[0]=f[g].m; p[1]=f[g].l; p[2]=f[g].h; }
  __syncthreads(); if(t<4*GL){ const int j=t/GL,g=t%GL; I8 m=0,l=0,h=0; for(int k=j;k<UNITS*32;k+=4){ const I8*p=sh+(k*GL+g)*3; m+=p[0]; l+=p[1]; h+=p[2]; } I8*o=P+t*3; atomicAdd((U8*)o,(U8)m); atomicAdd((U8*)o+1,(U8)l); atomicAdd((U8*)o+2,(U8)h); } }
DEV void few1(Few&f,float x,float&big){ const int w=__float2int_rn(x*UP); f.m+=w; f.q+=(U8)((I8)w*w); big=fmaxf(big,fabsf(x)); }
DEV void few2(Few&f){ f.l+=(U4)f.q; f.h+=(I8)(f.q>>32); f.q=0; }
template<class T> DEV U4 bend2(U4 r,float a0,float b0,float a1,float b1){ return pack<T>(silu(__fmaf_rn(a0,lo<T>(r),b0)),silu(__fmaf_rn(a1,hi<T>(r),b1))); }
// one layer of x at 16 places, already as the matrix units want it: a[piece][4]
template<class T,int C,bool BENT> DEV void take(U4 (*a)[4],const uint2*X,size_t row,const float*A,const float*E,int r,int j){       // row: 8-byte words a place
  UNROLL
  for(int b=0;b<C/16;++b){ const uint2 u=X[(size_t)r*row+j*(C/16)+b],v=X[(size_t)(r+8)*row+j*(C/16)+b]; const float*p=A+4*b,*e=E+4*b;
    if(BENT){ a[b][0]=bend2<T>(u.x,p[0],e[0],p[1],e[1]); a[b][2]=bend2<T>(u.y,p[2],e[2],p[3],e[3]); a[b][1]=bend2<T>(v.x,p[0],e[0],p[1],e[1]); a[b][3]=bend2<T>(v.y,p[2],e[2],p[3],e[3]); } else { a[b][0]=u.x; a[b][2]=u.y; a[b][1]=v.x; a[b][3]=v.y; } } }
// the depth convolution (3 layers -> 1, C -> M channels) at one layer, for one pair of outputs
template<class T,int DD,int C,int M> DEV void deep3(float*d,const U4 (*x)[C/16][4],int z,int h,const uint2*W){ d[0]=d[1]=d[2]=d[3]=0;
  UNROLL
  for(int k=0;k<3;++k) if(z+k>0&&z+k-1<DD)
    UNROLL
    for(int b=0;b<C/16;++b){ const uint2 w=W[((k*(C/16)+b)*(M/8)+h)*32+threadIdx.x%32]; const U4 g[2]={w.x,w.y}; mma<T>(d,x[z+k-1][b],g); } }
// ---- the first convolution of a reader: one number a place and layer in, 16 channels out, 3 layers x KH x KH places, every SD-th place. Its input is tiny (24 numbers a place: a zero, the layers, zeros), its answer large, so the answer is rather worked out again wherever it is needed than kept
static const int TX=16,TY=8;                                                   // a block takes 16 x 8 places at a time, a warp one line of them
#ifdef EMU
DEV U4 pull(U4 l,U4 h,int n){ return n?(l>>n)|(h<<(32-n)):l; }
#else
DEV U4 pull(U4 l,U4 h,int n){ return __funnelshift_r(l,h,n); }
#endif
template<int KH,int SD> struct Tile{ static const int PX=(TX-1)*SD+KH,PY=(TY-1)*SD+KH,NB=(KH*KH+3)/4,N=PX*PY*12+4; };
// the input around tile (ty,tx) of a square, zeros outside the picture
template<int KH,int SD> DEV void fetch(U4*S,const uint4*__restrict__ X,int s,int H,int W,int ty,int tx){ typedef Tile<KH,SD> Q; const int HI=H*SD,WI=W*SD; const uint4*x=X+(size_t)s*HI*WI*3;
  for(int i=threadIdx.x;i<Q::PX*Q::PY*3;i+=blockDim.x){ const int p=i/3,y=ty*SD-KH/2+p/Q::PX,v=tx*SD-KH/2+p%Q::PX; ((uint4*)S)[i]=y>=0&&y<HI&&v>=0&&v<WI?x[((size_t)y*WI+v)*3+i%3]:make_uint4(0,0,0,0); } }
// 16 answers at once for the warp: lane row n holds layer za at place pa and layer zb at place pb of the tile (12 words a place); channels 4j..4j+3 come out as two words each
template<class T,int KH,int SD> DEV void first16(const U4*S,const uint2 (*v)[2],int j,int pa,int za,int pb,int zb,U4*a,U4*b){ typedef Tile<KH,SD> Q; const int NB=Q::NB,oa=(za&1)*16,ob=(zb&1)*16; const U4*sa=S+pa*12+(za>>1),*sb=S+pb*12+(zb>>1); U4 A[NB][4];
  UNROLL
  for(int i=0;i<NB;++i){ int q=4*i+j; if(q>=KH*KH) q=0; const int o=(q/KH*Q::PX+q%KH)*12; const U4 a0=sa[o],a1=sa[o+1],b0=sb[o],b1=sb[o+1]; A[i][0]=pull(a0,a1,oa); A[i][2]=a1>>oa; A[i][1]=pull(b0,b1,ob); A[i][3]=b1>>ob; }
  UNROLL
  for(int h=0;h<2;++h){ float d[4]={0,0,0,0};
    UNROLL
    for(int i=0;i<NB;++i){ const U4 g[2]={v[i][h].x,v[i][h].y}; mma<T>(d,A[i],g); } a[h]=pack<T>(d[0],d[1]); b[h]=pack<T>(d[2],d[3]); } }
// MODE 0: only the averages. 1: the averages and the answer, all layers side by side. 2: averages are known: bent and laid down for the next convolution
template<class T,int KH,int SD,int MODE,int ACT,int GL> __global__ void first(int H,int W,int D,Next w,int nb,int J,const uint4*__restrict__ X,const uint2*__restrict__ V,const I8*__restrict__ Pn,Norm o,I8*__restrict__ P,uint2*__restrict__ Y,int*over){ typedef Tile<KH,SD> Q;
  static const int NS=Q::N>256*GL*6?Q::N:256*GL*6; __shared__ __align__(16) U4 S[NS]; __shared__ float2 sh[16]; const int t=threadIdx.x,r=t/32,n=t%32/4,j=t%4,s=blockIdx.x/nb,b0=blockIdx.x%nb,D8=D/8*8; uint2 v[Q::NB][2]; float A[4],E[4],big=0; Few f[GL];
  UNROLL
  for(int i=0;i<Q::NB;++i) for(int h=0;h<2;++h) v[i][h]=V[(i*2+h)*32+t%32];
  UNROLL
  for(int g=0;g<GL;++g) f[g].m=f[g].l=f[g].h=0,f[g].q=0;
  if(MODE==2){ all_groups(sh,Pn,o,s); __syncthreads();
    UNROLL
    for(int k=0;k<4;++k) line(sh,o,16/o.G,4*j+k,A[k],E[k]); }
  const size_t HW=(size_t)H*W; const int wd=MODE==2?w.width/4:D*4;
  auto put=[&](int z,size_t p,int dp,uint2 a,uint2 b){ int k=min((z+w.pad)/w.step,w.imgs-1),q=z+w.pad-k*w.step; for(;k>=0&&q<w.L;--k,q+=w.step){ uint2*y=Y+(((size_t)s*w.imgs+k)*HW+p)*wd+q*4+j; y[0]=a; y[(size_t)dp*wd]=b; } };
  for(int k=0;k<J;++k){ const int q=b0*J+k; if(q>=(H/TY)*(W/TX)) break; const int ty=q/(W/TX)*TY,tx=q%(W/TX)*TX; if(k) __syncthreads(); fetch<KH,SD>(S,X,s,H,W,ty,tx); __syncthreads();
    for(int m=0;m<D;++m){ int pa,pb,z; if(m<D8){ pa=m%8*2; pb=pa+1; z=m/8*8+n; } else { pa=n; pb=n+8; z=m; }    // 8 layers of two places each, or the leftover layers one by one at 16 places
      U4 a[2],b[2]; first16<T,KH,SD>(S,v,j,(r*SD*Q::PX+pa*SD),z,(r*SD*Q::PX+pb*SD),z,a,b); const size_t p=(size_t)(ty+r)*W+tx+pa; const int dp=pb-pa;
      if(MODE==2){
        UNROLL
        for(int h=0;h<2;++h){ a[h]=pack<T>(bend<ACT>(__fmaf_rn(A[2*h],lo<T>(a[h]),E[2*h])),bend<ACT>(__fmaf_rn(A[2*h+1],hi<T>(a[h]),E[2*h+1]))); b[h]=pack<T>(bend<ACT>(__fmaf_rn(A[2*h],lo<T>(b[h]),E[2*h])),bend<ACT>(__fmaf_rn(A[2*h+1],hi<T>(b[h]),E[2*h+1]))); }
        put(z,p,dp,make_uint2(a[0],a[1]),make_uint2(b[0],b[1])); const uint2 o0=make_uint2(0,0); if(z<w.pad) put(-1-z,p,dp,o0,o0); const int e=2*D-1-z; if(e<=(w.imgs-1)*w.step-w.pad+w.L-1) put(e,p,dp,o0,o0); }
      else {
        if(MODE==1){ uint2*y=Y+((size_t)s*HW+p)*wd+z*4+j; y[0]=make_uint2(a[0],a[1]); y[(size_t)dp*wd]=make_uint2(b[0],b[1]); }
        UNROLL
        for(int h=0;h<2;++h){ Few&g0=f[2*h*GL/4],&g1=f[(2*h+1)*GL/4]; few1(g0,lo<T>(a[h]),big); few1(g0,lo<T>(b[h]),big); few1(g1,hi<T>(a[h]),big); few1(g1,hi<T>(b[h]),big); }
        if((m&3)==3)
          UNROLL
          for(int g=0;g<GL;++g) few2(f[g]); } } }
  if(MODE!=2){
    UNROLL
    for(int g=0;g<GL;++g) few2(f[g]); if(!(big<8192.f)) atomicAdd(over+s,1); __syncthreads(); hand4<GL>(f,4*GL,P+(size_t)s*4*GL*3,(I8*)S); } }
// first look at a stack for the depth pooling: only the averages of its depth convolution. BENT: x still wants its own average and SiLU. FL>0: the bent x is also laid down for the next convolution (FL layers, pictures every FS layers, FP zeros in front, FK pictures)
template<class T,int DD,int C,int M,int GL,bool BENT,int FL,int FS,int FP,int FK,bool FROM> __global__ void look(Lie l,int W0,int nb,int J,const uint2*__restrict__ X,const uint2*__restrict__ V,const I8*__restrict__ Px,Norm ox,const uint2*__restrict__ W,const float*__restrict__ zb,I8*__restrict__ P,uint2*__restrict__ Y,int*over){
  static const int KB=C/16; static const bool TS=C<96; static const int NW=TS?3*KB*(M/8)*32:32; __shared__ __align__(16) uint2 wS[NW]; __shared__ float2 sh[64]; __shared__ I8 hh[256*GL*3]; const int t=threadIdx.x,r=t%32/4,j=t%4,s=blockIdx.x/nb,b0=blockIdx.x%nb,n=M/(4*GL); if(TS) for(int i=t;i<NW;i+=blockDim.x) wS[i]=W[i]; if(BENT) all_groups(sh,Px,ox,s); __syncthreads();
  float A[C/4],E[C/4]; if(BENT)
    UNROLL
    for(int k=0;k<C/4;++k) line(sh,ox,C/ox.G,j*(C/4)+k,A[k],E[k]);
  float zs[DD][M/4]; if(DD<=4)
    UNROLL
    for(int z=0;z<DD;++z)
      UNROLL
      for(int k=0;k<M/4;++k) zs[z][k]=zb[z*M+j*(M/4)+k];
  Few f[GL]; float big=0;
  UNROLL
  for(int g=0;g<GL;++g) f[g].m=f[g].l=f[g].h=0,f[g].q=0; const size_t row=l.m*C/4;
  static const int NF=FROM?Tile<3,1>::N:4; __shared__ __align__(16) U4 S[NF]; uint2 fw[3][2]; if(FROM)
    UNROLL
    for(int i=0;i<3;++i) for(int h=0;h<2;++h) fw[i][h]=V[(i*2+h)*32+t%32];
  for(int k=0;k<J;++k){ size_t p; U4 x[DD][KB][4]; if(FROM){ const int q=b0*J+k; if(q*128>=l.HW) break; const int ty=q/(W0/TX)*TY,tx=q%(W0/TX)*TX; if(k) __syncthreads(); fetch<3,1>(S,(const uint4*)X,s,l.HW/W0,W0,ty,tx); __syncthreads(); p=(size_t)(ty+t/32)*W0+tx; }
    else { const int u=(b0*J+k)*UNITS+t/32; if(u*16>=l.HW) break; p=(size_t)u*16; }
    UNROLL
    for(int z=0;z<DD;++z){ if(FROM){ U4 a[2],b[2]; first16<T,3,1>(S,fw,j,t/32*18+r,z,t/32*18+r+8,z,a,b); x[z][0][0]=bend2<T>(a[0],A[0],E[0],A[1],E[1]); x[z][0][2]=bend2<T>(a[1],A[2],E[2],A[3],E[3]); x[z][0][1]=bend2<T>(b[0],A[0],E[0],A[1],E[1]); x[z][0][3]=bend2<T>(b[1],A[2],E[2],A[3],E[3]); } else take<T,C,BENT>(x[z],X+(((size_t)s*l.imgs+z/l.m)*l.HW+p)*row+z%l.m*(C/4),row,A,E,r,j);
      if(FL>0)
        UNROLL
        for(int v=z;v>=-FP;v-=z+1)                                            // the layer itself, and for layer 0 the zeros in front (FP is 0 or 1)
          UNROLL
          for(int i=0;i<FK;++i){ const int q=v+FP-i*FS; if(q>=0&&q<FL&&(v==z||z==0)){ uint2*o=Y+(((size_t)s*FK+i)*l.HW+p)*(FL*C/4)+q*(C/4)+j*KB;
              UNROLL
              for(int b=0;b<KB;++b){ o[(size_t)r*(FL*C/4)+b]=v==z?make_uint2(x[z][b][0],x[z][b][2]):make_uint2(0,0); o[(size_t)(r+8)*(FL*C/4)+b]=v==z?make_uint2(x[z][b][1],x[z][b][3]):make_uint2(0,0); } } } }
    UNROLL
    for(int z=0;z<DD;++z)
      UNROLL
      for(int h=0;h<M/8;++h){ float d[4]; if(TS) deep3<T,DD,C,M>(d,x,z,h,wS); else deep3<T,DD,C,M>(d,x,z,h,W);
        UNROLL
        for(int e=0;e<2;++e){ const float a=DD<=4?zs[z][2*h+e]:zb[z*M+j*(M/4)+2*h+e]; Few&g=f[(2*h+e)/n]; few1(g,d[e]+a,big); few1(g,d[2+e]+a,big); } }
    UNROLL
    for(int g=0;g<GL;++g) few2(f[g]); }
  if(!(big<8192.f)) atomicAdd(over+s,1); hand4<GL>(f,4*GL,P+(size_t)s*4*GL*3,hh); }
// second look: the same depth convolution again, average and SiLU, 1x1x1 to 4 heads, softmax down the column, weighted sum and largest value of x, and the 1x1 convolution behind it (2C -> C) with its averages. F: mean and spread of the depth for each head
template<class T,int DD,int C,int M,int GL,bool BENT,int GP,bool READY,bool FROM> __global__ void choose(Lie l,int W0,int nb,int J,const uint2*__restrict__ N,const uint2*__restrict__ X,const uint2*__restrict__ V,const I8*__restrict__ Px,Norm ox,const uint2*__restrict__ W,const float*__restrict__ zb,const I8*__restrict__ Pn,Norm on,const uint2*__restrict__ H,const float*__restrict__ hb,const uint2*__restrict__ Q,I8*__restrict__ P,uint2*__restrict__ Y,float*__restrict__ F,int*over){
  static const int KB=C/16; static const bool TS=C<96; static const int NW=TS?3*KB*(M/8)*32:32,KH=(M+15)/16,NQ=TS?2*KB*(C/8)*32:32; __shared__ __align__(16) uint2 wS[NW],qS[NQ],hS[KH*32]; __shared__ float2 sh[64],sn[64]; __shared__ I8 hh[256*GP*3]; const int t=threadIdx.x,r=t%32/4,j=t%4,s=blockIdx.x/nb,b0=blockIdx.x%nb;
  if(TS){ for(int i=t;i<NW;i+=blockDim.x) wS[i]=W[i]; for(int i=t;i<NQ;i+=blockDim.x) qS[i]=Q[i]; } for(int i=t;i<KH*32;i+=blockDim.x) hS[i]=H[i]; if(BENT) all_groups(sh,Px,ox,s); all_groups(sn,Pn,on,s); __syncthreads();
  float A[C/4],E[C/4],An[M/4],En[M/4]; if(BENT)
    UNROLL
    for(int k=0;k<C/4;++k) line(sh,ox,C/ox.G,j*(C/4)+k,A[k],E[k]);
  UNROLL
  for(int k=0;k<M/4;++k) line(sn,on,M/on.G,j*(M/4)+k,An[k],En[k]);
  Few f[GP]; float big=0; const float hb0=hb[j];
  UNROLL
  for(int g=0;g<GP;++g) f[g].m=f[g].l=f[g].h=0,f[g].q=0; const size_t row=l.m*C/4;
  static const int NF=FROM?Tile<3,1>::N:4; __shared__ __align__(16) U4 S[NF]; uint2 fw[3][2]; if(FROM)
    UNROLL
    for(int i=0;i<3;++i) for(int h=0;h<2;++h) fw[i][h]=V[(i*2+h)*32+t%32];
  for(int k=0;k<J;++k){ size_t p; U4 x[DD][KB][4]; if(FROM){ const int q=b0*J+k; if(q*128>=l.HW) break; const int ty=q/(W0/TX)*TY,tx=q%(W0/TX)*TX; if(k) __syncthreads(); fetch<3,1>(S,(const uint4*)X,s,l.HW/W0,W0,ty,tx); __syncthreads(); p=(size_t)(ty+t/32)*W0+tx; }
    else { const int u=(b0*J+k)*UNITS+t/32; if(u*16>=l.HW) break; p=(size_t)u*16; } float lg[2][DD],top[2]={-1e30f,-1e30f};
    UNROLL
    for(int z=0;z<DD;++z) if(FROM){ U4 a[2],b[2]; first16<T,3,1>(S,fw,j,t/32*18+r,z,t/32*18+r+8,z,a,b); x[z][0][0]=bend2<T>(a[0],A[0],E[0],A[1],E[1]); x[z][0][2]=bend2<T>(a[1],A[2],E[2],A[3],E[3]); x[z][0][1]=bend2<T>(b[0],A[0],E[0],A[1],E[1]); x[z][0][3]=bend2<T>(b[1],A[2],E[2],A[3],E[3]); } else take<T,C,BENT>(x[z],X+(((size_t)s*l.imgs+z/l.m)*l.HW+p)*row+z%l.m*(C/4),row,A,E,r,j);
    UNROLL
    for(int z=0;z<DD;++z){ U4 v[KH][4];
      UNROLL
      for(int h=0;h<KH;++h) v[h][0]=v[h][1]=v[h][2]=v[h][3]=0;
      UNROLL
      for(int h=0;h<M/8;++h){ float d[4]; if(READY){ const uint2*q=N+((size_t)s*l.HW+p+r)*(DD*M/4)+z*(M/4)+j*(M/16)+h/2; const uint2 e=q[0],g=q[(size_t)8*(DD*M/4)]; const U4 e1=h%2?e.y:e.x,g1=h%2?g.y:g.x; d[0]=lo<T>(e1); d[1]=hi<T>(e1); d[2]=lo<T>(g1); d[3]=hi<T>(g1); } else if(TS) deep3<T,DD,C,M>(d,x,z,h,wS); else deep3<T,DD,C,M>(d,x,z,h,W); const float z0=zb[z*M+j*(M/4)+2*h],z1=zb[z*M+j*(M/4)+2*h+1]; const float a0=An[2*h],a1=An[2*h+1],e0=__fmaf_rn(a0,z0,En[2*h]),e1=__fmaf_rn(a1,z1,En[2*h+1]);
        v[h/2][h%2*2]=pack<T>(silu(__fmaf_rn(a0,d[0],e0)),silu(__fmaf_rn(a1,d[1],e1))); v[h/2][h%2*2+1]=pack<T>(silu(__fmaf_rn(a0,d[2],e0)),silu(__fmaf_rn(a1,d[3],e1))); }
      float o[4]={hb0,0,hb0,0};
      UNROLL
      for(int h=0;h<KH;++h){ const uint2 w=hS[h*32+t%32]; const U4 g[2]={w.x,w.y}; mma<T>(o,v[h],g); }
      lg[0][z]=o[0]; lg[1][z]=o[2]; top[0]=fmaxf(top[0],o[0]); top[1]=fmaxf(top[1],o[2]); }
    float*Fo=F+((size_t)s*l.HW+p+r)*8+j;
    UNROLL
    for(int i=0;i<2;++i){ float sum=0,m=0,v=0;
      UNROLL
      for(int z=0;z<DD;++z){ lg[i][z]=two((lg[i][z]-top[i])*1.44269504f); sum+=lg[i][z]; }
      sum=1.f/sum;
      UNROLL
      for(int z=0;z<DD;++z){ lg[i][z]*=sum; m=__fmaf_rn(lg[i][z],-1.f+2.f*z/(DD-1),m); }
      UNROLL
      for(int z=0;z<DD;++z){ const float e=-1.f+2.f*z/(DD-1)-m; v=__fmaf_rn(lg[i][z]*e,e,v); }
      Fo[i*64]=m; Fo[i*64+4]=v; }
    U4 y[2*KB][4];
    UNROLL
    for(int b=0;b<KB;++b)
      UNROLL
      for(int e=0;e<4;++e){ float a0=0,a1=0,g0=-1e30f,g1=-1e30f; const float*w=lg[e%2];
        UNROLL
        for(int z=0;z<DD;++z){ const float v0=lo<T>(x[z][b][e]),v1=hi<T>(x[z][b][e]); a0=__fmaf_rn(v0,w[z],a0); a1=__fmaf_rn(v1,w[z],a1); g0=fmaxf(g0,v0); g1=fmaxf(g1,v1); }
        y[b][e]=pack<T>(a0,a1); y[KB+b][e]=pack<T>(g0,g1); }
    uint2*o=Y+((size_t)s*l.HW+p+r)*(C/4)+j*KB;
    UNROLL
    for(int b=0;b<KB;++b){ U4 w[4];
      UNROLL
      for(int h=2*b;h<2*b+2;++h){ float d[4]={0,0,0,0};
        UNROLL
        for(int i=0;i<2*KB;++i){ const uint2 q=TS?qS[(i*(C/8)+h)*32+t%32]:Q[(i*(C/8)+h)*32+t%32]; const U4 g[2]={q.x,q.y}; mma<T>(d,y[i],g); }
        const int h2=h-2*b; w[h2]=pack<T>(d[0],d[1]); w[2+h2]=pack<T>(d[2],d[3]);
        UNROLL
        for(int i=0;i<2;++i){ few1(f[2*h/(C/(4*GP))],lo<T>(w[2*i+h2]),big); few1(f[(2*h+1)/(C/(4*GP))],hi<T>(w[2*i+h2]),big); } }
      o[b]=make_uint2(w[0],w[1]); o[(size_t)8*(C/4)+b]=make_uint2(w[2],w[3]); }
    UNROLL
    for(int g=0;g<GP;++g) few2(f[g]); }
  if(!(big<8192.f)) atomicAdd(over+s,1); hand4<GP>(f,4*GP,P+(size_t)s*4*GP*3,hh); }
// twice as large (3/4 and 1/4 of the neighbours) plus R, rounded to 16 bits and averaged
template<class T> __global__ void larger(Lie l,int h,int w,int G,int nb,int J,const U4*__restrict__ X,const U4*__restrict__ R,U4*__restrict__ S,const float*__restrict__ bp,I8*__restrict__ P,int*over){
  const int K=l.C/8,rows=blockDim.x/K,t=threadIdx.x,k0=t%K,s=blockIdx.x/nb,b=blockIdx.x%nb,W=2*w,p0=b*rows*J+t/K,n=p0<l.HW?min(J,(l.HW-1-p0)/rows+1):0; Sum8 a; clear(a); const size_t at=((size_t)s*l.HW+p0)*K+k0,st=(size_t)rows*K; const uint4*__restrict__ r=(const uint4*)R+at,*__restrict__ x=(const uint4*)X+(size_t)s*h*w*K+k0; uint4*__restrict__ o=(uint4*)S+at; float e[8]; int yy=p0/W,xx=p0%W;
  UNROLL
  for(int k=0;k<8;++k) e[k]=bp?bp[k0*8+k]:0.f;
  for(int j=0;j<n;++j){ int y0=(yy+1)/2-1,x0=(xx+1)/2-1; const int y1=min(y0+1,h-1),x1=min(x0+1,w-1); y0=max(y0,0); x0=max(x0,0); const float fy=(yy&1)?.25f:.75f,fx=(xx&1)?.25f:.75f; const uint4 q0=x[((size_t)y0*w+x0)*K],q1=x[((size_t)y0*w+x1)*K],q2=x[((size_t)y1*w+x0)*K],q3=x[((size_t)y1*w+x1)*K],z=r[(size_t)j*st];
    const U4 a0[4]={q0.x,q0.y,q0.z,q0.w},a1[4]={q1.x,q1.y,q1.z,q1.w},a2[4]={q2.x,q2.y,q2.z,q2.w},a3[4]={q3.x,q3.y,q3.z,q3.w},z4[4]={z.x,z.y,z.z,z.w}; const float w0=(1-fy)*(1-fx),w1=(1-fy)*fx,w2=fy*(1-fx),w3=fy*fx; U4 v[4],p[8]={0,0,0,0,0,0,0,0};
    UNROLL
    for(int k=0;k<4;++k){ v[k]=pack<T>(w0*lo<T>(a0[k])+w1*lo<T>(a1[k])+w2*lo<T>(a2[k])+w3*lo<T>(a3[k])+lo<T>(z4[k])+e[2*k],w0*hi<T>(a0[k])+w1*hi<T>(a1[k])+w2*hi<T>(a2[k])+w3*hi<T>(a3[k])+hi<T>(z4[k])+e[2*k+1]); add1(a,p,2*k,lo<T>(v[k])); add1(a,p,2*k+1,hi<T>(v[k])); }
    UNROLL
    for(int k=0;k<8;++k) a.m[k]+=(int)p[k];
    seen(a); o[(size_t)j*st]=make_uint4(v[0],v[1],v[2],v[3]); xx+=rows; while(xx>=W) xx-=W,++yy; }
  if(a.f>>26){ bool big=false; for(int j=0;j<n;++j){ const uint4 v=o[(size_t)j*st]; big|=huge<T>(v.x)||huge<T>(v.y)||huge<T>(v.z)||huge<T>(v.w); } if(big) atomicAdd(over+s,1); }
  hand(a,K,rows,l,G,P+(size_t)s*G*3); }
#ifdef EMU
static float emu_pair[1024][32];
template<int N> DEV void other(float*g){ const int t=emu::cur; for(int z=0;z<N;++z) emu_pair[t][z]=g[z]; emu::yield(2); for(int z=0;z<N;++z) g[z]=t%2?emu_pair[t-1][z]+g[z]:g[z]+emu_pair[t+1][z]; emu::yield(2); }
#else
template<int N> DEV void other(float*g){ const int l=threadIdx.x%32;
  UNROLL
  for(int z=0;z<N;++z) g[z]+=__shfl_sync(0xffffffffu,g[z],l^1); }
#endif
// the planar reader's depth: average and LeakyReLU of its second convolution, one head, softmax over the layers, weighted sum and largest value (16 + 16 channels). Two threads a place, 8 channels each
template<class T,int DD> __global__ void flat(Lie l,int nb,int J,const U4*__restrict__ N,const I8*__restrict__ P,Norm o,const float*__restrict__ w,float wb,U4*__restrict__ Y){
  __shared__ float2 sh[16]; const int t=threadIdx.x,c0=t%2*8,s=blockIdx.x/nb,b=blockIdx.x%nb,rows=blockDim.x/2; all_groups(sh,P,o,s); __syncthreads(); float A[8],E[8],V[8];
  UNROLL
  for(int k=0;k<8;++k){ line(sh,o,1,c0+k,A[k],E[k]); V[k]=w[c0+k]; }
  const size_t row=l.m*2; for(int j=0;j<J;++j){ const int p=(b*J+j)*rows+t/2; if(p>=l.HW) break; U4 x[DD][4]; float g[DD],top=-1e30f;
    UNROLL
    for(int z=0;z<DD;++z){ const uint4 v=((const uint4*)N)[(((size_t)s*l.imgs+z/l.m)*l.HW+p)*row+z%l.m*2+t%2]; x[z][0]=v.x; x[z][1]=v.y; x[z][2]=v.z; x[z][3]=v.w; }
    UNROLL
    for(int z=0;z<DD;++z){ float y=t%2?0.f:wb;
      UNROLL
      for(int k=0;k<4;++k){ x[z][k]=pack<T>(bend<2>(__fmaf_rn(A[2*k],lo<T>(x[z][k]),E[2*k])),bend<2>(__fmaf_rn(A[2*k+1],hi<T>(x[z][k]),E[2*k+1]))); y=__fmaf_rn(V[2*k],lo<T>(x[z][k]),y); y=__fmaf_rn(V[2*k+1],hi<T>(x[z][k]),y); } g[z]=y; }
    other<DD>(g);
    UNROLL
    for(int z=0;z<DD;++z) top=fmaxf(top,g[z]); float sum=0;
    UNROLL
    for(int z=0;z<DD;++z){ g[z]=two((g[z]-top)*1.44269504f); sum+=g[z]; } sum=1.f/sum; U4 y[4],m[4];
    UNROLL
    for(int k=0;k<4;++k){ float a0=0,a1=0,b0=-1e30f,b1=-1e30f;
      UNROLL
      for(int z=0;z<DD;++z){ const float v0=lo<T>(x[z][k]),v1=hi<T>(x[z][k]); a0=__fmaf_rn(v0,g[z],a0); a1=__fmaf_rn(v1,g[z],a1); b0=fmaxf(b0,v0); b1=fmaxf(b1,v1); } y[k]=pack<T>(a0*sum,a1*sum); m[k]=pack<T>(b0,b1); }
    uint4*q=(uint4*)Y+((size_t)s*l.HW+p)*4+t%2; q[0]=make_uint4(y[0],y[1],y[2],y[3]); q[2]=make_uint4(m[0],m[1],m[2],m[3]); } }
// from mean and spread of the depth (4 heads each): the mean, the spread, the distance from the mean of the 5x5 neighbours (zeros outside, always over 25), the steepness
template<class T> __global__ void shape(int H,int W,size_t n,const float4*__restrict__ F,uint4*__restrict__ Y){
  const size_t i=(size_t)blockIdx.x*256+threadIdx.x; if(i>=n) return; const size_t s=i/((size_t)H*W); const int p=(int)(i%((size_t)H*W)),y=p/W,x=p%W; const float4*f=F+s*H*W*2; const float4 m=f[(size_t)p*2],v=f[(size_t)p*2+1]; float a[4]={0,0,0,0};
  for(int j=max(-2,-y);j<=min(2,H-1-y);++j) for(int k=max(-2,-x);k<=min(2,W-1-x);++k){ const float4 q=f[((size_t)(y+j)*W+x+k)*2]; a[0]+=q.x; a[1]+=q.y; a[2]+=q.z; a[3]+=q.w; }
  const float4 r=x+1<W?f[((size_t)p+1)*2]:m,d=y+1<H?f[((size_t)p+W)*2]:m; const float M[4]={m.x,m.y,m.z,m.w},R[4]={r.x,r.y,r.z,r.w},D[4]={d.x,d.y,d.z,d.w}; float e[4],g[4];
  UNROLL
  for(int k=0;k<4;++k){ const float dx=R[k]-M[k],dy=D[k]-M[k]; e[k]=fabsf(M[k]-a[k]/25.f); g[k]=__fsqrt_rn(__fmaf_rn(dx,dx,dy*dy)+1e-6f); }
  Y[i*2]=make_uint4(pack<T>(m.x,m.y),pack<T>(m.z,m.w),pack<T>(v.x,v.y),pack<T>(v.z,v.w)); Y[i*2+1]=make_uint4(pack<T>(e[0],e[1]),pack<T>(e[2],e[3]),pack<T>(g[0],g[1]),pack<T>(g[2],g[3])); }
// layers z0.. of a square of 32-bit floats side by side at every place, filled up with zeros to a multiple of 8. With dz: moved onto the sheet, straight between two layers, no farther than the outer ones
template<class T,bool MOVE> __global__ void columns(int DI,int HW,int z0,int DO,int K,int lead,int B,const float*__restrict__ X,const float*__restrict__ dz,uint4*__restrict__ Y){
  const size_t i=(size_t)blockIdx.x*256+threadIdx.x; if(i>=(size_t)B*HW) return; const size_t s=i/HW,p=i%HW; const float*x=X+s*DI*HW+p; const float o=MOVE?dz[s*HW+p]+.5f*(DI-1)-.5f*(DO-1):0.f;
  for(int k=0;k<K;++k){ float v[8];
    UNROLL
    for(int e=0;e<8;++e){ const int d=8*k+e-lead; if(d<0||d>=DO) v[e]=0; else if(MOVE){ const float z=fminf(fmaxf((float)d+o,0.f),(float)(DI-1)); const int a=(int)z,b=min(a+1,DI-1); const float f=z-a,u=x[(size_t)a*HW],w=x[(size_t)b*HW]; v[e]=__fmaf_rn(f,w,__fmaf_rn(-f,u,u)); } else v[e]=x[(size_t)(z0+d)*HW]; }
    Y[i*K+k]=make_uint4(pack<T>(v[0],v[1]),pack<T>(v[2],v[3]),pack<T>(v[4],v[5]),pack<T>(v[6],v[7])); } }
// a 1x1 convolution with 4C answers a place becomes a picture twice as large with C channels (V3's enlarging), beside K channels kept from the way down
template<class T> __global__ void shuffle(int h,int w,int C,int K,int B,const uint4*__restrict__ X,const float*__restrict__ bp,const uint4*__restrict__ R,uint4*__restrict__ Y){
  const int Z=(C+K)/8,W=2*w; const size_t n=(size_t)B*4*h*w*Z; for(size_t i=(size_t)blockIdx.x*1024+threadIdx.x,e=min(n,(size_t)(blockIdx.x+1)*1024);i<e;i+=256){ const int c=(int)(i%Z); const size_t v=i/Z; if(c*8>=C){ Y[i]=R[v*(K/8)+c-C/8]; continue; }
    const size_t s=v/((size_t)4*h*w); const int p=(int)(v%((size_t)4*h*w)),y=p/W,x=p%W; const uint4 q=X[((s*h+y/2)*w+x/2)*(C/2)+(y%2*2+x%2)*(C/8)+c]; const float*b=bp+c*8; Y[i]=make_uint4(pack<T>(lo<T>(q.x)+b[0],hi<T>(q.x)+b[1]),pack<T>(lo<T>(q.y)+b[2],hi<T>(q.y)+b[3]),pack<T>(lo<T>(q.z)+b[4],hi<T>(q.z)+b[5]),pack<T>(lo<T>(q.w)+b[6],hi<T>(q.w)+b[7])); } }
// ---- handles
static int ce(size_t a,size_t b){ return (int)((a+b-1)/b); }
static int fail(){ return (int)cudaGetLastError(); }
#define TWO(E) (half?(E<HF>):(E<BF>))
// whole places only; enough blocks to keep a card with 148 units busy
static void shares(const Lie&l,int B,int&th,int&nb,int&J){ int K=l.C*l.m/8; th=K>=256?K:256/K*K; int rows=th/K; J=64; nb=ce(l.HW,rows*J); while(J>4&&(size_t)B*l.imgs*nb<148){ J/=2; nb=ce(l.HW,rows*J); } }
static int odd(const Lie&l){ return l.C%8||l.C*l.m>512; }
template<class T> static int gather_(ST q,int B,const Lie&l,int G,const void*X,const void*R,void*S,int bi,const float*bp,I8*P,int*over){ int th,nb,J; shares(l,B,th,nb,J);
  #define GA(a,i) GO(B*l.imgs*nb,th,q,gather<T,a,i>)(l,G,nb,J,(const U4*)X,(const U4*)R,(U4*)S,bp,P,over)
  if(R){ if(bi) GA(true,1); else GA(true,0); } else if(bi==0) GA(false,0); else if(bi==1) GA(false,1); else GA(false,2); return fail(); }
extern "C" int gatherx(ST q,int half,int B,int HW,int C,int m,int imgs,int deep,int G,const void*X,const void*R,void*S,int bi,const float*bp,I8*P,int*over){ Lie l={HW,C,m,imgs,deep}; if(odd(l)||C%G) return -1; return TWO(gather_)(q,B,l,G,X,R,S,bi,bp,P,over); }
static Norm norm(I8 D,int C,int G,float eps,const float*g,const float*b,const float*cb){ Norm o; o.G=G; o.N=D*(C/G); const double N=(double)o.N; o.cv=(float)(1./4294967296./N/N); o.cm=(float)(1./65536./N); o.eps=eps; o.g=g; o.b=b; o.cb=cb; return o; }
template<class T> static int apply_(ST q,int act,int B,const Lie&l,const Next&w,const Norm&o,const void*X,const void*R,const I8*P,void*Y){ int th,nb,J; shares(l,B,th,nb,J);
  #define AP(a,r) GO(B*l.imgs*nb,th,q,apply<T,a,r>)(l,w,nb,J,(const U4*)X,(const U4*)R,P,o,(U4*)Y)
  if(act==0){ if(R) AP(0,true); else AP(0,false); } if(act==1){ if(R) AP(1,true); else AP(1,false); } if(act==2){ if(R) AP(2,true); else AP(2,false); } return fail(); }
extern "C" int applyx(ST q,int half,int act,int B,int HW,int C,int m,int imgs,int deep,int L,int step,int pad,int to,int width,int off,int G,float eps,const float*g,const float*b,const float*cb,const void*X,const void*R,const I8*P,void*Y){ Lie l={HW,C,m,imgs,deep}; Next w={L,step,pad,to,width,off}; if(width%8||off%8||off+L*C>width||odd(l)||C%G||G>512||L>3*step||pad>deep||(to-1)*step-pad+L-deep>deep) return -1; return TWO(apply_)(q,act,B,l,w,norm((I8)HW*deep,C,G,eps,g,b,cb),X,R,P,Y); }
// ---- handles of the depth steps
static int runs(int HW,int J){ return ce(HW,16*UNITS*J); }
template<class T> static int look_(ST q,int kind,int B,const Lie&l,int W0,const void*X,const void*V,const I8*Px,const Norm&ox,const void*W,const float*zb,I8*P,void*Y,int*over){ int J=l.HW>=36864?16:4,nb=runs(l.HW,J);
  #define LO(...) GO(B*nb,UNITS*32,q,look<T,__VA_ARGS__>)(l,W0,nb,J,(const uint2*)X,(const uint2*)V,Px,ox,(const uint2*)W,zb,P,(uint2*)Y,over)
  if(kind==0&&V) LO(16,16,16,4,true,5,4,1,4,true); else if(kind==0) LO(16,16,16,4,true,5,4,1,4,false); else if(kind==1) LO(8,48,24,3,false,0,1,0,1,false); else if(kind==2) LO(4,96,48,4,false,0,1,0,1,false); else return -1; return fail(); }
extern "C" int lookx(ST q,int half,int kind,int B,int HW,int m,int imgs,int W0,const void*X,const void*V,const I8*Px,int G,float eps,const float*g,const float*b,const void*W,const float*zb,I8*P,void*Y,int*over){ static const int DD[3]={16,8,4},CC[3]={16,48,96}; if(kind<0||kind>2||HW%16||m*imgs!=DD[kind]||(V&&(kind||W0%TX||HW%(W0*TY)))) return -1; Lie l={HW,CC[kind],m,imgs,DD[kind]}; return TWO(look_)(q,kind,B,l,W0,X,V,Px,norm((I8)HW*DD[kind],CC[kind],G,eps,g,b,0),W,zb,P,Y,over); }
template<class T> static int choose_(ST q,int kind,int B,const Lie&l,int W0,const void*N,const void*X,const void*V,const I8*Px,const Norm&ox,const void*W,const float*zb,const I8*Pn,const Norm&on,const void*H,const float*hb,const void*Q,I8*P,void*Y,float*F,int*over){ int J=l.HW>=36864?16:4,nb=runs(l.HW,J);
  #define CH(...) GO(B*nb,UNITS*32,q,choose<T,__VA_ARGS__>)(l,W0,nb,J,(const uint2*)N,(const uint2*)X,(const uint2*)V,Px,ox,(const uint2*)W,zb,Pn,on,(const uint2*)H,hb,(const uint2*)Q,P,(uint2*)Y,F,over)
  if(kind==0&&V) CH(16,16,16,4,true,4,false,true); else if(kind==0) CH(16,16,16,4,true,4,false,false); else if(kind==1) CH(8,48,24,3,false,4,false,false); else if(kind==2) CH(4,96,48,4,false,4,false,false); else if(kind==3) CH(2,256,128,4,false,4,true,false); else return -1; return fail(); }
extern "C" int choosex(ST q,int half,int kind,int B,int HW,int m,int imgs,int W0,const void*N,const void*X,const void*V,const I8*Px,int G,float eps,const float*g,const float*b,const void*W,const float*zb,const I8*Pn,int Gn,const float*gn,const float*bn,const void*H,const float*hb,const void*Q,I8*P,void*Y,float*F,int*over){ static const int DD[4]={16,8,4,2},CC[4]={16,48,96,256},MM[4]={16,24,48,128}; if(kind<0||kind>3||(kind==3&&!N)||HW%16||m*imgs!=DD[kind]||(V&&(kind||W0%TX||HW%(W0*TY)))) return -1; const int D=DD[kind]; Lie l={HW,CC[kind],m,imgs,D}; return TWO(choose_)(q,kind,B,l,W0,N,X,V,Px,norm((I8)HW*D,CC[kind],G,eps,g,b,0),W,zb,Pn,norm((I8)HW*D,MM[kind],Gn,eps,gn,bn,0),H,hb,Q,P,Y,F,over); }
template<class T> static int larger_(ST q,int B,int h,int w,const Lie&l,int G,const void*X,const void*R,void*S,const float*bp,I8*P,int*over){ int th,nb,J; shares(l,B,th,nb,J); GO(B*nb,th,q,larger<T>)(l,h,w,G,nb,J,(const U4*)X,(const U4*)R,(U4*)S,bp,P,over); return fail(); }
extern "C" int largerx(ST q,int half,int B,int h,int w,int C,int G,const void*X,const void*R,void*S,const float*bp,I8*P,int*over){ Lie l={4*h*w,C,1,1,1}; if(odd(l)||C%G) return -1; return TWO(larger_)(q,B,h,w,l,G,X,R,S,bp,P,over); }
template<class T> static int flat_(ST q,int B,const Lie&l,const Norm&o,const void*N,const I8*P,const float*w,float wb,void*Y){ int J=8,nb=ce(l.HW,128*J); GO(B*nb,256,q,flat<T,17>)(l,nb,J,(const U4*)N,P,o,w,wb,(U4*)Y); return fail(); }
extern "C" int flatx(ST q,int half,int B,int HW,int m,int imgs,const void*N,const I8*P,float eps,const float*g,const float*b,const float*w,float wb,void*Y){ Lie l={HW,16,m,imgs,17}; if(m*imgs<17) return -1; return TWO(flat_)(q,B,l,norm((I8)HW*17,16,16,eps,g,b,0),N,P,w,wb,Y); }
extern "C" int shapex(ST q,int half,int B,int H,int W,const void*F,void*Y){ const size_t n=(size_t)B*H*W; if(half) GO(ce(n,256),256,q,shape<HF>)(H,W,n,(const float4*)F,(uint4*)Y); else GO(ce(n,256),256,q,shape<BF>)(H,W,n,(const float4*)F,(uint4*)Y); return fail(); }
template<class T> static int columns_(ST q,int B,int DI,int HW,int z0,int DO,int K,int lead,const float*X,const float*dz,void*Y){ const int k=ce((size_t)B*HW,256); if(dz) GO(k,256,q,columns<T,true>)(DI,HW,z0,DO,K,lead,B,X,dz,(uint4*)Y); else GO(k,256,q,columns<T,false>)(DI,HW,z0,DO,K,lead,B,X,dz,(uint4*)Y); return fail(); }
extern "C" int columnsx(ST q,int half,int B,int DI,int HW,int z0,int DO,int width,int lead,const float*X,const float*dz,void*Y){ if(z0<0||(!dz&&z0+DO>DI)||width%8||lead<0||lead+DO>width) return -1; return TWO(columns_)(q,B,DI,HW,z0,DO,width/8,lead,X,dz,Y); }
extern "C" int shufflex(ST q,int half,int B,int h,int w,int C,int K,const void*X,const float*b,const void*R,void*Y){ if(C%8||K%8) return -1; const int k=ce((size_t)B*4*h*w*((C+K)/8),1024); if(half) GO(k,256,q,shuffle<HF>)(h,w,C,K,B,(const uint4*)X,b,(const uint4*)R,(uint4*)Y); else GO(k,256,q,shuffle<BF>)(h,w,C,K,B,(const uint4*)X,b,(const uint4*)R,(uint4*)Y); return fail(); }
// ---- handle of the first convolution. H x W: places of the answer; X: 24 numbers a place (zero, D layers, zeros), SD times as large; V: weights ready for the lanes (host: firsts())
template<class T> static int first_(ST q,int kind,int mode,int act,int B,int H,int W,int D,const Next&w,const Norm&o,const void*X,const void*V,const I8*Pn,I8*P,void*Y,int*over){ int J=16; const int tl=(H/TY)*(W/TX); while(J>1&&(size_t)B*ce(tl,J)<600) J/=2; const int nb=ce(tl,J);
  #define FI(...) GO(B*nb,256,q,first<T,__VA_ARGS__>)(H,W,D,w,nb,J,(const uint4*)X,(const uint2*)V,Pn,o,P,(uint2*)Y,over)
  const int g=o.G/4; if(kind==0){ if(mode==0){ if(g==4) FI(3,1,0,0,4); else FI(3,1,0,0,1); } else if(mode==1){ if(g==4) FI(3,1,1,0,4); else FI(3,1,1,0,1); } else if(act==1) FI(3,1,2,1,1); else FI(3,1,2,2,1); }
  else { if(mode==0){ if(g==4) FI(5,2,0,0,4); else FI(5,2,0,0,1); } else if(mode==2&&act==1) FI(5,2,2,1,1); else return -1; } return fail(); }
extern "C" int firstx(ST q,int half,int kind,int mode,int act,int B,int H,int W,int D,int L,int step,int pad,int to,int width,int G,float eps,const float*g,const float*b,const void*X,const void*V,const I8*Pn,I8*P,void*Y,int*over){ if(H%TY||W%TX||D>21||(G!=4&&G!=16)||kind<0||kind>1||mode<0||mode>2) return -1; Next w={L,step,pad,to,width,0}; if(mode==2&&(width%8||L*16>width||L>3*step||(to-1)*step-pad+L-D>D||to<1)) return -1; return TWO(first_)(q,kind,mode,act,B,H,W,D,w,norm((I8)H*W*D,16,G,eps,g,b,0),X,V,Pn,P,Y,over); }
#ifndef EMU
extern "C" void roomyx(int percent){ roomy=percent; }                         // -1: as the driver likes, for measuring
#endif
