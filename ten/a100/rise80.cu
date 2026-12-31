// Reader V5's way up for Ampere cards (A100: sm_80), called as the B300's steps (up.cu); only the weight tables lie differently.
//   statsx: the depth's mean and spread for each head -> those, the distance of the means from the mean of their 5x5 neighbours, their steepness -> 3x3 convolution 16 -> 16, averages
//   joinx: [what the depth choice brings (C numbers a place) and statsx's answers (16), both averaged and bent] -> 1x1 convolution to N, plus the smaller picture twice as large, plus a shift; averages
//   bentx: average, bend, write, averages of what was written.   headx: the last step of the net, one number a place
// Averages: 32-bit float sums over a small chunk that depends on the place in the square only, then whole numbers, so a square gives the same whatever stands beside it.
#include "ampere_b.h"
static int ce2(size_t a,size_t b){ return (int)((a+b-1)/b); }
#ifndef EMU
DEV int ce2d(int a,int b){ return (a+b-1)/b; }
#else
#define ce2d ce2
#endif
struct Up{ int H,W,B,C,N,G,items,parts; };                                      // squares of H x W places; C numbers a place in, N out, G groups of the averages handed on; parts: the N answers in shares, each block one share
static const float KS=-1.44269504f;                                             // SiLU of y with x = KS y: x/(KS + KS 2^x)
DEV float bend_(float x){ return x*over1(__fmaf_rn(KS,two(x),KS)); }
DEV float over8(float f){ f+=__shfl_xor_sync(0xffffffffu,f,4); f+=__shfl_xor_sync(0xffffffffu,f,8); return f+__shfl_xor_sync(0xffffffffu,f,16); }         // the numbers of 8 lanes that belong to the same channel, added up
#ifdef EMU
DEV float root(float x){ return sqrtf(x); }
#else
DEV float root(float x){ float r; asm("sqrt.approx.f32 %0, %1;":"=f"(r):"f"(x)); return r; }                                    // off by at most 2^-23 of itself; rounded to 16 bits right after
#endif
DEV float4 add4(float4 a,float4 b){ return make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w); }
// ---- statsx. A region is 16 lines x 32 places; several small blocks share a unit, so that one works while others wait for memory. The 16 numbers of a place (zeros outside the picture) lie in shared memory as two planes of 8, 16 bytes a place, so what a matrix instruction reads lies in one piece
#ifndef SB_
#define SB_ 3
#endif
static const int R_=32,RY=16,BX=R_+2,BY=RY+2,MX=R_+6,MY=RY+6,NB_=BX*BY,NM=MX*MY,NS_=MY*BX,TOT_=(2*NB_+NM+NS_)*16,SALL=TOT_+16*TOT6;
template<class T> __global__ void __launch_bounds__(128,SB_) stats(Up l,const float4*__restrict__ F,const U4*__restrict__ V,uint4*__restrict__ Z,I8*__restrict__ P,int*over){
  SHM(shm) static const int JM=(NM+127)/128,JB=(NB_+127)/128; const int t=threadIdx.x,w=t/32,i=t%32,g=i%4,r=i/4,rx=ce2d(l.W,R_),rs=rx*ce2d(l.H,RY),i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x); const bool g1=g&1,g2=g&2; T0_
  char*const A=shm; const U4 S=where(shm); float4*const M=(float4*)(shm+2*NB_*16),*const S5=M+NM; const float4 none=make_float4(0,0,0,0); U4 b[9][4];
  UNROLL
  for(int k=0;k<36;++k) b[k>>2][k&3]=V[k*32+i];
  int sq=-1; if(t<96) put_4(S+TOT_+t*4,0);
  for(int n=i0;n<i1;++n){ const int s=n/rs,c=n%rs,y0=c/rx*RY,x0=c%rx*R_; const float4*const f=F+(size_t)s*l.H*l.W*2; T_(0)
    { float4 m[JM],v[JB];                                                       // the means go into M, the spreads, rounded, straight into their place of the convolution's input
      UNROLL
      for(int j=0;j<JM;++j){ const int k=t+j*128,y=y0+k/MX-3,x=x0+k%MX-3; m[j]=k<NM&&y>=0&&x>=0&&y<l.H&&x<l.W?f[((size_t)y*l.W+x)*2]:none; }
      UNROLL
      for(int j=0;j<JB;++j){ const int k=t+j*128,y=y0+k/BX-1,x=x0+k%BX-1; v[j]=k<NB_&&y>=0&&x>=0&&y<l.H&&x<l.W?f[((size_t)y*l.W+x)*2+1]:none; }
      __syncthreads(); if(s!=sq){ if(sq>=0&&t<16) drain(S+TOT_+t*TOT6,P+((size_t)sq*l.G+t/(16/l.G))*3); sq=s; }           // everybody is through with the last region
      UNROLL
      for(int j=0;j<JM;++j) if(t+j*128<NM) M[t+j*128]=m[j];
      UNROLL
      for(int j=0;j<JB;++j) if(t+j*128<NB_) ((uint2*)A)[(t+j*128)*2+1]=make_uint2(pack<T>(v[j].x,v[j].y),pack<T>(v[j].z,v[j].w)); }
    __syncthreads(); T_(1)
    if(t<MY*5){ const int y=t/5,h=t%5*7; const float4*const q=M+y*MX+h; float4*const o=S5+y*BX+h; float4 e[5];              // five across: a thread does seven places side by side
      UNROLL
      for(int k=0;k<4;++k) e[k+1]=q[k];
      UNROLL
      for(int k=0;k<7;++k) if(h+k<BX){
          UNROLL
          for(int a=0;a<4;++a) e[a]=e[a+1];
          e[4]=q[k+4]; o[k]=add4(add4(add4(e[0],e[1]),add4(e[2],e[3])),e[4]); } } __syncthreads();
    if(t<BX*3){ const int bx=t%BX,h=t/BX*6,x=x0+bx-1; const float4*const q=S5+h*BX+bx,*const c0=M+(h+2)*MX+bx+2; float4 e[5],m0=c0[0];          // five down: a thread does six places below each other
      UNROLL
      for(int k=0;k<4;++k) e[k+1]=q[k*BX];
      UNROLL
      for(int k=0;k<6;++k){ const int by=h+k,y=y0+by-1;
        UNROLL
        for(int a=0;a<4;++a) e[a]=e[a+1];
        e[4]=q[(k+4)*BX]; const float4 a4=add4(add4(add4(e[0],e[1]),add4(e[2],e[3])),e[4]),dn=c0[(k+1)*MX],rt=c0[k*MX+1]; uint2 p=make_uint2(0,0); uint4 z=make_uint4(0,0,0,0); if(y>=0&&x>=0&&y<l.H&&x<l.W){ const float4 R1=x+1<l.W?rt:m0,D1=y+1<l.H?dn:m0; const float M4[4]={m0.x,m0.y,m0.z,m0.w},R4[4]={R1.x,R1.y,R1.z,R1.w},D4[4]={D1.x,D1.y,D1.z,D1.w},A4[4]={a4.x,a4.y,a4.z,a4.w}; float e4[4],g4[4];
          UNROLL
          for(int a=0;a<4;++a){ const float dx=R4[a]-M4[a],dy=D4[a]-M4[a]; e4[a]=fabsf(M4[a]-A4[a]*.04f); g4[a]=root(__fmaf_rn(dx,dx,dy*dy)+1e-6f); }
          p=make_uint2(pack<T>(m0.x,m0.y),pack<T>(m0.z,m0.w)); z=make_uint4(pack<T>(e4[0],e4[1]),pack<T>(e4[2],e4[3]),pack<T>(g4[0],g4[1]),pack<T>(g4[2],g4[3])); }
        ((uint2*)A)[(by*BX+bx)*2]=p; ((uint4*)(A+NB_*16))[by*BX+bx]=z; m0=dn; } }
    __syncthreads(); T_(2) float m[4]={0,0,0,0},q[4]={0,0,0,0};
    ONCE
    for(int k=0;k<RY/2;++k){ const int y=w*(RY/4)+(k>>1),x=(k&1)*16; if(y0+y>=l.H||x0+x>=l.W) continue;                           // 16 places of a line after the other, the whole warp the same way
      const U4 at=S+(U4)((i>>4)*NB_+y*BX+x+i%16)*16; U4 a[2][4]; float o[2][4]; grid4(a[0],at);
      UNROLL
      for(int d=0;d<9;++d){ if(d<8) grid4(a[~d&1],at+((d+1)/3*BX+(d+1)%3)*16);
        UNROLL
        for(int h=0;h<2;++h) if(d==0) mma0<T>(o[h],a[0],b[0]+2*h); else mma<T>(o[h],a[d&1],b[d]+2*h); }
      U4 d[4];
      UNROLL
      for(int e=0;e<4;++e){ const float u=o[e&1][e&2],v=o[e&1][(e&2)+1]; const int c1=(e&1)*2; m[c1]+=u; m[c1+1]+=v; q[c1]=__fmaf_rn(u,u,q[c1]); q[c1+1]=__fmaf_rn(v,v,q[c1+1]); d[e]=pack<T>(u,v); }
      swap4(d,g1,g2); Z[(((size_t)s*l.H+y0+y)*l.W+x0+x+r+8*(g>>1))*2+(g&1)]=make_uint4(d[0],d[1],d[2],d[3]); }
    UNROLL
    for(int e=0;e<4;++e){ const float a=over8(m[e]),c1=over8(q[e]); if(i<4) pour(S+TOT_+(U4)(8*(e>>1)+2*g+(e&1))*TOT6,a,c1,over+s); }
    T_(3) }
  __syncthreads(); if(sq>=0&&t<16) drain(S+TOT_+t*TOT6,P+((size_t)sq*l.G+t/(16/l.G))*3); }
// ---- joinx. A region: TY lines x 16 places, in blocks of 4 x 4 places, 16 a matrix. J's raw numbers and the smaller picture come into shared memory by copies asked for one region ahead (BUF 2); a warp averages and bends a block's numbers in registers and goes straight on with them.
// The smaller picture twice as large (3/4 and 1/4 of the neighbours, the edge repeated) is a matrix product as well: a block's 16 places lean on the same 4 x 4 places of the smaller picture with fixed weights (9/16, 3/16, 1/16, exact in 16 bits), so its answers are added up in the same registers.
// K: pieces of 16 numbers of J; N: answers of a share, in NV pieces of 8 (24 are filled up to 32: the last piece is worked out and thrown away); WP: warps
template<int K,int N,int TY,int BUF,int WP> struct Join{ static const int N8=N/8,NV=(N8+1)/2*2,K8=2*K,Q=TY,LY=TY/2+2,LX=10,RAW=TY*16*K8*16,LOW=NV*LY*LX*16,ONE=RAW+LOW,WT=BUF*ONE,AB=WT+K*NV*256,SF=AB+K*128,TOT=SF+NV*32,ALL=TOT+N*TOT6,TH=WP*32; };          // Q: blocks of 4 x 4 a region (TY/4 x 4)
DEV float half_(int d,int i){ static const float none=0; return d==0?(i==0?.25f:i==1?.75f:none):d==1?(i==1?.75f:i==2?.25f:none):d==2?(i==1?.25f:i==2?.75f:none):(i==2?.75f:i==3?.25f:none); }                                // how much place d of four takes from place i of the four half as large
template<class T,int K,int N,int TY,int BUF,int WP,int BLK> __global__ void __launch_bounds__(WP*32,BLK) join(Up l,Norm oy,Norm oz,const uint4*__restrict__ Y,const I8*__restrict__ Py,const uint4*__restrict__ Z,const I8*__restrict__ Pz,const uint4*__restrict__ V,const uint4*__restrict__ X,const float*__restrict__ sh,uint4*__restrict__ S,I8*__restrict__ P,int*over){
  typedef Join<K,N,TY,BUF,WP> J; SHM(shm) static const int N8=J::N8,NV=J::NV,K8=J::K8,LY=J::LY,LX=J::LX,TH=J::TH; const int t=threadIdx.x,w=t/32,i=t%32,g=i%4,r=i/4,rx=l.W/16,rs=rx*(l.H/TY),nb=gridDim.x/l.parts,part=blockIdx.x/nb,b0=blockIdx.x%nb,i0=(int)((I8)b0*l.items/nb),i1=(int)((I8)(b0+1)*l.items/nb),h=l.H/2,wl=l.W/2,KY=l.C/8,KN=l.N/8; if(i1<=i0) return;
  const U4 M=where(shm); const bool g1=g&1,g2=g&2; U4 ua[4]; T0_                // ua: the lane's share of the fixed weights
  UNROLL
  for(int e=0;e<4;++e){ const int p=r+(e&1)*8,k=2*g+(e>>1)*8; const float a=half_(p>>2,k>>2)*half_(p&3,k&3),b=half_(p>>2,k>>2)*half_(p&3,(k&3)+1); ua[e]=pack<T>(a,b); }
  for(int c=t;c<K*NV*16;c+=TH) ask16(M+J::WT+c*16,V+(size_t)part*K*NV*16+c); asked();
  for(int c=t;c<NV*8;c+=TH) put_4(M+J::SF+c*4,c<N?__float_as_uint(sh[part*N+c]):0u);
  for(int c=t;c<N*6;c+=TH) put_4(M+J::TOT+c*4,0);
  auto all_in=[&](int s){ for(int c=t;c<N;c+=TH) drain(M+J::TOT+c*TOT6,P+((size_t)s*l.G+(part*N+c)/(l.N/l.G))*3); };
  auto ask=[&](int n){ const int s=n/rs,q=n%rs,y0=q/rx*TY,x0=q%rx*16; const U4 to=M+(U4)(BUF==2?n&1:0)*J::ONE;
    for(int c=t;c<TY*16*K8;c+=TH){ const int p=c/K8,k=c%K8,y=p>>4,x=p&15; const size_t at=((size_t)((U4)s*l.H+y0+y)*l.W+x0+x); ask16(to+(U4)((((y>>2)*4+(x>>2))*K8+k)*16+(y&3)*4+(x&3))*16,k<KY?Y+at*KY+k:Z+at*2+(k-KY)); }
    for(int c=t;c<N8*LY*LX;c+=TH){ const int v=c/(LY*LX),p=c%(LY*LX),y=min(max(y0/2-1+p/LX,0),h-1),x=min(max(x0/2-1+p%LX,0),wl-1); ask16(to+J::RAW+c*16,X+(((size_t)((U4)s*h+y))*wl+x)*KN+part*N8+v); } asked(); };
  if(BUF==2) ask(i0); int sq=-1;
  for(int n=i0;n<i1;++n){ const int s=n/rs,q0=n%rs,y0=q0/rx*TY,x0=q0%rx*16; const U4 raw=M+(U4)(BUF==2?n&1:0)*J::ONE,low=raw+J::RAW; T_(0)
    if(BUF==1){ __syncthreads(); ask(n); } here<0>(); __syncthreads(); T_(1)     // this region's numbers have come, everybody's, and everybody is through with the last one
    if(s!=sq){ if(sq>=0) all_in(sq); sq=s; for(int c=t;c<4*K;c+=TH){ const int k=c>>2,gg=c&3; float a[4],e[4];
        UNROLL
        for(int u=0;u<4;++u){ const int ch=16*k+8*(u>>1)+2*gg+(u&1); const bool y=ch<l.C; const int cc=y?ch:ch-l.C,G=y?oy.G:oz.G,per=(y?l.C:16)/G; float rr,mm; finish((y?Py:Pz)+((size_t)s*G+cc/per)*3,y?oy.N:oz.N,y?oy.cv:oz.cv,y?oy.cm:oz.cm,y?oy.eps:oz.eps,rr,mm); const float a0=rr*(y?oy.g:oz.g)[cc]; a[u]=a0*KS; e[u]=__fmaf_rn(a0,-mm,(y?oy.b:oz.b)[cc])*KS; }
        sh_put(M+J::AB+c*32,make_uint4(__float_as_uint(a[0]),__float_as_uint(a[1]),__float_as_uint(a[2]),__float_as_uint(a[3]))); sh_put(M+J::AB+c*32+16,make_uint4(__float_as_uint(e[0]),__float_as_uint(e[1]),__float_as_uint(e[2]),__float_as_uint(e[3]))); } __syncthreads(); }
    if(BUF==2&&n+1<i1) ask(n+1); float m[NV][2],q[NV][2];
    UNROLL
    for(int v=0;v<NV;++v) m[v][0]=m[v][1]=q[v][0]=q[v][1]=0;
    ONCE
    for(int b=w;b<J::Q;b+=WP){ U4 a[K][4]; float c[NV][4]; const int by=b>>2,bx=b&3;
      UNROLL
      for(int k=0;k<K;++k){ U4 u[4]; grid4(u,raw+(U4)((b*K8+2*k+(i>>4))*16+i%16)*16); const uint4 a4=sh_get(M+J::AB+(k*4+g)*32),e4=sh_get(M+J::AB+(k*4+g)*32+16); const U4 a_[4]={a4.x,a4.y,a4.z,a4.w},e_[4]={e4.x,e4.y,e4.z,e4.w};
        UNROLL
        for(int e=0;e<4;++e){ const int z=e&2; a[k][e]=pack<T>(bend_(__fmaf_rn(__uint_as_float(a_[z]),lo<T>(u[e]),__uint_as_float(e_[z]))),bend_(__fmaf_rn(__uint_as_float(a_[z+1]),hi<T>(u[e]),__uint_as_float(e_[z+1])))); } }
      UNROLL
      for(int v=0;v<NV;++v){ const uint2 z=sh_2(M+J::SF+(v*8+2*g)*4); c[v][0]=c[v][2]=__uint_as_float(z.x); c[v][1]=c[v][3]=__uint_as_float(z.y); }
      UNROLL
      for(int v=0;v<NV;v+=2){ U4 u[4]; const int k=i%16; grid4t(u,low+(U4)(((v+(i>>4))*LY+by*2+(k>>2))*LX+bx*2+(k&3))*16); mma<T>(c[v],ua,u); mma<T>(c[v+1],ua,u+2); }
      UNROLL
      for(int k=0;k<K;++k)
        UNROLL
        for(int v=0;v<NV;v+=2){ U4 u[4]; grid4(u,M+J::WT+(U4)(k*NV/2+v/2)*512+i*16); mma<T>(c[v],a[k],u); mma<T>(c[v+1],a[k],u+2); }
      const int p=r+8*(g>>1); uint4*const to=S+(((size_t)((U4)s*l.H+y0+by*4+(p>>2)))*l.W+x0+bx*4+(p&3))*KN+part*N8+(g&1);
      UNROLL
      for(int v=0;v<NV;v+=2){ U4 d[4];
        UNROLL
        for(int e=0;e<4;++e){ const int z=v+(e&1); const float x=c[z][e&2],y=c[z][(e&2)+1]; m[z][0]+=x; m[z][1]+=y; q[z][0]=__fmaf_rn(x,x,q[z][0]); q[z][1]=__fmaf_rn(y,y,q[z][1]); d[e]=pack<T>(x,y); }
        swap4(d,g1,g2); if(v+(g&1)<N8) to[v]=make_uint4(d[0],d[1],d[2],d[3]); } }
    UNROLL
    for(int v=0;v<N8;++v)
      UNROLL
      for(int e=0;e<2;++e){ const float a=over8(m[v][e]),b=over8(q[v][e]); if(i<4) pour(M+J::TOT+(U4)(8*v+2*g+e)*TOT6,a,b,over+s); }
    T_(2) }
  __syncthreads(); all_in(sq); }
// ---- bentx. Average, bend, write, and the averages of what was written. A thread holds 8 channels and every `rows`th of the block's places; its share is one chunk
template<class T> __global__ void __launch_bounds__(256,3) bent(Up l,Norm o,int nb,const uint4*__restrict__ X,const I8*__restrict__ Px,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  __shared__ I8 sc[2048]; float2*const nm=(float2*)sc; const int t=threadIdx.x,K=l.C/8,rows=blockDim.x/K,k0=t%K,s=blockIdx.x/nb,b=blockIdx.x%nb,HW=l.H*l.W; all_groups(nm,Px,o,s); __syncthreads(); float a[8],e[8],m[8],q[8];
  UNROLL
  for(int k=0;k<8;++k){ line(nm,o,l.C/o.G,k0*8+k,a[k],e[k]); a[k]*=KS; e[k]*=KS; m[k]=q[k]=0; }
  const int p0=(int)((I8)b*HW/nb),p1=(int)((I8)(b+1)*HW/nb); const uint4*const x=X+(size_t)s*HW*K+k0; uint4*const y=Y+(size_t)s*HW*K+k0;
  if(t<rows*K) for(int p=p0+t/K;p<p1;p+=4*rows){ uint4 v[4];
    UNROLL
    for(int j=0;j<4;++j) if(p+j*rows<p1) v[j]=x[(size_t)(p+j*rows)*K];
    UNROLL
    for(int j=0;j<4;++j) if(p+j*rows<p1){ const U4 v4[4]={v[j].x,v[j].y,v[j].z,v[j].w}; U4 d[4];
        UNROLL
        for(int k=0;k<4;++k){ const float f=bend_(__fmaf_rn(a[2*k],lo<T>(v4[k]),e[2*k])),h=bend_(__fmaf_rn(a[2*k+1],hi<T>(v4[k]),e[2*k+1])); d[k]=pack<T>(f,h); m[2*k]+=f; m[2*k+1]+=h; q[2*k]=__fmaf_rn(f,f,q[2*k]); q[2*k+1]=__fmaf_rn(h,h,q[2*k+1]); }
        y[(size_t)(p+j*rows)*K]=make_uint4(d[0],d[1],d[2],d[3]); } }
  I8 sum=0,sq=0; bool bad=false; __syncthreads();
  if(t<rows*K)
    UNROLL
    for(int k=0;k<8;++k) sc[t*8+k]=fix16(m[k]),bad|=!(q[k]<1073741824.f);
  __syncthreads(); if(t<l.C) for(int r=0;r<rows;++r) sum+=sc[(r*K+t/8)*8+t%8]; __syncthreads();
  if(t<rows*K)
    UNROLL
    for(int k=0;k<8;++k) sc[t*8+k]=(I8)fix32(q[k]);
  __syncthreads(); if(t<l.C){ U8 lo2=0,hi2=0; for(int r=0;r<rows;++r){ sq=sc[(r*K+t/8)*8+t%8]; lo2+=(U4)sq; hi2+=(U8)sq>>32; } I8*const d=P+((size_t)s*l.G+t/(l.C/l.G))*3; atomicAdd((U8*)d,(U8)sum); atomicAdd((U8*)d+1,lo2); atomicAdd((U8*)d+2,hi2); } if(bad) atomicAdd(over+s,1); }
// ---- headx. The last step of the net: average, bend, one weighted sum a place, in 32 bits throughout
template<class T> __global__ void head(Up l,Norm o,int nb,const uint4*__restrict__ X,const I8*__restrict__ Px,const float*__restrict__ v,float shift,float*__restrict__ Y){
  __shared__ float2 nm[64]; __shared__ float ab[64]; const int t=threadIdx.x,s=blockIdx.x/nb,b=blockIdx.x%nb,HW=l.H*l.W; all_groups(nm,Px,o,s); __syncthreads(); if(t<l.C) line(nm,o,l.C/o.G,t,ab[2*t],ab[2*t+1]); __syncthreads(); float a[24],e[24],w[24];
  UNROLL
  for(int k=0;k<24;++k) a[k]=ab[2*k]*KS,e[k]=ab[2*k+1]*KS,w[k]=v[k];
  for(int p=(int)((I8)b*HW/nb)+t;p<(int)((I8)(b+1)*HW/nb);p+=blockDim.x){ const size_t at=(size_t)s*HW+p; float y=shift; uint4 u[3];
    UNROLL
    for(int k=0;k<3;++k) u[k]=X[at*3+k];
    UNROLL
    for(int k=0;k<3;++k){ const U4 v4[4]={u[k].x,u[k].y,u[k].z,u[k].w};
      UNROLL
      for(int j=0;j<4;++j){ const int c=k*8+2*j; y=__fmaf_rn(w[c],bend_(__fmaf_rn(a[c],lo<T>(v4[j]),e[c])),y); y=__fmaf_rn(w[c+1],bend_(__fmaf_rn(a[c+1],hi<T>(v4[j]),e[c+1])),y); } }
    Y[at]=y; } }
// ---- handles, arguments as in up.cu. All arrays channels last. statsx: F (B, H*W, 8) 32-bit floats, V: stat80(); joinx: V: joined80() of rise80.py. -1: not a shape these steps can do. Without stream and arrays: 80, the number of these layouts
extern "C" int statsx(ST q,int half,int B,int H,int W,int G,const void*F,const void*V,void*Z,I8*P,int*over){ if(!q&&!F) return 80; if(16%G||W%16) return -1; const Up l={H,W,B,16,16,G,B*ce2(H,RY)*ce2(W,R_),1};
  return launch(half?stats<HF>:stats<BF>,min(SB_*units(),l.items),128,SALL,q,l,(const float4*)F,(const U4*)V,(uint4*)Z,P,over); }
extern "C" int joinx(ST q,int half,int B,int H,int W,int C,int N,int Gy,int Gz,int G,float ey,float ez,const float*gy,const float*by,const float*gz,const float*bz,const void*Y,const I8*Py,const void*Z,const I8*Pz,const void*V,const void*X,const float*sh,void*S,I8*P,int*over){
  if(!q&&!Y) return 80; if(W%16||H%2||C%16||C%Gy||16%Gz||N%G) return -1; const Norm oy=norm_(Gy,(I8)H*W,C,ey,gy,by),oz=norm_(Gz,(I8)H*W,16,ez,gz,bz);
#define JOIN(CC,NN,ONE_,TY,BUF,WP,BLK) if(C==CC&&N==NN){ typedef Join<CC/16+1,ONE_,TY,BUF,WP> J; static_assert(J::ALL*BLK<=163840,"shared memory"); const int parts=NN/ONE_; if(H%TY||G%parts) return -1; const Up l={H,W,B,C,N,G,B*(H/TY)*(W/16),parts}; \
    return launch(half?join<HF,CC/16+1,ONE_,TY,BUF,WP,BLK>:join<BF,CC/16+1,ONE_,TY,BUF,WP,BLK>,min(ce2(BLK*units(),parts),l.items)*parts,WP*32,J::ALL,q,l,oy,oz,(const uint4*)Y,Py,(const uint4*)Z,Pz,(const uint4*)V,(const uint4*)X,sh,(uint4*)S,P,over); }
  JOIN(16,24,24,16,2,4,3) JOIN(48,48,48,8,2,4,3) JOIN(96,96,96,8,2,8,1) JOIN(256,256,128,8,1,8,1) return -1; }
extern "C" int bentx(ST q,int half,int B,int H,int W,int C,int Gx,int G,float eps,const float*g,const float*b,const void*X,const I8*Px,void*Y,I8*P,int*over){ if(C%8||C%Gx||C%G||Gx>64) return -1; const Up l={H,W,B,C,C,G,0,1}; const int rows=256/(C/8),nb=max(1,H*W/(rows*64)); GO(B*nb,256,q,(half?bent<HF>:bent<BF>))(l,norm_(Gx,(I8)H*W,C,eps,g,b),nb,(const uint4*)X,Px,(uint4*)Y,P,over); return (int)cudaGetLastError(); }
extern "C" int headx(ST q,int half,int B,int H,int W,int C,int Gx,float eps,const float*g,const float*b,const void*X,const I8*Px,const float*v,float shift,float*Y){ if(C!=24||Gx>24) return -1; const Up l={H,W,B,C,1,0,0,1}; const int nb=max(1,H*W/2048); GO(B*nb,256,q,(half?head<HF>:head<BF>))(l,norm_(Gx,(I8)H*W,C,eps,g,b),nb,(const uint4*)X,Px,v,shift,Y); return (int)cudaGetLastError(); }
