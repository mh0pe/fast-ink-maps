// Reader V5's depth choices of the lower levels for Ampere cards (A100: sm_80), called as the B300's steps (begin.cu); only the weight tables lie differently.
//   lookmid: the depth convolution over the D layers of a place, averages only (levels with 8 layers x 48 channels, kind 1, and 4 x 96, kind 2)
//   choosemid: the same convolution again, averaged and bent -> 4 heads -> softmax over the layers -> each head mixes a quarter of the channels, and the largest value of every channel; both rounded to 16 bits -> 1x1 convolution; averages, and the depth's mean and spread for each head
//   choosey: the same for 2 layers x 256 channels, from the depth convolution's answers
// A warp takes 16 places with all their layers straight from the card's memory into its registers and never waits for another warp; the weights lie in shared memory. What a load brings (16 bytes of a place) is dealt out among the four lanes of a row as matrix instructions want their numbers
// Averages: 32-bit float sums over 16 places, then whole numbers, so a square gives the same whatever stands beside it.
#include "ampere_b.h"
static int ce2(size_t a,size_t b){ return (int)((a+b-1)/b); }
struct Low{ int B,HW,G,items,parts; };                                          // B squares of HW places; G groups of the averages handed on; items: 16 places each
struct Shift3{ float v[192]; };                                                 // layers x channels, comes with the call
static const float KS=-1.44269504f;                                             // SiLU of y with x = KS y: x/(KS + KS 2^x)
#ifndef SH_
#define SH_ 2
#endif
// bends n numbers in place that are KS y already; SH_ of them share a 1/x
template<int N> DEV void bends(float*x){
  UNROLL
  for(int k=0;k<N;k+=SH_){ const float a=__fmaf_rn(KS,two(x[k]),KS); if(SH_==1) x[k]*=over1(a); else { const float b=__fmaf_rn(KS,two(x[k+1]),KS),o=over1(a*b); x[k]*=o*b; x[k+1]*=o*a; } } }
DEV float over8(float f){ f+=__shfl_xor_sync(0xffffffffu,f,4); f+=__shfl_xor_sync(0xffffffffu,f,8); return f+__shfl_xor_sync(0xffffffffu,f,16); }         // the numbers of 8 lanes that belong to the same channel, added up
template<int KIND> struct Kind{ static const int D=KIND==1?8:4,C=KIND==1?48:96,M=C/2,K=C/16,KC=C/8,V=M/8,GV=KIND==1?1:2,NG=V/GV,WG=KIND==1?5:18,PH=KC;       // K: pieces of 16 channels, V: of 8 answers; answers come GV pieces at a time, NG times; WG: grids of weights each time; PH: pairs of channels a head
  static const int W=0,ZB=NG*WG*512,TOT=ZB+192*4,LOOK=TOT+2*M*TOT6,HD=ZB,AB=HD+4*M*4,PS=AB+2*(D+1)*M*4,Q=PS+8*16*D*16,TOT2=Q+2*K*K*512,ALL=TOT2+2*C*TOT6; };
// all layers of 16 places: x[layer][piece of 16 channels] = what the matrix instruction wants (rows r and r+8, numbers 2g and 2g+1, then 8 further)
template<class K> DEV void take(U4 (*x)[K::K][4],const uint4*at,int HW,int r,int g,bool g1,bool g2){ static const int L=K::KC/2; uint4 q[K::D*L];
  UNROLL
  for(int z=0;z<K::D;++z)
    UNROLL
    for(int j=0;j<L;++j){ const int up=K::KC==6?(j==2?g>>1:j):j&1,pc=K::KC==6?(j==2?4+(g&1):g):(j>>1)*4+g; q[z*L+j]=at[((size_t)z*HW+r+8*up)*K::KC+pc]; }
  UNROLL
  for(int z=0;z<K::D;++z){ U4 d[L][4];
    UNROLL
    for(int j=0;j<L;++j){ const uint4 v=q[z*L+j]; d[j][0]=v.x; d[j][1]=v.y; d[j][2]=v.z; d[j][3]=v.w; swap4(d[j],g1,g2); }
    if(K::KC==6)
      UNROLL
      for(int e=0;e<4;++e){ x[z][0][e]=d[e&1][e>>1]; x[z][1][e]=d[e&1][2+(e>>1)]; x[z][2][e]=d[2][(e&1)*2+(e>>1)]; }
    else
      UNROLL
      for(int j=0;j<L;j+=2)
        UNROLL
        for(int e=0;e<4;++e){ x[z][j][e]=d[j+(e&1)][e>>1]; x[z][j+1][e]=d[j+(e&1)][2+(e>>1)]; } } }
// the depth convolution for GV pieces of 8 answers: d[z*GV+v] += x of the layers z-1, z, z+1
template<class T,class K> DEV void deep_(float (*d)[4],const U4 (*x)[K::K][4],U4 at){ U4 b[4];
  UNROLL
  for(int h=0;h<3*K::K;++h){ const int p=h/3,k=h%3; if(K::GV==2) grid4(b,at+h*512); else if(h%2==0) grid4(b,at+h/2*512);
    UNROLL
    for(int z=0;z<K::D;++z){ const int y=z+k-1; if(y>=0&&y<K::D){ if(K::GV==2){ mma<T>(d[2*z],x[y][p],b); mma<T>(d[2*z+1],x[y][p],b+2); } else mma<T>(d[z],x[y][p],b+(h&1)*2); } } } }
template<class T,int KIND> __global__ void __launch_bounds__(256,1) look_(Low l,const uint4*__restrict__ X,const uint4*__restrict__ W,Shift3 zb,I8*__restrict__ P,int*over){
  typedef Kind<KIND> K; SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,g=i%4,r=i/4,rs=l.HW/16,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),s0=i0/rs; const bool g1=g&1,g2=g&2; const U4 S=where(shm); T0_
  for(int k=t;k<K::NG*K::WG*32;k+=256) sh_put(S+K::W+k*16,W[k]);
  if(t<192) put_4(S+K::ZB+t*4,__float_as_uint(zb.v[t]));
  for(int k=t;k<2*K::M*TOT6/4;k+=256) put_4(S+K::TOT+k*4,0);
  __syncthreads();
  ONCE
  for(int n=i0+w;n<i1;n+=8){ const int s=n/rs,p0=n%rs*16; T_(0) U4 x[K::D][K::K][4]; take<K>(x,X+((size_t)s*K::D*l.HW+p0)*K::KC,l.HW,r,g,g1,g2); T_(1)
    ONCE
    for(int j=0;j<K::NG;++j){ float d[K::D*K::GV][4],m[K::GV][2],q[K::GV][2];
      UNROLL
      for(int z=0;z<K::D;++z)
        UNROLL
        for(int v=0;v<K::GV;++v){ const uint2 b=sh_2(S+K::ZB+(z*K::M+(j*K::GV+v)*8+2*g)*4); d[z*K::GV+v][0]=d[z*K::GV+v][2]=__uint_as_float(b.x); d[z*K::GV+v][1]=d[z*K::GV+v][3]=__uint_as_float(b.y); }
      deep_<T,K>(d,x,S+K::W+j*K::WG*512+i*16);
      UNROLL
      for(int v=0;v<K::GV;++v)
        UNROLL
        for(int e=0;e<2;++e){ float a=0,c=0;
          UNROLL
          for(int z=0;z<K::D;++z){ const float y=d[z*K::GV+v][e],u=d[z*K::GV+v][e+2]; a+=y; a+=u; c=__fmaf_rn(y,y,c); c=__fmaf_rn(u,u,c); }
          m[v][e]=over8(a); q[v][e]=over8(c); if(i<4) pour(S+K::TOT+(U4)((s-s0)*K::M+(j*K::GV+v)*8+2*g+e)*TOT6,m[v][e],q[v][e],over+s); } } T_(2) }
  __syncthreads(); const int s1=(i1-1)/rs; if(i1>i0) for(int c=t;c<(s1-s0+1)*K::M;c+=256) drain(S+K::TOT+c*TOT6,P+((size_t)(s0+c/K::M)*l.G+c%K::M/(K::M/l.G))*3); }
// the last 1x1 convolution's answers of 16 places (N8 pieces of 8 channels in c): written, and their averages
template<class T,int N8> DEV void give(const float (*c)[4],uint4*to,int KY,int i,U4 tot,int*over){ const int g=i%4,r=i/4; const bool g1=g&1,g2=g&2;
  UNROLL
  for(int v=0;v<N8;v+=2){ U4 d[4];
    UNROLL
    for(int e=0;e<4;++e){ const int z=v+(e&1); d[e]=pack<T>(c[z][e&2],c[z][(e&2)+1]); }
    swap4(d,g1,g2); to[(r+8*(g>>1))*KY+v+(g&1)]=make_uint4(d[0],d[1],d[2],d[3]); }
  UNROLL
  for(int v=0;v<N8;++v)
    UNROLL
    for(int e=0;e<2;++e){ const float a=over8(c[v][e]+c[v][e+2]),b=over8(__fmaf_rn(c[v][e],c[v][e],c[v][e+2]*c[v][e+2])); if(i<4) pour(tot+(U4)(8*v+2*g+e)*TOT6,a,b,over); } }
template<class T,int KIND> __global__ void __launch_bounds__(256,1) choose_(Low l,Norm o,const uint4*__restrict__ X,const uint4*__restrict__ W,Shift3 zb,const I8*__restrict__ Pn,const float*__restrict__ H,const uint4*__restrict__ Q,I8*__restrict__ P,uint4*__restrict__ Y,float2*__restrict__ F,int*over){
  typedef Kind<KIND> K; static const int D=K::D; SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,g=i%4,r=i/4,rs=l.HW/16,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),s0=i0/rs,s1=(i1-1)/rs; if(i1<=i0) return; const bool g1=g&1,g2=g&2; const U4 S=where(shm); T0_
  for(int k=t;k<K::NG*K::WG*32;k+=256) sh_put(S+K::W+k*16,W[k]);
  for(int k=t;k<2*K::K*K::K*32;k+=256) sh_put(S+K::Q+k*16,Q[k]);
  if(t<4*K::M) put_4(S+K::HD+t*4,__float_as_uint(H[t]));
  for(int k=t;k<2*K::C*TOT6/4;k+=256) put_4(S+K::TOT2+k*4,0);
  for(int k=t;k<(s1-s0+1)*K::M;k+=256){ const int c=k%K::M,q=k/K::M; float rr,mm; finish(Pn+((size_t)(s0+q)*o.G+c/(K::M/o.G))*3,o.N,o.cv,o.cm,o.eps,rr,mm); const float a=rr*o.g[c]; const U4 at=S+K::AB+(q*(D+1)*K::M+c)*4; put_4(at,__float_as_uint(a*KS)); for(int z=0;z<D;++z) put_4(at+(z+1)*K::M*4,__float_as_uint(__fmaf_rn(a,zb.v[z*K::M+c]-mm,o.b[c])*KS)); }
  __syncthreads();
  ONCE
  for(int n=i0+w;n<i1;n+=8){ const int s=n/rs,p0=n%rs*16; T_(0) U4 x[D][K::K][4]; take<K>(x,X+((size_t)s*D*l.HW+p0)*K::KC,l.HW,r,g,g1,g2); T_(1) float L[D/2][4];         // for two layers: columns 0..3 the heads of the even one, 4..7 of the odd one
    UNROLL
    for(int z=0;z<D/2;++z) L[z][0]=L[z][1]=L[z][2]=L[z][3]=0;
    ONCE
    for(int j=0;j<K::NG;++j){ float d[D*K::GV][4];
      UNROLL
      for(int z=0;z<D*K::GV;++z) d[z][0]=d[z][1]=d[z][2]=d[z][3]=0;
      deep_<T,K>(d,x,S+K::W+j*K::WG*512+i*16);
      UNROLL
      for(int v=0;v<K::GV;++v){ const int c=(j*K::GV+v)*8+2*g; const U4 at=S+K::AB+((s-s0)*(D+1)*K::M+c)*4; const uint2 a=sh_2(at),h=sh_2(S+K::HD+((r&3)*K::M+c)*4);
        UNROLL
        for(int z=0;z<D;++z){ const uint2 b=sh_2(at+(z+1)*K::M*4); float*const y=d[z*K::GV+v];
          UNROLL
          for(int e=0;e<4;++e) y[e]=__fmaf_rn(__uint_as_float(e&1?a.y:a.x),y[e],__uint_as_float(e&1?b.y:b.x));
          bends<4>(y);
          UNROLL
          for(int e=0;e<4;++e) y[e]=__uint_as_float(__float_as_uint(y[e])+0x1000u);                                    // the unit cuts after 11 digits: rounded to the nearest that way
          const bool my=(r>=4)==(z&1); const float hh[2]={my?__uint_as_float(h.x):0.f,my?__uint_as_float(h.y):0.f}; mma_t(L[z/2],y,hh); } } } T_(2)
    float ps[D][2][4]; { const float dz=2.f/(D-1),tz=(g>>1)*dz-1.f; float top[4],a[4],b[4],c[4];              // softmax over the layers; this lane has the layers of one kind, lane g^2 the others
      UNROLL
      for(int e=0;e<4;++e){ float q=L[0][e];
        UNROLL
        for(int z=1;z<D/2;++z) q=fmaxf(q,L[z][e]);
        top[e]=fmaxf(q,__shfl_xor_sync(0xffffffffu,q,2)); a[e]=b[e]=c[e]=0;
        UNROLL
        for(int z=0;z<D/2;++z){ L[z][e]=two((L[z][e]-top[e])*1.44269504f); a[e]+=L[z][e]; b[e]=__fmaf_rn(L[z][e],tz+2*z*dz,b[e]); }
        a[e]+=__shfl_xor_sync(0xffffffffu,a[e],2); b[e]+=__shfl_xor_sync(0xffffffffu,b[e],2); const float o1=over1(a[e]),me=b[e]*o1;
        UNROLL
        for(int z=0;z<D/2;++z){ L[z][e]*=o1; const float u=tz+2*z*dz-me; c[e]=__fmaf_rn(L[z][e]*u,u,c[e]); }
        c[e]+=__shfl_xor_sync(0xffffffffu,c[e],2); b[e]=me; }
      float2*const f=F+((size_t)s*l.HW+p0+r)*4+(g&3)/2*2+(g&1); f[0]=g2?make_float2(c[0],c[1]):make_float2(b[0],b[1]); f[8*4]=g2?make_float2(c[2],c[3]):make_float2(b[2],b[3]);
      const U4 my=S+K::PS+w*16*D*16;                                            // everybody's shares for the lanes of a row: [16 places][layers][4 heads], a warp's own piece of shared memory
      UNROLL
      for(int z=0;z<D/2;++z)
        UNROLL
        for(int e=0;e<2;++e) put_8(my+((r+8*e)*D+2*z+(g>>1))*16+(g&1)*8,L[z][2*e],L[z][2*e+1]);
      __syncwarp();
      UNROLL
      for(int z=0;z<D;++z)
        UNROLL
        for(int e=0;e<2;++e){ const uint4 v=sh_get(my+((r+8*e)*D+z)*16); ps[z][e][0]=__uint_as_float(v.x); ps[z][e][1]=__uint_as_float(v.y); ps[z][e][2]=__uint_as_float(v.z); ps[z][e][3]=__uint_as_float(v.w); }
      __syncwarp(); }
    U4 in[2*K::K][4]; T_(3)                                                     // the last product's numbers: the mixtures, then the largest values
    UNROLL
    for(int k=0;k<K::K;++k)
      UNROLL
      for(int e=0;e<4;++e){ const int q=4*(2*k+(e>>1)),h0=q/K::PH,h1=(q+3)/K::PH; float u=0,v=0; U4 most=x[0][k][e];               // two channels a lane; a head has PH pairs of them, so in some pieces two lanes belong to one head and two to the next
        UNROLL
        for(int z=0;z<D;++z){ const float pz=h0==h1||g<2?ps[z][e&1][h0]:ps[z][e&1][h1]; u=__fmaf_rn(pz,lo<T>(x[z][k][e]),u); v=__fmaf_rn(pz,hi<T>(x[z][k][e]),v); if(z) most=max2<T>(most,x[z][k][e]); }
        in[k][e]=pack<T>(u,v); in[K::K+k][e]=most; }
    float c[K::KC][4];
    UNROLL
    for(int v=0;v<K::KC;++v) c[v][0]=c[v][1]=c[v][2]=c[v][3]=0;
    UNROLL
    for(int k=0;k<2*K::K;++k)
      UNROLL
      for(int v=0;v<K::K;++v){ U4 b[4]; grid4(b,S+K::Q+(k*K::K+v)*512+i*16); mma<T>(c[2*v],in[k],b); mma<T>(c[2*v+1],in[k],b+2); }
    give<T,K::KC>(c,Y+((size_t)s*l.HW+p0)*K::KC,K::KC,i,S+K::TOT2+(U4)(s-s0)*K::C*TOT6,over+s); T_(4) }
  __syncthreads(); for(int c=t;c<(s1-s0+1)*K::C;c+=256) drain(S+K::TOT2+c*TOT6,P+((size_t)(s0+c/K::C)*l.G+c%K::C/(K::C/l.G))*3); }
// ---- 2 layers x 256 channels. N: the depth convolution's answers, 128 channels for each layer side by side; X: the same with 256. Half of the last convolution's weights fill the shared memory, so a block makes half of the answers (and works the choice out itself)
static const int LQ=0,LH=32*8*512,LAB=LH+4*128*4,LTOT=LAB+2*3*128*4,LALL=LTOT+2*128*TOT6;
template<class T> __global__ void __launch_bounds__(256,1) last_(Low l,Norm o,const uint4*__restrict__ N,const uint4*__restrict__ X,const float*__restrict__ zb,const I8*__restrict__ Pn,const float*__restrict__ H,const uint4*__restrict__ Q,I8*__restrict__ P,uint4*__restrict__ Y,float2*__restrict__ F,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,g=i%4,r=i/4,rs=l.HW/16,nb=gridDim.x/2,part=blockIdx.x/nb,b0=blockIdx.x%nb,i0=(int)((I8)b0*l.items/nb),i1=(int)((I8)(b0+1)*l.items/nb),s0=i0/rs,s1=(i1-1)/rs; if(i1<=i0) return; const bool g1=g&1,g2=g&2; const U4 S=where(shm); T0_
  for(int k=t;k<32*8*32;k+=256) sh_put(S+LQ+k*16,Q[part*32*8*32+k]);
  for(int k=t;k<128;k+=256) sh_put(S+LH+k*16,((const uint4*)H)[k]);
  for(int k=t;k<2*128*TOT6/4;k+=256) put_4(S+LTOT+k*4,0);
  for(int k=t;k<(s1-s0+1)*128;k+=256){ const int c=k%128,q=k/128; float rr,mm; finish(Pn+((size_t)(s0+q)*o.G+c/(128/o.G))*3,o.N,o.cv,o.cm,o.eps,rr,mm); const float a=rr*o.g[c]; const U4 at=S+LAB+(q*3*128+c)*4; put_4(at,__float_as_uint(a*KS)); for(int z=0;z<2;++z) put_4(at+(z+1)*128*4,__float_as_uint(__fmaf_rn(a,zb[z*128+c]-mm,o.b[c])*KS)); }
  __syncthreads();
  ONCE
  for(int n=i0+w;n<i1;n+=8){ const int s=n/rs,p0=n%rs*16; const uint4*const n0=N+((size_t)s*l.HW+p0+r)*32+g,*const x0=X+((size_t)s*l.HW+p0+r)*64+g; T_(0) uint4 q[16],xn[4]; float L[4]={0,0,0,0};
    UNROLL
    for(int k=0;k<16;++k) q[k]=n0[(k&1)*8*32+(k>>1)*4];                          // [layer][32 channels][place r or r+8]
    UNROLL
    for(int k=0;k<4;++k) xn[k]=x0[(k&1)*8*64+(k>>1)*32];
    T_(1)
    UNROLL
    for(int j=0;j<4;++j){ U4 d[4][4];
      UNROLL
      for(int k=0;k<4;++k){ const uint4 v=q[(k>>1)*8+j*2+(k&1)]; d[k][0]=v.x; d[k][1]=v.y; d[k][2]=v.z; d[k][3]=v.w; swap4(d[k],g1,g2); }
      UNROLL
      for(int e=0;e<4;++e){ const int c=(4*j+e)*8+2*g; const U4 at=S+LAB+((s-s0)*3*128+c)*4; const uint2 a=sh_2(at),h=sh_2(S+LH+((r&3)*128+c)*4);
        UNROLL
        for(int z=0;z<2;++z){ const uint2 b=sh_2(at+(z+1)*128*4); const float a0=__uint_as_float(a.x),a1=__uint_as_float(a.y),b0_=__uint_as_float(b.x),b1=__uint_as_float(b.y); const U4 u=d[2*z][e],v=d[2*z+1][e]; float y[4]={__fmaf_rn(a0,lo<T>(u),b0_),__fmaf_rn(a1,hi<T>(u),b1),__fmaf_rn(a0,lo<T>(v),b0_),__fmaf_rn(a1,hi<T>(v),b1)};
          bends<4>(y);
          UNROLL
          for(int f=0;f<4;++f) y[f]=__uint_as_float(__float_as_uint(y[f])+0x1000u);
          const bool my=(r>=4)==(z==1); const float hh[2]={my?__uint_as_float(h.x):0.f,my?__uint_as_float(h.y):0.f}; mma_t(L,y,hh); } } }
    float p1[2][4],p2[2][4];                                                    // [place][head]: the shares of layer 0 and layer 1
    { float a[4],b[4];
      UNROLL
      for(int e=0;e<4;++e){ const float o1=__shfl_xor_sync(0xffffffffu,L[e],2),x=(g2?L[e]-o1:o1-L[e])*1.44269504f; a[e]=over1(__fmaf_rn(1.f,two(x),1.f)); b[e]=over1(__fmaf_rn(1.f,two(-x),1.f)); }
      if(part==0){ float2*const f=F+((size_t)s*l.HW+p0+r)*4+(g>>1)*2+(g&1);
        UNROLL
        for(int e=0;e<2;++e){ const float u=a[2*e],v=a[2*e+1],x=b[2*e],y=b[2*e+1]; f[e*32]=g2?make_float2(4*u*x,4*v*y):make_float2(x-u,y-v); } }
      UNROLL
      for(int e=0;e<4;++e){ const float u=__shfl_xor_sync(0xffffffffu,a[e],1),v=__shfl_xor_sync(0xffffffffu,b[e],1); p1[e>>1][e&1]=g1?u:a[e]; p1[e>>1][2+(e&1)]=g1?a[e]:u; p2[e>>1][e&1]=g1?v:b[e]; p2[e>>1][2+(e&1)]=g1?b[e]:v; } }
    T_(2) float c[16][4];
    UNROLL
    for(int v=0;v<16;++v) c[v][0]=c[v][1]=c[v][2]=c[v][3]=0;
    ONCE
    for(int j=0;j<8;++j){ U4 d[4][4],in[4][4];                                  // 32 channels at a time, half a head; the head's shares stand at place 0 and move up after every second time
      UNROLL
      for(int k=0;k<4;++k){ d[k][0]=xn[k].x; d[k][1]=xn[k].y; d[k][2]=xn[k].z; d[k][3]=xn[k].w; if(j<7) xn[k]=x0[(k&1)*8*64+(k>>1)*32+4*(j+1)]; }
      UNROLL
      for(int k=0;k<4;++k) swap4(d[k],g1,g2);
      UNROLL
      for(int e=0;e<4;++e)
        UNROLL
        for(int f=0;f<2;++f){ const U4 u=d[f][e],v=d[2+f][e]; const float a=p1[f][0],b=p2[f][0]; in[e>>1][(e&1)*2+f]=pack<T>(__fmaf_rn(a,lo<T>(u),b*lo<T>(v)),__fmaf_rn(a,hi<T>(u),b*hi<T>(v))); in[2+(e>>1)][(e&1)*2+f]=max2<T>(u,v); }
      if(j&1)
        UNROLL
        for(int f=0;f<2;++f)
          UNROLL
          for(int h=0;h<3;++h) p1[f][h]=p1[f][h+1],p2[f][h]=p2[f][h+1];
      UNROLL
      for(int k=0;k<4;++k)
        UNROLL
        for(int v=0;v<8;++v){ U4 b[4]; grid4(b,S+LQ+(((k>>1)*16+2*j+(k&1))*8+v)*512+i*16); mma<T>(c[2*v],in[k],b); mma<T>(c[2*v+1],in[k],b+2); } }
    give<T,16>(c,Y+((size_t)s*l.HW+p0)*32+part*16,32,i,S+LTOT+(U4)(s-s0)*128*TOT6,over+s); T_(3) }
  __syncthreads(); for(int c=t;c<(s1-s0+1)*128;c+=256) drain(S+LTOT+c*TOT6,P+((size_t)(s0+c/128)*l.G+part*(l.G/2)+c%128/(256/l.G))*3); }
// ---- handles, arguments as in begin.cu. W: deep80(), H: the heads as 32-bit floats (4, answers), Q: joined80() of rise80.py; zb of lookmid and choosemid in the host's memory. A block never holds more than two squares. -1: not a shape these steps can do. Without stream and arrays: 80, the number of these layouts
static int blocks(int B,int items){ return min(max(units(),B),items); }
static Shift3 shift3(const float*z){ Shift3 s; for(int k=0;k<192;++k) s.v[k]=z[k]; return s; }
extern "C" int lookmid(ST q,int half,int kind,int B,int HW,const void*X,const void*W,const float*zb,I8*P,int*over){ if(!q&&!X) return 80; if((kind!=1&&kind!=2)||HW%16) return -1; const Low l={B,HW,kind==1?12:16,B*(HW/16),1};
#define LOOK(T) (kind==1?look_<T,1>:look_<T,2>)
  return launch(half?LOOK(HF):LOOK(BF),blocks(B,l.items),256,kind==1?Kind<1>::LOOK:Kind<2>::LOOK,q,l,(const uint4*)X,(const uint4*)W,shift3(zb),P,over); }
extern "C" int choosemid(ST q,int half,int kind,int B,int HW,float eps,const void*X,const void*W,const float*zb,const I8*Pn,const float*gn,const float*bn,const void*H,const void*Q,I8*P,void*Y,float*F,int*over){ if((kind!=1&&kind!=2)||HW%16) return -1; const Low l={B,HW,16,B*(HW/16),1}; const int D=kind==1?8:4,M=192/D;
#define CHOOSE(T) (kind==1?choose_<T,1>:choose_<T,2>)
  return launch(half?CHOOSE(HF):CHOOSE(BF),blocks(B,l.items),256,kind==1?Kind<1>::ALL:Kind<2>::ALL,q,l,norm_(kind==1?12:16,(I8)HW*D,M,eps,gn,bn),(const uint4*)X,(const uint4*)W,shift3(zb),Pn,(const float*)H,(const uint4*)Q,P,(uint4*)Y,(float2*)F,over); }
extern "C" int choosey(ST q,int half,int kind,int B,int HW,int m,int imgs,int W0,const void*N,const void*X,const void*,const I8*,int G,float eps,const float*,const float*,const void*,const float*zb,const I8*Pn,int Gn,const float*gn,const float*bn,const void*H,const float*,const void*Q,I8*P,void*Y,float*F,int*over){ if(!q&&!X) return 80; if(kind!=3||!N||m!=2||imgs!=1||128%Gn||HW%16) return -1; const Low l={B,HW,16,B*(HW/16),2};
  return launch(half?last_<HF>:last_<BF>,2*min(max(ce2(units(),2),B),l.items),256,LALL,q,l,norm_(Gn,(I8)HW*2,128,eps,gn,bn),(const uint4*)N,(const uint4*)X,zb,Pn,(const float*)H,(const uint4*)Q,P,(uint4*)Y,(float2*)F,over); }
