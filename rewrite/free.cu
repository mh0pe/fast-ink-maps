// Reader V5 and Reader V3, rewritten: numbers lie channels-last from start to end, averages and spreads are whole-number sums (any order of adding gives the same), and joined to the steps before and after.
// B squares, D places (depth x height x width), C channels, C a multiple of 4. T: BF (bfloat16) or HF (float16).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#define DEV static __device__ __forceinline__
struct BF{uint16_t v;}; struct HF{uint16_t v;}; struct alignas(8) Q{uint16_t v[4];};
DEV float rd(BF a){ return __uint_as_float((unsigned)a.v<<16); }
DEV float rd(HF a){ __half h; __half_raw r; r.x=a.v; h=__half(r); return __half2float(h); }
DEV void wr(BF&o,float f){ if(f!=f){o.v=0x7FC0;return;} unsigned u=__float_as_uint(f); o.v=(uint16_t)((u+(((u>>16)&1)+0x7FFF))>>16); }
DEV void wr(HF&o,float f){ __half_raw r=__float2half_rn(f); o.v=r.x; }
template<class T> DEV float rnd(float f){ T t; wr(t,f); return rd(t); }
template<class T> struct V4{ T v[4]; };
template<class T> DEV void rd4(const T*__restrict__ p,float*x){ ushort4 q=*(const ushort4*)p; T t; t.v=q.x; x[0]=rd(t); t.v=q.y; x[1]=rd(t); t.v=q.z; x[2]=rd(t); t.v=q.w; x[3]=rd(t); }
template<class T> DEV void wr4(T*__restrict__ p,const float*x){ T a,b,c,d; wr(a,x[0]); wr(b,x[1]); wr(c,x[2]); wr(d,x[3]); *(ushort4*)p=make_ushort4(a.v,b.v,c.v,d.v); }
// e^x from additions and multiplications only, so that every card (and a processor) gives the same bits
DEV float ex(float x){ x=fminf(fmaxf(x,-87.f),88.f); float n=rintf(__fmul_rn(x,1.44269504f)); float r=__fmaf_rn(n,-0.693145752f,x); r=__fmaf_rn(n,-1.42860677e-6f,r);
  float p=1.98412698e-4f; p=__fmaf_rn(p,r,1.38888889e-3f); p=__fmaf_rn(p,r,8.33333333e-3f); p=__fmaf_rn(p,r,4.16666667e-2f); p=__fmaf_rn(p,r,1.66666667e-1f); p=__fmaf_rn(p,r,.5f); p=__fmaf_rn(p,r,1.f); p=__fmaf_rn(p,r,1.f);
  int k=(int)n,h=k/2; return p*__uint_as_float((unsigned)(127+h)<<23)*__uint_as_float((unsigned)(127+k-h)<<23); }
// SiLU: the card's own quick e^x and division (good to about 1 part in 4 million, 30,000 times finer than the 16-bit answer). With SAME_EVERYWHERE the slower way, whose bits any card or processor repeats
#ifdef SAME_EVERYWHERE
DEV float silu(float y){ return y/(1.f+ex(-y)); }
#else
DEV float silu(float y){ return __fdividef(y,1.f+__expf(-y)); }
#endif
template<int ACT> DEV float bend(float y){ if(ACT==1) return silu(y); if(ACT==2) return y>0.f?y:y*.01f; return y; }     // 1 SiLU, 2 LeakyReLU
// ---- averages: x is taken as the whole number q nearest to x*2^16 (exact for every bfloat16 number from 0.002 up). |x|<8192, so |q|<2^29: one thread adds at most 32 squares, below 2^63 together;
// after that they are added in two halves, q^2 = high*2^32 + low, so that N<=2^22 of them never overflow 64 bits. A larger number (or not a number) is counted in `over`, and the caller draws that square the old way
DEV int whole(float x,float up){ return __float2int_rn(x*up); }
DEV bool full(float x){ return !(fabsf(x)<8192.f); }
typedef long long I8; typedef unsigned long long U8;
#define SQ(w,q) q+=(U8)((I8)(w)*(w));
static const int TH=256;
// BI: numbers still to be added to x: 0 none, 1 one for each channel (a convolution's shift), 2 one for each depth and channel (what the two depth channels bring)
template<class T,bool ADD,int BI> __global__ void part(unsigned D,unsigned C,unsigned HW,int nb,int J,float up,const T*__restrict__ X,const T*__restrict__ R,T*__restrict__ S,const float*__restrict__ bp,I8*__restrict__ P,int*over){
  unsigned K=C/4,rows=TH/K,t=threadIdx.x,s=blockIdx.x/nb,b=blockIdx.x%nb; __shared__ I8 sh[TH*8]; I8 m[4]={0,0,0,0}; U8 q[4]={0,0,0,0}; bool big=false; if(t<rows*K){ unsigned c=t%K,r=t/K; size_t v=(size_t)b*rows*J+r; float4 e=make_float4(0,0,0,0); if(BI==1) e=((const float4*)bp)[c];
    for(int j=0;j<J&&v<D;++j,v+=rows){ size_t i=((size_t)s*D+v)*C+c*4; float x[4]; rd4(X+i,x); if(BI==2) e=((const float4*)bp)[(v/HW)*K+c]; if(BI){ x[0]+=e.x; x[1]+=e.y; x[2]+=e.z; x[3]+=e.w; } if(ADD){ float y[4]; rd4(R+i,y);
        #pragma unroll
        for(int k=0;k<4;++k) x[k]=rnd<T>(x[k]+y[k]);
        wr4(S+i,x); }
      #pragma unroll
      for(int k=0;k<4;++k){ int w=whole(x[k],up); big|=full(x[k]); m[k]+=w; SQ(w,q[k]) } }
    #pragma unroll
    for(int k=0;k<4;++k){ sh[t*8+k]=m[k]; sh[t*8+4+k]=(I8)q[k]; } }
  if(big) atomicAdd(over,1);
  __syncthreads(); if(t<K){
    #pragma unroll
    for(int k=0;k<4;++k){ I8 a=0,l=0,h=0; for(unsigned r=0;r<rows;++r){ a+=sh[(r*K+t)*8+k]; U8 z=(U8)sh[(r*K+t)*8+4+k]; l+=(unsigned)z; h+=(I8)(z>>32); } I8*o=P+(size_t)blockIdx.x*3*C; o[t*4+k]=a; o[C+t*4+k]=l; o[2*C+t*4+k]=h; } } }
// one block for each group of each square: spread = (N*sum(q^2) - sum(q)^2)/N^2, worked out in 128 bits, so without any rounding up to that point
__global__ void group(int nb,int C,int G,I8 N,double down,float eps,const I8*__restrict__ P,const float*__restrict__ g,const float*__restrict__ b,const float*__restrict__ cb,float*__restrict__ A){
  int s=blockIdx.x/G,u=blockIdx.x%G,n=C/G,t=threadIdx.x; __shared__ I8 sh[3*128]; I8 m=0,l=0,h=0; for(int i=t;i<nb*n;i+=128){ const I8*p=P+((size_t)s*nb+i/n)*3*C+u*n+i%n; m+=p[0]; l+=p[C]; h+=p[2*C]; } sh[t]=m; sh[128+t]=l; sh[256+t]=h; __syncthreads();
  if(t==0){ for(int i=1;i<128;++i){ m+=sh[i]; l+=sh[128+i]; h+=sh[256+i]; } __int128 q=((__int128)h<<32)+l,v=(__int128)N*q-(__int128)m*m; double var=(double)v/((double)N*(double)N)*down*down,mean=(double)m/(double)N*down; double r=1./sqrt(var+(double)eps);
    for(int k=0;k<n;++k){ int c=u*n+k; float a=(float)(r*(double)g[c]); A[(size_t)s*2*C+c]=a; A[(size_t)s*2*C+C+c]=(float)((double)b[c]+r*(double)g[c]*((cb?(double)cb[c]:0.)-mean)); } } }
// y = bend(a*x+b [+r])
template<class T,int ACT,bool RES> __global__ void turn(unsigned D,unsigned C,size_t n4,const T*__restrict__ X,const T*__restrict__ R,const float*__restrict__ A,T*__restrict__ Y){
  size_t i=(size_t)blockIdx.x*2048+threadIdx.x,e=(size_t)(blockIdx.x+1)*2048; if(e>n4) e=n4; unsigned K=C/4; for(;i<e;i+=256){ unsigned c=(unsigned)(i%K)*4,s=(unsigned)(i/K/D); const float*a=A+(size_t)s*2*C+c; float4 p=*(const float4*)a,q=*(const float4*)(a+C); float x[4]; rd4(X+i*4,x); float A4[4]={p.x,p.y,p.z,p.w},B4[4]={q.x,q.y,q.z,q.w},z[4]; if(RES) rd4(R+i*4,z);
    #pragma unroll
    for(int k=0;k<4;++k){ x[k]=__fmaf_rn(A4[k],x[k],B4[k]); if(RES) x[k]+=z[k]; x[k]=bend<ACT>(x[k]); }
    wr4(Y+i*4,x); } }
// ---- a convolution of one input channel into 16, with its averages in the same go. One thread follows one output channel along one row; every number read goes at once to all the outputs it belongs to
template<class T,int KD,int KH,int KW,int SH> __global__ void first(int DD,int H,int W,int ny,int nx,float up,const T*__restrict__ X,const float*__restrict__ w,T*__restrict__ Y,I8*__restrict__ P,int*over){        // w: tap x 16
  static const int RY=16,RX=32,IY=(RY-1)*SH+KH,IX=(RX-1)*SH+KW,PL=KD*KH; __shared__ float xs[KD*IY*IX]; __shared__ I8 sh[512]; const int t=threadIdx.x,o=t%16,r=t/16,nb=DD*ny*nx; int s=blockIdx.x/nb,b=blockIdx.x%nb,bx=b%nx,by=b/nx%ny,d=b/(nx*ny),h2=(H+SH-1)/SH,w2=(W+SH-1)/SH;
  for(int i=t;i<KD*IY*IX;i+=256){ int z=d+i/(IY*IX)-KD/2,y=by*RY*SH+i/IX%IY-KH/2,x=bx*RX*SH+i%IX-KW/2; xs[i]=z>=0&&z<DD&&y>=0&&y<H&&x>=0&&x<W?rd(X[(((size_t)s*DD+z)*H+y)*W+x]):0.f; }
  float g[KW][PL];
  #pragma unroll
  for(int j=0;j<PL;++j)
    #pragma unroll
    for(int l=0;l<KW;++l) g[l][j]=w[(j*KW+l)*16+o];
  __syncthreads(); I8 m=0; U8 q=0; bool big=false; const int y=by*RY+r; T*Yo=Y+(((size_t)s*DD+d)*h2+y)*w2*16+o; const float*xr=xs+r*SH*IX; float a2=0,a1=0,a0=0;
  #define COL(l) { const float*z_=xr+(l);
  #define VAL(j) z_[((j)/KH*IY+(j)%KH)*IX]
  #define EMIT(c,v) { int x2=bx*RX+(c); if(y<h2&&x2<w2){ T e_; wr(e_,v); Yo[(size_t)x2*16]=e_; float f_=rd(e_); int z2=whole(f_,up); big|=full(f_); m+=z2; SQ(z2,q) } }
  if(SH==1) for(int l=0;l<IX;++l){ COL(l) a0=0;
      #pragma unroll
      for(int j=0;j<PL;++j){ float v=VAL(j); a2=__fmaf_rn(v,g[2][j],a2); a1=__fmaf_rn(v,g[1][j],a1); a0=__fmaf_rn(v,g[0][j],a0); } }
    if(l>=2) EMIT(l-2,a2) a2=a1; a1=a0; }
  else for(int e=0;2*e<IX;++e){ COL(2*e) a0=0;
      #pragma unroll
      for(int j=0;j<PL;++j){ float v=VAL(j); a2=__fmaf_rn(v,g[KW-1][j],a2); a1=__fmaf_rn(v,g[2][j],a1); a0=__fmaf_rn(v,g[0][j],a0); } }
    if(e>=2) EMIT(e-2,a2)
    if(2*e+1<IX) COL(2*e+1)
      #pragma unroll
      for(int j=0;j<PL;++j){ float v=VAL(j); a1=__fmaf_rn(v,g[KW>3?3:0][j],a1); a0=__fmaf_rn(v,g[1][j],a0); } }
    a2=a1; a1=a0; }
  sh[t]=m; sh[256+t]=(I8)q; if(big) atomicAdd(over,1); __syncthreads(); if(t<16){ I8 a=0,l=0,h=0; for(int k=0;k<16;++k){ a+=sh[k*16+t]; U8 z=(U8)sh[256+k*16+t]; l+=(unsigned)z; h+=(I8)(z>>32); } I8*p=P+(size_t)blockIdx.x*48; p[t]=a; p[16+t]=l; p[32+t]=h; } }
// ---- depth pooling after its 3x1x1 convolution: what the depth channels bring (zb), bend of the averages, 1x1x1 convolution to 4 heads, softmax down the column, weighted sum and largest value of x, mean and spread of the depth. One thread, one column, all four heads
template<class T,int DD> __global__ void pick(int HW,int C,int M,size_t n0,const T*__restrict__ N,const float*__restrict__ A,const float*__restrict__ w,const float*__restrict__ wb,const float*__restrict__ zb,const T*__restrict__ X,T*__restrict__ Y,float*__restrict__ F){       // w: 4 x M, F: B x HW x 8; HW a multiple of 256
  __shared__ __align__(16) float aS[256],wS[1024],bS[DD*256]; const int t=threadIdx.x; size_t v=(size_t)blockIdx.x*256+t; int s=(int)(((size_t)blockIdx.x*256)/HW); size_t p=v-(size_t)s*HW; const float*a=A+(size_t)s*2*M; for(int i=t;i<M;i+=256) aS[i]=a[i]; for(int i=t;i<4*M;i+=256) wS[i%M*4+i/M]=w[i]; for(int i=t;i<DD*M;i+=256) bS[i]=__fmaf_rn(a[i%M],zb[i],a[M+i%M]); __syncthreads(); if(v>=n0) return;
  float l[4][DD],top[4]={-1e30f,-1e30f,-1e30f,-1e30f};
  #pragma unroll
  for(int d=0;d<DD;++d){ const T*n=N+(((size_t)s*DD+d)*HW+p)*M; float4 y=*(const float4*)wb; for(int k=0;k<M;k+=4){ float x[4]; rd4(n+k,x); float4 a4=*(const float4*)(aS+k),b4=*(const float4*)(bS+d*M+k); const float A4[4]={a4.x,a4.y,a4.z,a4.w},B4[4]={b4.x,b4.y,b4.z,b4.w};
      #pragma unroll
      for(int u=0;u<4;++u){ float z=rnd<T>(bend<1>(__fmaf_rn(A4[u],x[u],B4[u]))); float4 g=((const float4*)wS)[k+u]; y.x=__fmaf_rn(g.x,z,y.x); y.y=__fmaf_rn(g.y,z,y.y); y.z=__fmaf_rn(g.z,z,y.z); y.w=__fmaf_rn(g.w,z,y.w); } }
    l[0][d]=rnd<T>(y.x); l[1][d]=rnd<T>(y.y); l[2][d]=rnd<T>(y.z); l[3][d]=rnd<T>(y.w);
    #pragma unroll
    for(int h=0;h<4;++h) top[h]=fmaxf(top[h],l[h][d]); }
  #pragma unroll
  for(int h=0;h<4;++h){ float sum=0,m=0,r=0;
    #pragma unroll
    for(int d=0;d<DD;++d){ l[h][d]=ex(l[h][d]-top[h]); sum+=l[h][d]; }
    sum=1.f/sum;
    #pragma unroll
    for(int d=0;d<DD;++d){ l[h][d]*=sum; m=__fmaf_rn(l[h][d],-1.f+2.f*d/(DD-1),m); }
    #pragma unroll
    for(int d=0;d<DD;++d){ float z=-1.f+2.f*d/(DD-1)-m; r=__fmaf_rn(l[h][d]*z,z,r); l[h][d]=rnd<T>(l[h][d]); }
    F[v*8+h]=m; F[v*8+4+h]=r; }
  int c=C/4;
  #pragma unroll
  for(int h=0;h<4;++h) for(int k=0;k<c;k+=4){ float y[4]={0,0,0,0},g[4]={-1e30f,-1e30f,-1e30f,-1e30f};
      #pragma unroll
      for(int d=0;d<DD;++d){ float x[4]; rd4(X+(((size_t)s*DD+d)*HW+p)*C+h*c+k,x);
        #pragma unroll
        for(int u=0;u<4;++u){ y[u]=__fmaf_rn(x[u],l[h][d],y[u]); g[u]=fmaxf(g[u],x[u]); } }
      wr4(Y+v*2*C+h*c+k,y); wr4(Y+v*2*C+C+h*c+k,g); } }
// mean, spread, distance from the mean of the 5x5 neighbours (zeros outside, always over 25), steepness
template<class T> __global__ void shape(int H,int W,size_t n,const float*__restrict__ F,T*__restrict__ Y){
  size_t i=(size_t)blockIdx.x*256+threadIdx.x; if(i>=n) return; size_t v=i/4; int h=i%4; size_t s=v/((size_t)H*W); int p=(int)(v%((size_t)H*W)),y=p/W,x=p%W; const float*f=F+s*H*W*8; float m=f[(size_t)p*8+h],a=0; for(int j=-2;j<3;++j) for(int k=-2;k<3;++k) if(y+j>=0&&y+j<H&&x+k>=0&&x+k<W) a+=f[((size_t)(y+j)*W+x+k)*8+h];
  float dx=x+1<W?f[((size_t)p+1)*8+h]-m:0.f,dy=y+1<H?f[((size_t)p+W)*8+h]-m:0.f; T*o=Y+v*16; wr(o[h],m); wr(o[4+h],f[(size_t)p*8+4+h]); wr(o[8+h],fabsf(m-a/25.f)); wr(o[12+h],__fsqrt_rn(__fmaf_rn(dx,dx,dy*dy)+1e-6f)); }
// twice as large, straight between the four neighbours (3/4 and 1/4), beside the numbers kept from the way down
template<class T> __global__ void wider(int h,int w,int C,int K,size_t n,const T*__restrict__ X,const T*__restrict__ S,T*__restrict__ Y){
  size_t i=(size_t)blockIdx.x*1024+threadIdx.x,e=(size_t)(blockIdx.x+1)*1024; if(e>n) e=n; int Z=(C+K)/4,W=2*w,H=2*h; for(;i<e;i+=256){ int c=(int)(i%Z)*4; size_t v=i/Z; float o[4]; if(c>=C) rd4(S+v*K+(c-C),o); else { size_t s=v/((size_t)H*W); int p=(int)(v%((size_t)H*W)),y=p/W,x=p%W,y0=(y+1)/2-1,x0=(x+1)/2-1,y1=y0+1,x1=x0+1; float fy=(y&1)?.25f:.75f,fx=(x&1)?.25f:.75f; y0=max(y0,0); x0=max(x0,0); y1=min(y1,h-1); x1=min(x1,w-1); if(y==0) fy=0,y1=0; if(x==0) fx=0,x1=0;
      const T*b=X+s*h*w*C+c; float q[4][4]; rd4(b+((size_t)y0*w+x0)*C,q[0]); rd4(b+((size_t)y0*w+x1)*C,q[1]); rd4(b+((size_t)y1*w+x0)*C,q[2]); rd4(b+((size_t)y1*w+x1)*C,q[3]);
      #pragma unroll
      for(int k=0;k<4;++k) o[k]=(1-fy)*((1-fx)*q[0][k]+fx*q[1][k])+fy*((1-fx)*q[2][k]+fx*q[3][k]); }
    wr4(Y+i*4,o); } }
// the layers moved by the focus: straight between two layers, no farther than the outer ones
template<class T> __global__ void focus(int DO,int HW,int DI,size_t n,const float*__restrict__ X,const float*__restrict__ dz,T*__restrict__ Y){
  size_t i=(size_t)blockIdx.x*1024+threadIdx.x,e=(size_t)(blockIdx.x+1)*1024; if(e>n) e=n; for(;i<e;i+=256){ size_t p=i%HW,k=i/HW; int d=(int)(k%DO); size_t s=k/DO; float z=(float)d-.5f*(DO-1)+dz[s*HW+p]+.5f*(DI-1); z=fminf(fmaxf(z,0.f),(float)(DI-1)); int a=(int)z; int b=min(a+1,DI-1); float f=z-a; const float*x=X+s*DI*HW+p; float u=x[(size_t)a*HW],v=x[(size_t)b*HW]; wr(Y[i],__fmaf_rn(f,v,__fmaf_rn(-f,u,u))); } }
// the planar reader's depth: average and bend of the second convolution, one head, softmax over the layers, weighted sum and largest value (16 + 16 channels)
template<class T,int DD> __global__ void flat(int HW,size_t n,const T*__restrict__ N,const float*__restrict__ A,const float*__restrict__ w,float wb,T*__restrict__ Y){
  size_t v=(size_t)blockIdx.x*256+threadIdx.x; if(v>=n) return; size_t s=v/HW,p=v%HW; const float*a=A+s*32; float l[DD],top=-1e30f;
  #pragma unroll
  for(int d=0;d<DD;++d){ const T*q=N+((s*DD+d)*HW+p)*16; float y=wb; for(int k=0;k<16;k+=4){ float x[4]; rd4(q+k,x);
      #pragma unroll
      for(int u=0;u<4;++u) y=__fmaf_rn(w[k+u],rnd<T>(bend<2>(__fmaf_rn(a[k+u],x[u],a[16+k+u]))),y); } l[d]=rnd<T>(y); top=fmaxf(top,l[d]); }
  float sum=0;
  #pragma unroll
  for(int d=0;d<DD;++d){ l[d]=ex(l[d]-top); sum+=l[d]; }
  sum=1.f/sum;
  #pragma unroll
  for(int d=0;d<DD;++d) l[d]=rnd<T>(l[d]*sum);
  for(int k=0;k<16;k+=4){ float y[4]={0,0,0,0},g[4]={-1e30f,-1e30f,-1e30f,-1e30f};
    #pragma unroll
    for(int d=0;d<DD;++d){ float x[4]; rd4(N+((s*DD+d)*HW+p)*16+k,x); float r=l[d];
      #pragma unroll
      for(int u=0;u<4;++u){ float z=rnd<T>(bend<2>(__fmaf_rn(a[k+u],x[u],a[16+k+u]))); y[u]=__fmaf_rn(z,r,y[u]); g[u]=fmaxf(g[u],z); } }
    wr4(Y+v*32+k,y); wr4(Y+v*32+16+k,g); } }
// half as large: the mean of 2x2
template<class T> __global__ void halve(int H,int W,int C,size_t n,const T*__restrict__ X,T*__restrict__ Y){ size_t i=(size_t)blockIdx.x*1024+threadIdx.x,e=(size_t)(blockIdx.x+1)*1024; if(e>n) e=n; int K=C/4,w=W/2,h=H/2; for(;i<e;i+=256){ int c=(int)(i%K)*4; size_t v=i/K,s=v/((size_t)h*w); int p=(int)(v%((size_t)h*w)),y=p/w*2,x=p%w*2; const T*b=X+((s*H+y)*W+x)*C+c; float a[4],q[4];
    rd4(b,a); rd4(b+C,q); for(int k=0;k<4;++k) a[k]+=q[k]; rd4(b+(size_t)W*C,q); for(int k=0;k<4;++k) a[k]+=q[k]; rd4(b+(size_t)W*C+C,q); for(int k=0;k<4;++k) a[k]=(a[k]+q[k])*.25f; wr4(Y+i*4,a); } }
// ---- squares out of a sheet that lies on the card, and back into its map
// one square: the shade of every voxel through the square's own table; M: papyrus, or none
__global__ void cut(const uint8_t*__restrict__ V,const uint8_t*__restrict__ M,int H,int W,int y0,int x0,int z0,int zs,int D,int T,const float*__restrict__ L,float*__restrict__ X){
  __shared__ float l[256]; int t=threadIdx.x; l[t]=L[t]; __syncthreads(); unsigned n=(unsigned)T*T; for(unsigned p=blockIdx.x*256+t;p<n;p+=gridDim.x*256){ int y=p/T,x=p%T; size_t q=(size_t)(y0+y)*W+x0+x; bool m=!M||M[q]; for(int d=0;d<D;++d) X[(size_t)d*n+p]=m?l[V[(size_t)(z0+d*zs)*H*W+q]]:0.f; } }
// every number as a whole number (map in steps of 2^-24, weight in steps of 2^-34): squares may come in any order and from any stream at once
__global__ void lay(int nm,int H,int W,int y0,int x0,int T,const float*__restrict__ P,size_t gap,const I8*__restrict__ w,I8*O,I8*S){
  unsigned n=(unsigned)T*T; for(unsigned p=blockIdx.x*256+threadIdx.x;p<n;p+=gridDim.x*256){ size_t q=(size_t)(y0+p/T)*W+x0+p%T; I8 v=w[p]; for(int k=0;k<nm;++k){ float f=k?fminf(fmaxf(P[gap*k+p]*0.0625f,-1.f),1.f):fminf(fmaxf(P[p],0.f),1.f); atomicAdd((U8*)O+(size_t)k*H*W+q,(U8)((I8)rintf(f*16777216.f)*v)); } atomicAdd((U8*)S+q,(U8)v); } }
__global__ void done(int nm,size_t n,const I8*__restrict__ O,const I8*__restrict__ S,float*__restrict__ Y){ size_t N=n*nm; for(size_t i=(size_t)blockIdx.x*256+threadIdx.x;i<N;i+=(size_t)gridDim.x*256){ I8 s=S[i%n]; Y[i]=s?(float)((double)O[i]/(double)s/16777216.*(i<n?1.:16.)):0.f; } }
// ---- handles
typedef cudaStream_t ST; static int ce(size_t a,size_t b){ return (int)((a+b-1)/b); }
static int end(){ return (int)cudaGetLastError(); }
template<class T> static void tail(ST q,int nb,int B,int C,int G,int64_t D,float up,float eps,I8*P,const float*g,const float*b,const float*cb,float*A){ group<<<B*G,128,0,q>>>(nb,C,G,(I8)D*(C/G),1./up,eps,P,g,b,cb,A); }
#define TWO(E) (half?(E<HF>):(E<BF>))
template<class T> static int stat_(ST q,int B,int64_t D,int C,int G,float up,float eps,const void*X,const void*R,void*S,const float*g,const float*b,float*A,I8*P,int*over,int bi,const float*bp,int HW){ int rows=TH/(C/4),J=32,nb=ce(D,(size_t)rows*J);
  #define PA(add,k) part<T,add,k><<<B*nb,TH,0,q>>>(D,C,HW,nb,J,up,(const T*)X,(const T*)R,(T*)S,bp,P,over)
  if(R){ if(bi) PA(true,1); else PA(true,0); } else if(bi==0) PA(false,0); else if(bi==1) PA(false,1); else PA(false,2);
  tail<T>(q,nb,B,C,G,D,up,eps,P,g,b,bi==1?bp:0,A); return end(); }
extern "C" int64_t room(int B,int64_t D,int C){ int rows=TH/(C/4); int64_t a=ce(D,(size_t)rows*32),b=ce(D,2048); return (int64_t)B*3*C*((a>b?a:b)+1); }
extern "C" int stat(ST q,int half,int B,int64_t D,int C,int G,float up,float eps,const void*X,const void*R,void*S,const float*g,const float*b,float*A,I8*P,int*over,int bi,const float*bp,int HW){ return TWO(stat_)(q,B,D,C,G,up,eps,X,R,S,g,b,A,P,over,bi,bp,HW); }
template<class T> static int turn_(ST q,int act,int B,int64_t D,int C,const void*X,const void*R,const float*A,void*Y){ size_t n=(size_t)B*D*C/4; int k=ce(n,2048);
  #define TU(a) if(act==a){ if(R) turn<T,a,true><<<k,256,0,q>>>(D,C,n,(const T*)X,(const T*)R,A,(T*)Y); else turn<T,a,false><<<k,256,0,q>>>(D,C,n,(const T*)X,0,A,(T*)Y); }
  TU(0) TU(1) TU(2) return end(); }
extern "C" int turnx(ST q,int half,int act,int B,int64_t D,int C,const void*X,const void*R,const float*A,void*Y){ return TWO(turn_)(q,act,B,D,C,X,R,A,Y); }
extern "C" int64_t room1(int B,int DD,int h,int w){ return (int64_t)B*48*(DD*(int64_t)ce(h,16)*ce(w,32)+1); }
template<class T> static int first_(ST q,int kind,int B,int DD,int H,int W,int G,float up,float eps,const void*X,const float*w,void*Y,const float*g,const float*b,float*A,I8*P,int*over){ int s=kind?2:1,ny=ce(H/s,16),nx=ce(W/s,32),nb=DD*ny*nx; int64_t D=(int64_t)DD*(H/s)*(W/s);
  if(kind) first<T,3,5,5,2><<<B*nb,256,0,q>>>(DD,H,W,ny,nx,up,(const T*)X,w,(T*)Y,P,over); else first<T,3,3,3,1><<<B*nb,256,0,q>>>(DD,H,W,ny,nx,up,(const T*)X,w,(T*)Y,P,over); tail<T>(q,nb,B,16,G,D,up,eps,P,g,b,0,A); return end(); }
extern "C" int firstx(ST q,int half,int kind,int B,int DD,int H,int W,int G,float up,float eps,const void*X,const float*w,void*Y,const float*g,const float*b,float*A,I8*P,int*over){ return TWO(first_)(q,kind,B,DD,H,W,G,up,eps,X,w,Y,g,b,A,P,over); }
template<class T> static int pick_(ST q,int B,int DD,int H,int W,int C,int M,const void*N,const float*A,const float*w,const float*wb,const float*zb,const void*X,void*Y,float*F,void*Z){ size_t n=(size_t)B*H*W; if(H*W%256||M>256) return -1;
  #define PI(k) if(DD==k) pick<T,k><<<ce(n,256),256,0,q>>>(H*W,C,M,n,(const T*)N,A,w,wb,zb,(const T*)X,(T*)Y,F); else
  PI(16) PI(8) PI(4) PI(2) return -1;
  shape<T><<<ce(n,64),256,0,q>>>(H,W,n*4,F,(T*)Z); return end(); }
extern "C" int pickx(ST q,int half,int B,int DD,int H,int W,int C,int M,const void*N,const float*A,const float*w,const float*wb,const float*zb,const void*X,void*Y,float*F,void*Z){ return TWO(pick_)(q,B,DD,H,W,C,M,N,A,w,wb,zb,X,Y,F,Z); }
extern "C" int widerx(ST q,int half,int B,int h,int w,int C,int K,const void*X,const void*S,void*Y){ size_t n=(size_t)B*4*h*w*(C+K)/4; if(half) wider<HF><<<ce(n,1024),256,0,q>>>(h,w,C,K,n,(const HF*)X,(const HF*)S,(HF*)Y); else wider<BF><<<ce(n,1024),256,0,q>>>(h,w,C,K,n,(const BF*)X,(const BF*)S,(BF*)Y); return end(); }
extern "C" int focusx(ST q,int half,int B,int DO,int HW,int DI,const float*X,const float*dz,void*Y){ size_t n=(size_t)B*DO*HW; if(half) focus<HF><<<ce(n,1024),256,0,q>>>(DO,HW,DI,n,X,dz,(HF*)Y); else focus<BF><<<ce(n,1024),256,0,q>>>(DO,HW,DI,n,X,dz,(BF*)Y); return end(); }
extern "C" int flatx(ST q,int half,int B,int DD,int HW,const void*N,const float*A,const float*w,float wb,void*Y){ size_t n=(size_t)B*HW; if(DD!=17) return -1; if(half) flat<HF,17><<<ce(n,256),256,0,q>>>(HW,n,(const HF*)N,A,w,wb,(HF*)Y); else flat<BF,17><<<ce(n,256),256,0,q>>>(HW,n,(const BF*)N,A,w,wb,(BF*)Y); return end(); }
extern "C" int halvex(ST q,int half,int B,int H,int W,int C,const void*X,void*Y){ size_t n=(size_t)B*(H/2)*(W/2)*C/4; if(half) halve<HF><<<ce(n,1024),256,0,q>>>(H,W,C,n,(const HF*)X,(HF*)Y); else halve<BF><<<ce(n,1024),256,0,q>>>(H,W,C,n,(const BF*)X,(BF*)Y); return end(); }
extern "C" int cutx(ST q,int n,const void*V,const void*M,int H,int W,const int*yx,int z0,int zs,int D,int T,const float*L,float*X){ for(int i=0;i<n;++i) cut<<<ce((size_t)T*T,256),256,0,q>>>((const uint8_t*)V,(const uint8_t*)M,H,W,yx[2*i],yx[2*i+1],z0,zs,D,T,L+256*i,X+(size_t)i*D*T*T); return end(); }
extern "C" int layx(ST q,int n,int nm,int H,int W,const int*yx,int T,const float*P,size_t gap,const I8*w,I8*O,I8*S){ for(int i=0;i<n;++i) lay<<<ce((size_t)T*T,256),256,0,q>>>(nm,H,W,yx[2*i],yx[2*i+1],T,P+(size_t)i*T*T,gap,w,O,S); return end(); }
extern "C" int donex(ST q,int nm,size_t n,const I8*O,const I8*S,float*Y){ done<<<ce(n*nm,1024),256,0,q>>>(nm,n,O,S,Y); return end(); }
