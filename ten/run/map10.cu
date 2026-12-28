// What lies around the readers on the card: squares out of the layers, answers onto the map, the finished map a quarter of the size.
// The sums are whole numbers, as in free.cu (map in steps of 2^-24, window in steps of 2^-34), so squares may come in any order and from any stream; the numbers are the same as there.
#include <cuda_runtime.h>
#include <cstdint>
typedef long long I8; typedef unsigned long long U8; typedef cudaStream_t ST; struct YX{int v[128];};      // up to 64 squares a launch: top, left
static int ce(size_t a,size_t b){ return (int)((a+b-1)/b); }
static int end(){ return (int)cudaGetLastError(); }
#define T0 384
#define NB (T0*T0/256)
__global__ void cut(const uint8_t*__restrict__ V,const uint8_t*__restrict__ M,int H,int W,YX yx,int z0,int zs,int D,const float*__restrict__ L,float*__restrict__ X){
  __shared__ float l[256]; int t=threadIdx.x,i=blockIdx.x/NB,p=(blockIdx.x%NB)*256+t; l[t]=L[256*i+t]; __syncthreads(); size_t n=T0*T0,q=(size_t)(yx.v[2*i]+p/T0)*W+yx.v[2*i+1]+p%T0; bool m=!M||M[q]; float*x=X+i*n*D; for(int d=0;d<D;++d) x[d*n+p]=m?l[V[(size_t)(z0+d*zs)*H*W+q]]:0.f; }
// answers of n squares onto nm maps (the ink; the offset, a sixteenth as large). S: how much window lies on every place. S=0: only the maps, for a square that was counted already
__global__ void lay(int nm,int H,int W,YX yx,const float*__restrict__ P,size_t gap,const I8*__restrict__ w,I8*O,I8*S){
  int i=blockIdx.x/NB,p=(blockIdx.x%NB)*256+threadIdx.x; size_t q=(size_t)(yx.v[2*i]+p/T0)*W+yx.v[2*i+1]+p%T0; I8 v=w[p]; const float*a=P+(size_t)i*T0*T0+p;
  for(int k=0;k<nm;++k){ float f=a[gap*k]; f=k?fminf(fmaxf(f*0.0625f,-1.f),1.f):fminf(fmaxf(f,0.f),1.f); atomicAdd((U8*)O+(size_t)k*H*W+q,(U8)((I8)rintf(f*16777216.f)*v)); } if(S) atomicAdd((U8*)S+q,(U8)v); }
__global__ void done(size_t n,int nm,const I8*__restrict__ O,const I8*__restrict__ S,float*__restrict__ Y){ size_t N=n*nm; for(size_t i=(size_t)blockIdx.x*256+threadIdx.x;i<N;i+=(size_t)gridDim.x*256){ I8 s=S[i%n]; Y[i]=s?(float)((double)O[i]/(double)s/16777216.*(i<n?1.:16.)):0.f; } }
// the picture that is saved: ink x 254 + papyrus as bytes, then the mean of 4 x 4, halves to the even number, as cv2.INTER_AREA gives it. B16: the same with 65535 and 16 bits, for comparisons
__global__ void small(int H,int W,const float*__restrict__ Y,const uint8_t*__restrict__ M,uint8_t*__restrict__ B8,uint16_t*__restrict__ B16){
  size_t n=(size_t)(H/4)*(W/4); for(size_t i=(size_t)blockIdx.x*256+threadIdx.x;i<n;i+=(size_t)gridDim.x*256){ size_t y=i/(W/4)*4,x=i%(W/4)*4; unsigned a=0,b=0;
    for(int j=0;j<4;++j) for(int k=0;k<4;++k){ size_t q=(y+j)*W+x+k; float m=M[q]?1.f:0.f,f=__fmul_rn(Y[q],m); a+=(unsigned)fminf(fmaxf(__fadd_rn(__fmul_rn(f,254.f),m),0.f),255.f); if(B16) b+=(unsigned)fminf(fmaxf(__fmul_rn(f,65535.f),0.f),65535.f); }
    #define HALF(s) (((s)+8-(((s)&31)==8))>>4)
    B8[i]=(uint8_t)HALF(a); if(B16) B16[i]=(uint16_t)HALF(b); } }
// how often each shade stands in n squares (yx: top and left of each, on the card), C[n][256]. every=1: all voxels on papyrus (M) of D layers, Reader V3's brightness; every=23: each 23rd voxel of the square's stack in its own order, Reader V5's. Layer d of the stack is z0+d*zs
#define PA 24
__global__ void shades(const uint8_t*__restrict__ V,const uint8_t*__restrict__ M,int H,int W,const int*__restrict__ yx,int z0,int zs,int D,int every,int*C){
  __shared__ int h[256]; int t=threadIdx.x,i=blockIdx.x/PA,r=blockIdx.x%PA; size_t y=yx[2*i],x=yx[2*i+1],A=(size_t)H*W; h[t]=0; __syncthreads();
  if(every==1) for(int p=t;p<T0/PA*T0;p+=256){ size_t q=(y+r*(T0/PA)+p/T0)*W+x+p%T0; if(!M||M[q]) for(int d=0;d<D;++d) atomicAdd(h+V[(z0+d*zs)*A+q],1); }
  else { long long m=(D*T0*T0+every-1)/every,e=m*(r+1)/PA; for(long long k=m*r/PA+t;k<e;k+=256){ int p=(int)k*every; atomicAdd(h+V[(z0+p/(T0*T0)*zs)*A+(y+p/T0%T0)*W+x+p%T0],1); } }
  __syncthreads(); if(h[t]) atomicAdd(C+(size_t)i*256+t,h[t]); }
static YX put(int n,const int*yx){ YX a; for(int i=0;i<2*n;++i) a.v[i]=yx[i]; return a; }
extern "C" int cutx(ST q,int n,const void*V,const void*M,int H,int W,const int*yx,int z0,int zs,int D,const float*L,float*X){ if(n>64) return -1; cut<<<n*NB,256,0,q>>>((const uint8_t*)V,(const uint8_t*)M,H,W,put(n,yx),z0,zs,D,L,X); return end(); }
extern "C" int layx(ST q,int n,int nm,int H,int W,const int*yx,const float*P,size_t gap,const void*w,void*O,void*S){ if(n>64) return -1; lay<<<n*NB,256,0,q>>>(nm,H,W,put(n,yx),P,gap,(const I8*)w,(I8*)O,(I8*)S); return end(); }
extern "C" int donex(ST q,int nm,size_t n,const void*O,const void*S,float*Y){ done<<<ce(n*nm,1024),256,0,q>>>(n,nm,(const I8*)O,(const I8*)S,Y); return end(); }
extern "C" int smallx(ST q,int H,int W,const float*Y,const void*M,void*B8,void*B16){ if(H%4||W%4) return -1; small<<<ce((size_t)(H/4)*(W/4),1024),256,0,q>>>(H,W,Y,(const uint8_t*)M,(uint8_t*)B8,(uint16_t*)B16); return end(); }
extern "C" int shadesx(ST q,int n,const void*V,const void*M,int H,int W,const void*yx,int z0,int zs,int D,int every,void*C){ shades<<<n*PA,256,0,q>>>((const uint8_t*)V,(const uint8_t*)M,H,W,(const int*)yx,z0,zs,D,every,(int*)C); return end(); }
