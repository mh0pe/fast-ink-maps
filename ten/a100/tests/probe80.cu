// what a matrix instruction costs in energy, by which of its operands stays the same from one to the next. 8 warps a unit, random numbers in registers, no memory
#include <cuda_runtime.h>
typedef unsigned U4; typedef cudaStream_t ST; typedef long long I8;
#define DEV __device__ __forceinline__
#define UNROLL _Pragma("unroll")
DEV void mma(float*d,const U4*a,const U4*b){ asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); }
// MODE 0: a and b both change with every instruction; 1: a stays for four, b changes; 2: b stays for four, a changes; 3: neither changes at all. S: the warps of a quarter unit have the same b (1) or their own (0)
template<int MODE> __global__ void __launch_bounds__(256,1) pr(int n,const U4*A,const U4*B,float*O,int same){
  const int t=threadIdx.x,i=t%32,w=t/32,ws=same?0:w; U4 a[4][4],b[4][2]; float c[4][4][4];
  UNROLL for(int k=0;k<4;++k){ UNROLL for(int j=0;j<4;++j) a[k][j]=A[((w*4+k)*4+j)*32+i]; UNROLL for(int j=0;j<2;++j) b[k][j]=B[((ws*4+k)*2+j)*32+i]; }
  UNROLL for(int k=0;k<4;++k) UNROLL for(int j=0;j<4;++j) UNROLL for(int v=0;v<4;++v) c[k][j][v]=0;
  for(int r=0;r<n;++r){
    UNROLL for(int x=0;x<4;++x) UNROLL for(int y=0;y<4;++y){ const int ka=MODE==0?(x+y)%4:MODE==1?x:MODE==2?y:0,kb=MODE==0?y:MODE==1?y:MODE==2?x:0; mma(c[x][y],a[ka],b[kb]); } }
  float s=0; UNROLL for(int k=0;k<4;++k) UNROLL for(int j=0;j<4;++j) UNROLL for(int v=0;v<4;++v) s+=c[k][j][v]; if(s==1.2345f) O[t]=s; }
extern "C" int prx(ST q,int mode,int blocks,int n,const void*A,const void*B,void*O,int same){ const U4*a=(const U4*)A,*b=(const U4*)B; float*o=(float*)O;
  if(mode==0) pr<0><<<blocks,256,0,q>>>(n,a,b,o,same); if(mode==1) pr<1><<<blocks,256,0,q>>>(n,a,b,o,same); if(mode==2) pr<2><<<blocks,256,0,q>>>(n,a,b,o,same); if(mode==3) pr<3><<<blocks,256,0,q>>>(n,a,b,o,same); return (int)cudaGetLastError(); }
