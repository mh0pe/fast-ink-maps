#pragma once
// Reader V5 and Reader V3, the steps around the convolutions, second writing. Numbers lie channels-last; averages are whole-number sums, so every order of adding gives the same.
// B squares, D places (depth x height x width), C channels, C a multiple of 8. T: BF (bfloat16) or HF (float16), always two numbers in one 32-bit word.
#ifdef EMU
#include "emu.h"
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
// as much of each unit's fast memory as possible is shared memory, so that as many blocks as possible run side by side (the driver's own choice can leave half of it to the cache)
static int roomy=100; template<class F> static F full(F f){ if(roomy>=0) cudaFuncSetAttribute(f,cudaFuncAttributePreferredSharedMemoryCarveout,roomy); return f; }
#define GO(nb,th,q,...) full(__VA_ARGS__)<<<nb,th,0,q>>>
#endif
#define DEV static __device__ __forceinline__
#define DEVX __device__ __forceinline__
#ifdef EMU
#define UNROLL
#else
#define UNROLL _Pragma("unroll")
#endif
typedef uint32_t U4; typedef long long I8; typedef unsigned long long U8; typedef cudaStream_t ST; struct BF{}; struct HF{};
// ---- two 16-bit numbers in a word: low one, high one, and back (to the nearest, halves to even)
template<class T> DEV float lo(U4 r); template<class T> DEV float hi(U4 r); template<class T> DEV U4 pack(float a,float b);
template<> DEVX float lo<BF>(U4 r){ return __uint_as_float(r<<16); }
template<> DEVX float hi<BF>(U4 r){ return __uint_as_float(r&0xffff0000u); }
DEV U4 near16(float f){ U4 u=__float_as_uint(f); return (u+(((u>>16)&1)+0x7FFF))>>16; }
#ifdef EMU
template<> DEVX float lo<HF>(U4 r){ return emu_h2f((uint16_t)r); }
template<> DEVX float hi<HF>(U4 r){ return emu_h2f((uint16_t)(r>>16)); }
template<> DEVX U4 pack<HF>(float a,float b){ return emu_f2h(a)|((U4)emu_f2h(b)<<16); }
template<> DEVX U4 pack<BF>(float a,float b){ return near16(a)|(near16(b)<<16); }
#else
template<> DEVX float lo<HF>(U4 r){ return __low2float(*(__half2*)&r); }
template<> DEVX float hi<HF>(U4 r){ return __high2float(*(__half2*)&r); }
#if __CUDA_ARCH__ >= 900 && !defined(PLAIN)
template<> DEVX U4 pack<HF>(float a,float b){ U4 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; }
template<> DEVX U4 pack<BF>(float a,float b){ U4 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; }
#else
template<> DEVX U4 pack<HF>(float a,float b){ __half2 h=__floats2half2_rn(a,b); return *(U4*)&h; }
#if __CUDA_ARCH__ >= 800 && !defined(PLAIN)
template<> DEVX U4 pack<BF>(float a,float b){ U4 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; }          // one instruction, and what is not a number stays none (adding and shifting turns the card's own NaN into -0)
#else
template<> DEVX U4 pack<BF>(float a,float b){ return near16(a)|(near16(b)<<16); }
#endif
#endif
#endif
// SiLU with the card's own e^x and division (good to about 1 part in 4 million; a 16-bit answer needs 1 in 256), LeakyReLU
#ifdef EMU
DEV float two(float x){ return exp2f(x); }
DEV float over1(float x){ return 1.f/x; }
#else
DEV float two(float x){ float y; asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x)); return y; }
DEV float over1(float x){ float y; asm("rcp.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x)); return y; }
#endif
DEV float silu(float y){ return y*over1(1.f+two(y*-1.44269504f)); }
template<int ACT> DEV float bend(float y){ if(ACT==1) return silu(y); if(ACT==2) return fmaxf(y,y*.01f); return y; }
// ---- averages. A number x counts as the whole number w nearest to x*2^16. |x|<8192 gives |w|<2^29, so 64 squares stay below 2^64. A larger x (or none) is counted in `over` for its square, which is then drawn the old way.
// The quick test: as long as every running sum of squares stays below 2^58, no |w| was 2^29 or more. Only when it isn't, the block looks again, number by number
static const float UP=65536.f;
template<class T> DEV bool huge(U4 r){ return (((r&0x7FFF7FFFu)+0x3A003A00u)&0x80008000u)!=0; }          // bfloat16: 8192 is 0x4600
template<> DEVX bool huge<HF>(U4 r){ return (((r&0x7FFF7FFFu)+0x10001000u)&0x80008000u)!=0; }                      // float16: 8192 is 0x7000 -> 0x7000+0x1000=0x8000
DEV U4 top32(U8 q){ return (U4)(q>>32); }
struct Sum8{ I8 m[8]; U8 q[8]; U4 f; };
DEV void clear(Sum8&s){
  UNROLL
  for(int k=0;k<8;++k) s.m[k]=0,s.q[k]=0; s.f=0; }
DEV void add1(Sum8&s,U4*p,int k,float x){ int w=__float2int_rn(x*UP); p[k]+=(U4)w; s.q[k]+=(U8)((I8)w*w); }        // p: sums of up to 4 rows, still in 32 bits: 4*(2^29-1) < 2^31
DEV void seen(Sum8&s){
  UNROLL
  for(int k=0;k<8;++k) s.f|=top32(s.q[k]); }
// ---- how a stack of layers lies in memory: a square has `imgs` pictures of HW places, a place holds m layers of C channels side by side; layer z is layer z%m of picture z/m. Layers from `deep` on are padding
struct Lie{ int HW,C,m,imgs,deep; };
// how the next convolution wants it: L layers side by side, picture k starts at layer k*step-pad. A layer can go to several pictures; layers outside the stack are zeros
struct Next{ int L,step,pad,imgs,width,off; };
// ---- one block's sums, thread by thread, into the square's whole-number table P: [group][sum, squares low half, squares high half]. Every thread holds 8 channels
// C numbers and m layers a place, G groups; sh: room for 256*16 numbers, s2: for 512*3. `on`: this thread holds sums (the first K*rows do); everybody has to come here
DEV void hand_in(const Sum8&s,bool on,int K,int rows,int C,int m_,int G,I8*P,I8*sh,I8*s2){
  const int t=threadIdx.x,th=K*rows,Cp=K*8,n=C/G,part=Cp<th?th/Cp:1; if(on)
    UNROLL
    for(int k=0;k<8;++k){ sh[t*16+k]=s.m[k]; sh[t*16+8+k]=(I8)s.q[k]; }
  __syncthreads();
  if(on) for(int c=t;c<Cp*part;c+=th){ const int cc=c%Cp; I8 m=0,l=0,h=0; for(int r=c/Cp;r<rows;r+=part){ const I8*p=sh+(r*K+cc/8)*16+cc%8; m+=p[0]; const U8 z=(U8)p[8]; l+=(U4)z; h+=(I8)(z>>32); } s2[c*3]=m; s2[c*3+1]=l; s2[c*3+2]=h; }
  __syncthreads();
  if(on) for(int g=t;g<G;g+=th){ I8 m=0,l=0,h=0; for(int e=0;e<m_;++e) for(int k=0;k<n;++k) for(int u=0;u<part;++u){ const I8*p=s2+(u*Cp+e*C+g*n+k)*3; m+=p[0]; l+=p[1]; h+=p[2]; } I8*o=P+g*3; atomicAdd((U8*)o,(U8)m); atomicAdd((U8*)o+1,(U8)l); atomicAdd((U8*)o+2,(U8)h); } }
DEV void hand(const Sum8&s,int K,int rows,const Lie&a,int G,I8*P){ __shared__ I8 sh[256*16],s2[512*3]; hand_in(s,true,K,rows,a.C,a.m,G,P,sh,s2); }              // K: threads a place
// BI: still to be added to x: 0 nothing, 1 one number a channel (a convolution's shift), 2 one a depth and channel. ADD: x + r, rounded to 16 bits, is written to S and averaged
template<class T,bool ADD,int BI> __global__ void gather(Lie l,int G,int nb,int J,const U4*__restrict__ X,const U4*__restrict__ R,U4*__restrict__ S,const float*__restrict__ bp,I8*__restrict__ P,int*over){
  const int K=l.C*l.m/8,rows=blockDim.x/K,t=threadIdx.x,k0=t%K,i=blockIdx.x/nb,b=blockIdx.x%nb,s=i/l.imgs,ly=k0*8/l.C,c0=k0*8%l.C,z0=i%l.imgs*l.m+ly,p0=b*rows*J+t/K,n=p0<l.HW&&z0<l.deep?min(J,(l.HW-1-p0)/rows+1):0; Sum8 a; clear(a);
  const size_t at=((size_t)i*l.HW+p0)*K+k0,st=(size_t)rows*K; const uint4*__restrict__ x=(const uint4*)X+at,*__restrict__ r=(const uint4*)R+at; uint4*__restrict__ o=(uint4*)S+at; float e[8]; int j=0;
  UNROLL
  for(int k=0;k<8;++k) e[k]=BI==1?bp[c0+k]:BI==2&&n?bp[z0*l.C+c0+k]:0.f;
  auto one=[&](uint4 v,uint4 z,size_t q,U4*p){ U4 a4[4]={v.x,v.y,v.z,v.w};
    if(ADD){ U4 z4[4]={z.x,z.y,z.z,z.w};
      UNROLL
      for(int k=0;k<4;++k) a4[k]=pack<T>(lo<T>(a4[k])+lo<T>(z4[k]),hi<T>(a4[k])+hi<T>(z4[k])); o[q]=make_uint4(a4[0],a4[1],a4[2],a4[3]); }
    UNROLL
    for(int k=0;k<4;++k){ add1(a,p,2*k,BI?lo<T>(a4[k])+e[2*k]:lo<T>(a4[k])); add1(a,p,2*k+1,BI?hi<T>(a4[k])+e[2*k+1]:hi<T>(a4[k])); } seen(a); };
  for(;j+4<=n;j+=4){ uint4 v[4],z[4]; U4 p[8]={0,0,0,0,0,0,0,0}; const size_t q=(size_t)j*st;
    UNROLL
    for(int u=0;u<4;++u) v[u]=x[q+u*st]; if(ADD){
      UNROLL
      for(int u=0;u<4;++u) z[u]=r[q+u*st]; }
    UNROLL
    for(int u=0;u<4;++u) one(v[u],ADD?z[u]:v[u],q+u*st,p);
    UNROLL
    for(int k=0;k<8;++k) a.m[k]+=(int)p[k]; }
  for(;j<n;++j){ U4 p[8]={0,0,0,0,0,0,0,0}; const size_t q=(size_t)j*st; one(x[q],ADD?r[q]:x[q],q,p);
    UNROLL
    for(int k=0;k<8;++k) a.m[k]+=(int)p[k]; }
  if(a.f>>26){ bool big=false; for(j=0;j<n;++j){ const size_t q=(size_t)j*st; uint4 v=ADD?o[q]:x[q]; U4 a4[4]={v.x,v.y,v.z,v.w};
      for(int k=0;k<4;++k){ big|=huge<T>(a4[k]); if(BI) big|=!(fabsf(lo<T>(a4[k])+e[2*k])<8192.f)||!(fabsf(hi<T>(a4[k])+e[2*k+1])<8192.f); } } if(big) atomicAdd(over+s,1); }
  hand(a,K,rows,l,G,P+(size_t)s*G*3); }
// from a square's three whole-number sums to 1/spread and mean. (N*sum(w^2) - sum(w)^2) is worked out exactly in 128 bits, the rest in 32-bit floats: right to about 2 parts in 10 million
DEV void finish(const I8*p,I8 N,float cv,float cm,float eps,float&r,float&mean){
  const I8 m=p[0]; const __int128 q=((__int128)p[2]<<32)+p[1]; const unsigned __int128 v=(unsigned __int128)((__int128)N*q-(__int128)m*m); const U8 h=(U8)(v>>64),l=(U8)v; float f;
  if(h){ const int z=__clzll(h); U8 T=z?(h<<z)|(l>>(64-z)):h; f=__ull2float_rn(T)*__uint_as_float((U4)(127+64-z)<<23); } else f=__ull2float_rn(l);
  r=__frsqrt_rn(__fmaf_rn(f,cv,eps)); mean=__ll2float_rn(m)*cm; }
struct Norm{ int G; I8 N; float cv,cm,eps; const float*g,*b,*cb; };            // N numbers a group, cv = 2^-32/N^2, cm = 2^-16/N, cb: shift of the convolution before, or none
// at the start of a block: 1/spread and mean of every group of its square
DEV void all_groups(float2*sh,const I8*P,const Norm&o,int s){ for(int g=threadIdx.x;g<o.G;g+=blockDim.x){ float r,m; finish(P+((size_t)s*o.G+g)*3,o.N,o.cv,o.cm,o.eps,r,m); sh[g]=make_float2(r,m); } }
DEV void line(const float2*sh,const Norm&o,int n,int c,float&a,float&b){ const float2 v=sh[c/n]; a=v.x*o.g[c]; b=__fmaf_rn(a,(o.cb?o.cb[c]:0.f)-v.y,o.b[c]); }
