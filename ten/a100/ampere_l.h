#pragma once
// what the steps for Ampere cards (sm_80) share: matrix instructions on registers, grids and copies from shared memory, whole-number sums
#include "base.h"
#ifdef EMU
#include "emu80.h"
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
DEV U4 where(const void*p){ return (U4)__cvta_generic_to_shared(p); }
// one matrix instruction: d (16 rows x 8 columns) += a (16 rows x 16) * b (16 x 8 columns). Lane i = 4r+g holds of d: rows r and r+8, columns 2g and 2g+1; of a: rows r (a[0], a[2]) and r+8 (a[1], a[3]), numbers 2g, 2g+1 (a[0], a[1]) and 8 further (a[2], a[3]); of b: column r, numbers 2g, 2g+1 (b[0]) and 8 further (b[1])
template<class T> DEV void mma(float*d,const U4*a,const U4*b);
template<class T> DEV void mma0(float*d,const U4*a,const U4*b);                  // the same without anything to add to
#define MMA(K) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." K "." K ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]))
#define MMA0(K) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." K "." K ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};":"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"f"(0.f))
template<class T> DEV void mmaf(float*d,const U4*a,const U4*b,const float*c);   // the same starting from c
#define MMAF(K) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." K "." K ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};":"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"f"(c[0]),"f"(c[1]),"f"(c[2]),"f"(c[3]))
template<> DEVX void mmaf<HF>(float*d,const U4*a,const U4*b,const float*c){ MMAF("f16"); }
template<> DEVX void mmaf<BF>(float*d,const U4*a,const U4*b,const float*c){ MMAF("bf16"); }
template<> DEVX void mma<HF>(float*d,const U4*a,const U4*b){ MMA("f16"); }
template<> DEVX void mma<BF>(float*d,const U4*a,const U4*b){ MMA("bf16"); }
template<> DEVX void mma0<HF>(float*d,const U4*a,const U4*b){ MMA0("f16"); }
template<> DEVX void mma0<BF>(float*d,const U4*a,const U4*b){ MMA0("bf16"); }
// four grids of 8x8 numbers from shared memory: lane 8j+r names row r of grid j, any place that is a multiple of 16 bytes; lane 4r+g gets of grid j numbers 2g, 2g+1 of row r in r[j]
DEV void grid4(U4*r,U4 at){ asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(at)); }
DEV void ask16(U4 to,const uint4*from){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(to),"l"(from):"memory"); }
DEV void ask4(U4 to,const U4*from){ asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"::"r"(to),"l"(from):"memory"); }
DEV void asked(){ asm volatile("cp.async.commit_group;":::"memory"); }
template<int N> DEV void here(){ asm volatile("cp.async.wait_group %0;"::"n"(N):"memory"); }     // all but the last N groups asked for have come
DEV void sh_put(U4 at,uint4 v){ asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"::"r"(at),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory"); }
DEV uint4 sh_get(U4 at){ uint4 v; asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(at)); return v; }
DEV U4 sh_4(U4 at){ U4 v; asm volatile("ld.shared.b32 %0, [%1];":"=r"(v):"r"(at)); return v; }
DEV void put_4(U4 at,U4 v){ asm volatile("st.shared.b32 [%0], %1;"::"r"(at),"r"(v):"memory"); }
DEV U4 pick_(U4 a,U4 b,U4 how){ U4 r; asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(how)); return r; }        // four bytes out of the eight of a (0..3) and b (4..7), one hexadecimal digit each
// named bells of the hardware: whoever only announces something arrives and goes on, whoever needs it waits until all n threads have come
DEV void bell_ring(int id,int n){ asm volatile("bar.arrive %0, %1;"::"r"(id),"r"(n):"memory"); }
DEV void bell_wait(int id,int n){ asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory"); }
DEV void settled(){ asm volatile("membar.cta;":::"memory"); }                    // everything written to shared memory so far can be seen by the whole block
// a number the compiler must not know anything about, so that it doesn't work out all addresses that depend on it in advance and run out of registers
DEV U4 fresh(U4 x){ asm volatile("":"+r"(x)); return x; }
#endif
template<int K> struct Int{ static const int v=K; };
// max(y, .01 y), two 16-bit numbers at once: what lies above zero comes out the same; below, the slope is a 16-bit number and the product is rounded a second time
template<class T> DEV U4 slope2(U4 y);
#ifdef EMU
template<> DEVX U4 slope2<HF>(U4 y){ const float c=emu_h2f(0x211F),a=lo<HF>(y),b=hi<HF>(y); return pack<HF>(fmaxf(a,emu_h2f(emu_f2h(a*c))),fmaxf(b,emu_h2f(emu_f2h(b*c)))); }
#else
template<> DEVX U4 slope2<HF>(U4 y){ U4 s,r; asm("mul.rn.f16x2 %0, %1, %2;":"=r"(s):"r"(y),"r"(0x211F211Fu)); asm("max.f16x2 %0, %1, %2;":"=r"(r):"r"(y),"r"(s)); return r; }
#endif
template<> DEVX U4 slope2<BF>(U4 y){ const float a=lo<BF>(y),b=hi<BF>(y); return pack<BF>(fmaxf(a,a*lo<BF>(0x3C24)),fmaxf(b,b*lo<BF>(0x3C24))); }                          // Ampere has no pairs of bfloat16
// a sum times 2^16 and a sum of squares times 2^32 as whole numbers, to the nearest, by 32-bit steps only
DEV I8 fix16(float u){ const float h=rintf(u); return ((I8)__float2int_rn(h)<<16)+__float2int_rn((u-h)*65536.f); }         // |u| below 2^31
DEV U8 fix32(float q){ const float h=floorf(q); return ((U8)__float2uint_rn(h)<<32)|__float2uint_rn((q-h)*4294967296.f); }     // 0 <= q < 2^32
struct Begin{ int H,W,D,B,rx,ry,items,R; };
// a block's regions one after the other: square, line, place, without a division at every step
struct Spot{ int s,y,x; }; DEV Spot spot(const Begin&l,int i,int dy,int dx){ const int per=l.rx*l.ry,r=i%per; return {i/per,r/l.rx*dy,r%l.rx*dx}; }
DEV void on(const Begin&l,Spot&p,int dy,int dx){ p.x+=dx; if(p.x==l.W){ p.x=0; p.y+=dy; if(p.y==l.H) p.y=0,++p.s; } }
// a chunk's sum and sum of squares of one channel into its square's table, as whole numbers
DEV void hand_sum(I8*P,int G,int C,int c,float m,float q,int*over){ I8*const d=P+c/(C/G)*3; const U8 v=fix32(q); if(!(q<1073741824.f)) atomicAdd(over,1); atomicAdd((U8*)d,(U8)fix16(m)); atomicAdd((U8*)d+1,v&0xffffffffull); atomicAdd((U8*)d+2,v>>32); }
// the same kept in registers over many chunks: sum * 2^16, squares * 2^32 in 96 bits
struct Tot{ I8 m; U4 a,b,c,bad; };
#ifdef EMU
DEV void add96(U4&a,U4&b,U4&c,U8 z){ const unsigned __int128 v=(((unsigned __int128)c<<64)|((U8)b<<32)|a)+z; a=(U4)v; b=(U4)(v>>32); c=(U4)(v>>64); }
#else
DEV void add96(U4&a,U4&b,U4&c,U8 z){ asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, %4;\n\taddc.u32 %2, %2, 0;":"+r"(a),"+r"(b),"+r"(c):"r"((U4)z),"r"((U4)(z>>32))); }
#endif
DEV void add_sum(Tot&t,float m,float q){ t.m+=fix16(m); add96(t.a,t.b,t.c,fix32(q)); t.bad|=!(q<1073741824.f); }
DEV void hand_over(Tot&t,I8*P,int G,int C,int c,int*over){ I8*const d=P+c/(C/G)*3; atomicAdd((U8*)d,(U8)t.m); atomicAdd((U8*)d+1,(U8)t.a); atomicAdd((U8*)d+2,((U8)t.c<<32)|t.b); if(t.bad) atomicAdd(over,1); t={0,0,0,0,0}; }
// four lanes of a place swap their four words, so that lane g ends with word g of all four, in order
DEV void swap4(U4*d,bool g1,bool g2){
  UNROLL
  for(int e=0;e<4;e+=2){ const U4 got=__shfl_xor_sync(0xffffffffu,g1?d[e]:d[e+1],1); if(g1) d[e]=got; else d[e+1]=got; }
  UNROLL
  for(int e=0;e<2;++e){ const U4 got=__shfl_xor_sync(0xffffffffu,g2?d[e]:d[e+2],2); if(g2) d[e]=got; else d[e+2]=got; } }
static Norm norm_(int G,I8 per,int C,float eps,const float*g,const float*b){ Norm o; o.G=G; o.N=per*(C/G); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0; return o; }
#ifdef EMU
#define SHM(name) char*const name=emu_shm;
#else
#define SHM(name) extern __shared__ __align__(128) char name[];
#endif
// for measuring: the clock of each warp at each stage, of one block
#ifdef STAMPS
__device__ U4 stamps[16][1024]; extern "C" void stampsx(U4*o){ cudaMemcpyFromSymbol(o,stamps,sizeof stamps); }
#define T0_ int ns_=0;
#define T_(k) if(blockIdx.x==STAMPS&&threadIdx.x%32==0&&ns_<1022){ stamps[threadIdx.x/32][ns_++]=(U4)clock()<<4|(k); }
#else
#define T0_
#define T_(k)
#endif
