// Convolutions with step 2 on the matrix unit of Blackwell cards: the first one of a focus net (stem5), and those that shrink the picture between two levels (down).
// Averages: 32-bit float sums over a small chunk that depends on the place in the square only, then whole numbers, so a square gives the same whatever stands beside it.
// Shared memory takes one line of 128 bytes a clock however little of it is written, and the matrix unit reads through the same door: so the 32 lanes of a warp always write 32 neighbouring pieces of 16 bytes.
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static int units(){ return 3; }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ const unsigned __int128 v=(((unsigned __int128)c<<64)|((U8)b<<32)|a)+z; a=(U4)v; b=(U4)(v>>32); c=(U4)(v>>64); }
static inline U4 __float2uint_rn(float x){ if(!(x>0)) return 0; if(x>=4294967296.f) return 0xffffffffu; return (U4)rint((double)x); }
static float emu_give[1024][16];
#define SHM(name) char*const name=emu_shm;
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, %4;\n\taddc.u32 %2, %2, 0;":"+r"(a),"+r"(b),"+r"(c):"r"((U4)z),"r"((U4)(z>>32))); }
#define SHM(name) extern __shared__ __align__(128) char name[];
#endif
// unit_first, unit_again: the unit keeps the inputs of the first in its buffer for those that follow with the same ones (only one warp may start then)
#ifdef EMU
static U8 emu_kept=~0ull; DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ emu_kept=a; unit(c,a,b,id,keep); }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ if(emu_kept!=a){ fprintf(stderr,"emu: other inputs than the ones kept\n"); abort(); } unit(c,a,b,id,keep); }
#else
DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::fill [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::use [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
#endif
#ifdef STAMPS
__device__ I8 stamps[3][400][6]; DEV void MARK(int who,int n,int k){ if(blockIdx.x==3&&threadIdx.x%32==0&&n<400) stamps[who][n][k]=clock64(); }          // what happened when in block 3; who: loader 0, starter 1, reader 2; n: step; k: point
__global__ void readout(I8*o){ const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<3*400*6) o[i]=((I8*)stamps)[i],((I8*)stamps)[i]=0; } extern "C" int stampsx(ST q,I8*o){ readout<<<29,256,0,q>>>(o); return (int)cudaGetLastError(); }
#else
#define MARK(who,n,k)
#endif
// wait until bell b has rung k + 1 times. The card only tells odd from even, so whoever waits must have made sure that it rang k times
#ifdef EMU
DEV void ring(U8*b,int k){ bar_wait(b,k&1); const int d=(((Bell*)b)->none-(k+1))&127; if(d>1){ fprintf(stderr,"emu: warp %d went on at ring %d of a bell that had rung %d times (mod 128)\n",threadIdx.x/32,k+1,(int)((Bell*)b)->none); abort(); } }
#else
DEV void ring(U8*b,int k){ bar_wait(b,k&1); }
#endif
// the same with a word that holds everything: the bell's 32-bit address in shared memory (a multiple of 8, below 2^18), for whom to wait (bit 0: odd or even) and, for the stand-in, how many rings are to be over (from bit 21); bits 18 to 20 are free. Ring 0 is over from the start
static const U4 BELL=0x3fff8; DEV U4 bell_word(U4 at,int rings){ return at|(U4)rings<<21|((U4)rings&1^1); }
#ifdef EMU
DEV void ring_at(U4 at,U4 word){ ring((U8*)(emu_shm+at),(int)(word>>21)-1); } DEV void arrive_at(U4 at){ bar_arrive((U8*)(emu_shm+at)); } DEV uint2 sh_two(U4 at,int off){ const uint4 v=sh_get((at+off)&~15u,0); return (at+off)&8?make_uint2(v.z,v.w):make_uint2(v.x,v.y); }
#else
DEV void ring_at(U4 at,U4 word){ U4 ok; do{ asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 20000;\n\tselp.b32 %0, 1, 0, p;\n\t}":"=r"(ok):"r"(at),"r"(word&1):"memory"); }while(!ok); }
DEV void arrive_at(U4 at){ asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(at):"memory"); }
DEV uint2 sh_two(U4 at,int off){ uint2 v; asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(at+off)); return v; }
#endif
// ---- two 32-bit floats side by side in a 64-bit register: Blackwell adds and multiplies both in one instruction (PTX .f32x2, sm_100 and later), each with exactly the answer it would have alone. One number for both (twice) and swapped ones (swap) cost nothing
struct Duo{ U8 v; };
#ifdef EMU
DEV Duo duo(float a,float b){ return {(U8)__float_as_uint(a)|((U8)__float_as_uint(b)<<32)}; } DEV float at0(Duo a){ return __uint_as_float((U4)a.v); } DEV float at1(Duo a){ return __uint_as_float((U4)(a.v>>32)); }
DEV Duo add(Duo a,Duo b){ return duo(at0(a)+at0(b),at1(a)+at1(b)); } DEV Duo mul(Duo a,Duo b){ return duo(at0(a)*at0(b),at1(a)*at1(b)); } DEV Duo mad(Duo a,Duo b,Duo c){ return duo(__fmaf_rn(at0(a),at0(b),at0(c)),__fmaf_rn(at1(a),at1(b),at1(c))); }
#else
DEV Duo duo(float a,float b){ Duo r; asm("mov.b64 %0, {%1, %2};":"=l"(r.v):"f"(a),"f"(b)); return r; }
DEV float at0(Duo a){ float x,y; asm("mov.b64 {%0, %1}, %2;":"=f"(x),"=f"(y):"l"(a.v)); (void)y; return x; }
DEV float at1(Duo a){ float x,y; asm("mov.b64 {%0, %1}, %2;":"=f"(x),"=f"(y):"l"(a.v)); (void)x; return y; }
DEV Duo add(Duo a,Duo b){ Duo r; asm("add.rn.f32x2 %0, %1, %2;":"=l"(r.v):"l"(a.v),"l"(b.v)); return r; }
DEV Duo mul(Duo a,Duo b){ Duo r; asm("mul.rn.f32x2 %0, %1, %2;":"=l"(r.v):"l"(a.v),"l"(b.v)); return r; }
DEV Duo mad(Duo a,Duo b,Duo c){ Duo r; asm("fma.rn.f32x2 %0, %1, %2, %3;":"=l"(r.v):"l"(a.v),"l"(b.v),"l"(c.v)); return r; }
#endif
DEV Duo asduo(U4 a,U4 b){ return duo(__uint_as_float(a),__uint_as_float(b)); } DEV Duo twice(float a){ return duo(a,a); } DEV Duo swap(Duo a){ return duo(at1(a),at0(a)); } template<class T> DEV U4 pack(Duo a){ return pack<T>(at0(a),at1(a)); }
// ---- sums over a warp by exchanges between lanes: of 2 K numbers a lane keeps K, added to those of the lane X away (the lanes with bit X the upper ones)
#ifdef EMU
template<int K,int X> DEV void halve(float*v){ const int t=threadIdx.x; const bool up=t&X; for(int k=0;k<K;++k) emu_give[t][k]=up?v[k]:v[k+K]; warp_meet(); for(int k=0;k<K;++k) v[k]=(up?v[k+K]:v[k])+emu_give[t^X][k]; warp_meet(); }
#else
template<int K,int X> DEV void halve(float*v){ const bool up=threadIdx.x&X;
  UNROLL
  for(int k=0;k<K;++k){ const float give=up?v[k]:v[k+K]; v[k]=(up?v[k+K]:v[k])+__shfl_xor_sync(0xffffffffu,give,X); } }
#endif
#ifdef EMU
DEV float from_lane(float v,int X){ const int t=threadIdx.x; emu_give[t][0]=v; warp_meet(); const float r=emu_give[t^X][0]; warp_meet(); return r; }
#else
DEV float from_lane(float v,int X){ return __shfl_xor_sync(0xffffffffu,v,X); }
#endif
// every lane holds V numbers (8, 16 or 32); afterwards lane l * 32 / V holds the warp's sum of number l
template<int V> DEV float fold(float*v){ if(V==32) halve<16,16>(v),halve<8,8>(v),halve<4,4>(v),halve<2,2>(v),halve<1,1>(v); else if(V==16) halve<8,16>(v),halve<4,8>(v),halve<2,4>(v),halve<1,2>(v),v[0]+=from_lane(v[0],1); else halve<4,16>(v),halve<2,8>(v),halve<1,4>(v),v[0]+=from_lane(v[0],2),v[0]+=from_lane(v[0],1); return v[0]; }
// a lane's total: a sum (* 2^16, 64 bits) or a sum of squares (* 2^32, 96 bits). Chunks are rounded to whole numbers (to the nearest, halves to even) with 32-bit instructions: the card turns a float into a 64-bit number many times slower. A chunk whose squares reach 2^30 is marked
struct Tot{ U4 a,b,c,bad; };
DEV void add_sum(Tot&t,float s){ const float u=s*UP,h=rintf(u*9.5367431640625e-7f); const I8 m=(I8)(((U8)t.b<<32)|t.a)+(I8)(int)h*1048576+__float2int_rn(__fmaf_rn(h,-1048576.f,u)); t.a=(U4)(U8)m; t.b=(U4)((U8)m>>32); }
DEV void add_squares(Tot&t,float q){ const float c=truncf(q); add96(t.a,t.b,t.c,((U8)(U4)c<<32)|__float2uint_rn((q-c)*4294967296.f)); t.bad|=!(q<1073741824.f); }
// a warp's sums of G groups (v[0..G-1]) and of their squares (v[G..]), one place a lane, are folded and rounded once: a chunk is 32 places and the layers since the last time
template<int G> DEV void take_in(Tot&t,float*v){ const int l=threadIdx.x%32; const float s=fold<2*G>(v); if(l<16) add_sum(t,s); else add_squares(t,s);
  UNROLL
  for(int k=0;k<2*G;++k) v[k]=0; }
// a set of four warps hands its totals over to its square's table d: added up in one warp first. sc: 2 KB
template<int G> DEV void hand_over(Tot&t,uint4*sc,int bell,I8*d,int*over){ const int r=threadIdx.x%128,l=r%32,each=32/(2*G); meet(bell,128); sc[r]=make_uint4(t.a,t.b,t.c,t.bad); meet(bell,128);
  if(r<32&&r%each==0){ I8 s=0; U8 lo2=0,hi2=0; U4 bad=0; for(int w=0;w<4;++w){ const uint4 v=sc[w*32+r]; s+=(I8)(((U8)v.y<<32)|v.x); lo2+=v.x; hi2+=((U8)v.z<<32)|v.y; bad|=v.w; } d+=l%16/each*3; if(l>=16){ atomicAdd((U8*)d+1,lo2); atomicAdd((U8*)d+2,hi2); if(bad) atomicAdd(over,1); } else atomicAdd((U8*)d,(U8)s); }
  t={0,0,0,0}; meet(bell,128); }
// a lane's running sums and sums of squares of G groups. TWO: two channels of a group side by side, half the instructions and twice the registers
template<int G,bool TWO> struct Sums;
template<int G> struct Sums<G,true>{ Duo u[2*G];
  DEVX void clear(){
    UNROLL
    for(int k=0;k<2*G;++k) u[k]=twice(0.f); }
  template<int GN> DEVX void add16(int c,const float*q){ static_assert(GN%2==0,"two channels of a group");          // 16 numbers, the first of channel c; GN: channels a group
    UNROLL
    for(int k=0;k<16;k+=2){ const Duo x=duo(q[k],q[k+1]); const int n=(c+k)/GN; u[n]=add(u[n],x); u[G+n]=mad(x,x,u[G+n]); } }
  DEVX void in(Tot&t){ float v[2*G];
    UNROLL
    for(int k=0;k<2*G;++k) v[k]=at0(u[k])+at1(u[k]);
    take_in<G>(t,v); clear(); } };
template<int G> struct Sums<G,false>{ float v[2*G];
  DEVX void clear(){
    UNROLL
    for(int k=0;k<2*G;++k) v[k]=0; }
  template<int GN> DEVX void add16(int c,const float*q){
    UNROLL
    for(int k=0;k<16;++k){ const int n=(c+k)/GN; v[n]+=q[k]; v[G+n]=__fmaf_rn(q[k],q[k],v[G+n]); } }
  DEVX void in(Tot&t){ take_in<G>(t,v); } };
// ---- the first convolution of a focus net: 1 number a place and layer in, 16 out, 3 layers deep, 5x5, step 2 in the plane. X: 24 numbers a place (a zero, the layers, zeros).
// A region: 16 lines x 8 places of the answer, all layers in runs of 6. The 16 inputs of an instruction are the 8 layers a run needs at two of the 25 neighbours, so 13 instructions give 6 layers x 16 channels, and one weight table serves all runs.
// The input is split into four grids by odd and even line and place (18 x 10 each): every neighbour is only another start. All instructions of a run have the same place and width in the unit's memory, so they keep their order (PTX ISA 9.7.18.6.2).
// Two warps start instructions, every second run each (and so every second place of the ring): while one waits for its bells the unit works for the other
struct Lens{ int H,W,D,B,ry,rx,items; };
static const int GP5=768,RU5=6,N5=96,Q5=13,A5=4*GP5*16,B5=Q5*2*N5*16,G5=4,SETS5=4,L5=4,LW5=8,BUF5=3,TH5=(SETS5*4+2+LW5)*32,BELLS5=2*BUF5+2*L5,ALL5=BUF5*A5+B5+SETS5*2048+BELLS5*8+16;
DEV int grid5(int y,int x){ const int py=y&1,px=x&1; return (py*2+px)*180+((y-py)/2+1)*10+(x-px)/2+1; }                 // where input place (y, x) of a region lies, y from -2 to 32, x from -2 to 16
DEV int near5(int j){ if(j>24) j=24; if(j<9) return grid5(j/3*2-2,j%3*2-2); j-=9; if(j<6) return grid5(j/2*2-2,j%2*2-1); j-=6; if(j<6) return grid5(j/3*2-1,j%3*2-2); j-=6; return grid5(j/2*2-1,j%2*2-1); }          // the 25 neighbours in the order they lie; lens() in down.py has the same order
template<class T> __global__ void __launch_bounds__(TH5,1) stem5(Lens l,const uint4*__restrict__ X,const uint4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  SHM(shm) static const int RW=SETS5*4; const int t=threadIdx.x,w=t/32,l32=t%32,sqr=l.rx*l.ry,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),NI=i1-i0,NJ=NI*4;
  char*const B=shm+BUF5*A5; uint4*const sc=(uint4*)(B+B5); U8*const bar=(U8*)(sc+SETS5*128),*const full=bar,*const empty=full+BUF5,*const ready=empty+BUF5,*const freed=ready+L5; U4*const tmp=(U4*)(freed+L5);
  if(w==RW){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<BUF5;++k){ bar_new(full+k,LW5); bar_new(empty+k,2); } for(int k=0;k<L5;++k){ bar_new(ready+k); bar_new(freed+k,4); } } }
  static_assert(SETS5==4&&L5==4,"a set a run, and a place of the ring a run"); for(int k=t;k<B5/16;k+=TH5) ((uint4*)B)[k]=V[k]; to_unit(); __syncthreads();
  if(w<RW){ const int set=w/4,row=w%4*32+l32,HW=l.H*l.W,u1=min(RU5,l.D-set*RU5); const U4 col=*tmp+((U4)(w%4*32)<<16)+(U4)set*N5; Tot a={0,0,0,0}; Sums<G5,true> m; m.clear(); int s=i0/sqr,yy=i0%sqr/l.rx*16,xx=i0%sqr%l.rx*8;          // ---- readers: every lane one place, 16 channels of every layer of a run; a set of four warps for each of the four runs (and so for one place of the ring)
    for(int j=0;j<NI;++j){ const int n=j*4+set,sl=n%L5,s0=s; uint4*y=Y+((size_t)((U4)(s*l.D+set*RU5)*HW)+(U4)((yy+row/8)*l.W+xx+row%8))*2; if((xx+=8)==l.W){ xx=0; if((yy+=16)>=l.H) yy=0,++s; }
      if(w%4==0&&set<2) MARK(2,j*2+set,0); ring(ready+sl,n/L5); unit_seen(); if(w%4==0&&set<2) MARK(2,j*2+set,1);
      for(int u=0;u<u1;u+=2){ const bool both=u+1<u1; float f[32]; tm_read<16>(f,col+u*16); if(both) tm_read<16>(f+16,col+u*16+16); tm_ready(); if(u+2>=u1){ unit_free(); warp_meet(); if(l32==0) bar_arrive(freed+sl); if(w%4==0&&set<2) MARK(2,j*2+set,2); }
        UNROLL
        for(int v=0;v<2;++v) if(v==0||both){ const float*const g=f+v*16; U4 d[8];
          UNROLL
          for(int k=0;k<8;++k) d[k]=pack<T>(g[2*k],g[2*k+1]);
          put32(y,d); y+=HW*2;
          m.template add16<16/G5>(0,g); } }
      m.in(a); if(w%4==0&&set<2) MARK(2,j*2+set,3); if(j+1==NI||s!=s0) hand_over<G5>(a,sc+set*128,1+set,P+(size_t)s0*G5*3,over+s0); } }
  else if(w<RW+2){ const U4 col=*tmp; for(int n=w-RW;n<NJ;n+=2){ const int j=n/4,r=n%4,sl=n%L5,bu=j%BUF5; MARK(1,n,0); ring(full+bu,j/BUF5); MARK(1,n,1); if(n>=L5){ ring(freed+sl,n/L5-1); unit_seen(); } MARK(1,n,2);          // ---- starters
      if(elect()){ const U8 A=matrix(shm+(bu*4+r)*GP5*16,0,10*16),Be=matrix(B,N5*16,128); const U4 to=col+sl*N5,id=order<T>(min(RU5,l.D-r*RU5)*16);
        UNROLL
        for(int q=0;q<Q5;++q) unit(to,A+(U8)near5(2*q)+((U8)(near5(2*q+1)-near5(2*q))<<16),Be+(U8)(q*2*N5),id,q>0);
        bar_after(ready+sl); if(r>=2) bar_after(empty+bu); } MARK(1,n,3); }
    for(int n=max(NJ-L5,0);n<NJ;++n) if(n%2==w-RW) ring(freed+n%L5,n/L5); meet(7,64); if(w==RW) tm_give(col,512); }
  else{ static const int KL=GP5/(LW5*32),ST=LW5*512; const int lw=w-RW-2,H=l.H*2,W=l.W*2; const U4 sb=fixed_at(shm)+(lw*32+l32)*16; int loc[KL]; U4 v[KL][12];          // ---- loaders: a lane takes every 256th place of the grids; its 24 numbers, 32-bit word by word, go to the four runs
    auto spot=[&](int k,int&y,int&x){ const int e=(lw+LW5*k)*32+l32,c=e/180,r=e%180; y=2*(r/10-1)+(c>>1); x=2*(r%10-1)+(c&1); return e<720&&y<33&&x<17; };
    UNROLL
    for(int k=0;k<KL;++k){ int y,x; spot(k,y,x); loc[k]=(y*W+x)*3; }
    struct At{ size_t base; U4 in; }; auto look=[&](int i){ const int s=i/sqr,r0=i%sqr,y0=r0/l.rx*32,x0=r0%l.rx*16; At a; a.base=((size_t)((U4)s*H+y0)*W+x0)*3; a.in=0;
      UNROLL
      for(int k=0;k<KL;++k){ int y,x; const bool ok=spot(k,y,x); y+=y0; x+=x0; a.in|=(U4)(ok&&y>=0&&x>=0&&y<H&&x<W)<<k; } return a; };
    auto load=[&](const At&a,int k){ if(a.in>>k&1){ const uint4*const from=X+(I8)a.base+loc[k];
        UNROLL
        for(int c=0;c<3;++c){ const uint4 g=from[c]; v[k][4*c]=g.x; v[k][4*c+1]=g.y; v[k][4*c+2]=g.z; v[k][4*c+3]=g.w; } }
      else
        UNROLL
        for(int c=0;c<12;++c) v[k][c]=0; };
    { const At a=look(i0);
      UNROLL
      for(int k=0;k<KL;++k) load(a,k); }
    for(int j=0;j<NI;++j){ const int bu=j%BUF5; At nx; nx.in=0; nx.base=0; if(j+1<NI) nx=look(i0+j+1); if(lw==0) MARK(0,j,1); if(j>=BUF5) ring(empty+bu,j/BUF5-1); if(lw==0) MARK(0,j,2); const U4 to=sb+bu*A5;
      UNROLL
      for(int k=0;k<KL;++k){ const U4*const g=v[k]; sh_put(to,k*ST,make_uint4(g[0],g[1],g[2],g[3])); sh_put(to,k*ST+GP5*16,make_uint4(g[3],g[4],g[5],g[6])); sh_put(to,k*ST+2*GP5*16,make_uint4(g[6],g[7],g[8],g[9])); sh_put(to,k*ST+3*GP5*16,make_uint4(g[9],g[10],g[11],0)); load(nx,k); }          // and at once the next region's
      if(lw==0) MARK(0,j,3); to_unit(); warp_meet(); if(l32==0) bar_arrive(full+bu); if(lw==0) MARK(0,j,4); } } }
// H, W: of the answer. V: lens() in down.py; Y: (B * D, H, W, 16) 16-bit numbers; P: whole-number sums as in ten.cu
extern "C" int stem5x(ST q,int half,int B,int H,int W,int D,int G,const void*X,const void*V,void*Y,I8*P,int*over){ if(H%16||W%8||D<19||D>22||G!=G5) return -1; const Lens l={H,W,D,B,H/16,W/8,B*(H/16)*(W/8)};
  return launch(half?stem5<HF>:stem5<BF>,min(units(),l.items),TH5,ALL5,q,l,(const uint4*)X,(const uint4*)V,(uint4*)Y,P,over); }
// ---- a 3x3x3 convolution with step 2 in the plane, and step SD (1 or 2) in depth, as one flow: average and bend (SiLU) on the way in, multiply on the matrix unit, round once, write, take the averages of the unrounded answers.
// A region: 16 lines x 8 places of the answer, all layers. A step brings 16 channels of one input layer: 33 lines x 17 places, even lines before odd ones and even places before odd ones, so every one of the nine neighbours is only another start.
// Three trades work on the same buffers one after the other: four warps send for the numbers (straight into the buffer, AH steps ahead), GB gangs of BW warps average and bend them where they lie, two warps start the unit.
// What is added in the unit's memory keeps its order only between instructions with the same start and width (PTX ISA 9.7.18.6.2). So:
//   WIDE (SD=1): every input layer z has a window of its own, with its shares of the answers z-1, z and z+1 side by side; the readers add up the three shares of an answer.
//   otherwise: every answer layer has its own place, and an input layer takes one instruction for each answer it goes to.
// The windows form a ring with a bell each way. SD=1: layer after layer, all channels; all weights lie in shared memory.
// SD=2: 16 channels after 16 channels, all layers each: first the odd input layers z (they give (z-1)/2 and (z+1)/2), then the even ones (z/2); the weights run past in two buffers, brought by a warp of their own
struct Lay{ U4 layer,place,block; };                                            // in pieces of 16 bytes: from a layer, a place, 16 channels to the next
struct Shrink{ int H,W,B,Ga,Gb,ry,rx,items,qs,list; U4 none,last; Lay x,y; };    // H, W: of the answer; qs: so many squares a block sees at most; list: bytes of its list of steps; none: 0; last: the last place of the input (in bytes)
static const int HAD=576*16,NAD=2*HAD;                                          // a buffer: 561 places and 15 empty ones, 8 channels; the other 8 channels
DEV int near9(int q){ const int dy=q/3,dx=q%3; return (dy==1?0:dy==0?16:17)*17+(dx==1?0:dx==0?8:9); }
// eight numbers averaged and bent, y / (1 + e^-y). They come as y' = A y with A = -1 / ln 2, so that e^-y is 2^y' without another multiplication, and A goes into the divisor, where it costs nothing: y / (1 + e^-y) = y' / (A (1 + 2^y')).
// Two numbers share one division, which goes at half the speed of 2^x: with p, q their powers of two and r = 1 / (A (1 + p) (1 + q)) the answers are y1' r (1 + q) and y2' r (1 + p). All side by side, because the special results take long to come.
// Where (1 + p) (1 + q) comes near the largest float (only if a y lies below -40), r would vanish: `most` keeps the divisor farthest from 0, and whoever finds it beyond FAR has the numbers worked out again with bend8far: such pairs with a division for each number, which is right for every finite y, all others as before (a place outside the picture may bring a neighbour's far number and must not change a digit of the others).
// The divisors are compared as whole numbers: of negative floats the one farthest from 0 is the largest, and what is no number at all (inf * 0, where y1 < -88 stands beside y2 > 87) is larger still; a float's minimum would pass it over
static const float A2=-1.44269504f,FAR=-1e36f; DEV int bits(float x){ return (int)__float_as_uint(x); }
// Channel 0 shares with 2, 1 with 3 and so on: so everything goes two numbers at a time
DEV Duo two(Duo y){ return duo(two(at0(y)),two(at1(y))); } DEV Duo both(Duo p,Duo q){ const Duo c=mad(p,twice(A2),twice(A2)); return mad(c,q,c); } DEV Duo over(Duo d){ return duo(over1(at0(d)),over1(at1(d))); }
template<class T> DEV uint4 bend8(const U4*w,const Duo*a,const Duo*e,int&most){ Duo y[4],p[4],d[2];          // a, e: scales and shifts of two channels each
  UNROLL
  for(int j=0;j<4;++j) y[j]=mad(a[j],duo(lo<T>(w[j]),hi<T>(w[j])),e[j]);
  UNROLL
  for(int j=0;j<4;++j) p[j]=two(y[j]);
  d[0]=both(p[0],p[1]); d[1]=both(p[2],p[3]); most=max(max(most,bits(at0(d[0]))),bits(at1(d[0]))); most=max(max(most,bits(at0(d[1]))),bits(at1(d[1]))); d[0]=over(d[0]); d[1]=over(d[1]);
  UNROLL
  for(int j=0;j<4;++j){ const Duo u=mul(y[j],d[j/2]); y[j]=mad(u,p[j^1],u); }
  return make_uint4(pack<T>(y[0]),pack<T>(y[1]),pack<T>(y[2]),pack<T>(y[3])); }
DEV bool far_off(int most){ return most>bits(FAR); }
// w: eight numbers; at: where their scales and shifts lie in shared memory. A function of its own, that is called: its registers must not press the ordinary path's numbers onto the stack
#ifdef EMU
#define RARELY static
#else
#define RARELY static __device__ __noinline__
#endif
template<class T> RARELY uint4 bend8far(uint4 w,U4 at){ const U4 g[4]={w.x,w.y,w.z,w.w}; U4 r[4]; Duo y[4],p[4];
  UNROLL
  for(int j=0;j<4;++j){ const uint4 s=sh_get(at,j*16); y[j]=mad(asduo(s.x,s.y),duo(lo<T>(g[j]),hi<T>(g[j])),asduo(s.z,s.w)); p[j]=two(y[j]); }
  UNROLL
  for(int j=0;j<4;++j){ const Duo d=both(p[j&~1],p[j|1]),u=mul(y[j],over(d)),v=mad(u,p[j^1],u); const float a=at0(y[j])*(1/A2)*over1(1+at0(p[j])),b=at1(y[j])*(1/A2)*over1(1+at1(p[j])); r[j]=pack<T>(far_off(bits(at0(d)))?a:at0(v),far_off(bits(at1(d)))?b:at1(v)); }
  return make_uint4(r[0],r[1],r[2],r[3]); }
// SETS sets of four warps read, each its share of the channels; GB gangs of BW warps load and bend, each every GB-th step; ST warps start the unit. AHEAD: 1 a gang asks for its next step before it bends this one, 0 when this one is done
template<int N,int Gb,int SD,int CI,int D,int SETS,int GB,int BW,int BUF,int ST,bool WIDE,int AHEAD> struct PlanD{ static const bool FAT=N==256; static const int WG=FAT?6:2,Do=SD==1?D:D/2,S=D*CI,NW=WIDE?3*N:N,L0=512/NW>8?8:512/NW,L=L0/ST*ST,RW=SETS*4,TH=(RW+GB*BW+ST+(SD==2))*32,PC=N*288,WB=(FAT?2:SD==1?3*CI:3)*PC,TAB=(BUF*NAD+WB+SETS*2048+127)/128*128,BELLS=2*BUF+2*WG+2*L;
  static_assert(BUF>GB&&(WIDE&&ST==2?BUF%2==0&&BUF>=2*GB:ST==1)&&L>=(WIDE?3:2)&&TH<=1024&&Gb%SETS==0&&N/16%SETS==0,"every bell must be seen by the same warps each time it rings, and a block has 32 warps at most"); static_assert(2+SETS<=7,"named barriers: 1 the gangs, then the sets of readers, 7 the starters"); };
struct Walk{ int s,y,x; };                                                      // a region: its square, first line and place (of the answer); on(): the next one
DEV Walk walk(const Shrink&l,int i){ const int sqr=l.rx*l.ry,r=i%sqr; return {i/sqr,r/l.rx*16,r%l.rx*8}; }
DEV void on(const Shrink&l,Walk&p){ if((p.x+=8)==l.W){ p.x=0; if((p.y+=16)>=l.H) p.y=0,++p.s; } }
template<class T,int N,int Gb,int SD,int CI,int D,int SETS,int GB,int BW,int BUF,int ST,bool WIDE,int AHEAD> __global__ void __launch_bounds__(PlanD<N,Gb,SD,CI,D,SETS,GB,BW,BUF,ST,WIDE,AHEAD>::TH,1) down(Shrink l,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  typedef PlanD<N,Gb,SD,CI,D,SETS,GB,BW,BUF,ST,WIDE,AHEAD> G; SHM(shm) static const bool FAT=G::FAT; static const int Do=G::Do,S=G::S,NW=G::NW,L=G::L,PC=G::PC,WG=G::WG,BK=N/16,RW=G::RW,W2=RW+GB*BW,C=CI*16; const int t=threadIdx.x,w=t/32,l32=t%32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),NI=i1-i0;
  char*const B=shm+BUF*NAD,*const Q=B+G::WB; uint4*const todo=(uint4*)(shm+G::TAB); float*const ab=(float*)(shm+G::TAB+l.list); float2*const sh=(float2*)(shm+G::TAB+l.list+l.qs*C*8); U8*const bar=(U8*)(sh+l.qs*l.Ga),*const full=bar,*const empty=full+BUF,*const wgot=empty+BUF,*const wused=wgot+WG,*const done=wused+WG,*const freed=done+L; U4*const tmp=(U4*)(freed+L);
  auto step=[&](U4 u,int&z,int&c){ if(SD==1){ z=u/CI; c=u%CI; } else{ c=u/D; const int v=u%D; z=FAT?(v<D/2?2*v:2*(v-D/2)+1):v<D/2?2*v+1:2*(v-D/2); } };
  auto spot=[&](int e,int&y,int&x){ const int li=e/17,pi=e%17; y=li<16?2*li:2*(li-16)-1; x=pi<8?2*pi:2*(pi-8)-1; return e<561; };          // which input place of the region (line -1 to 31, place -1 to 15) lies at e
  if(w==W2){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<BUF;++k){ bar_new(full+k,BW); bar_new(empty+k,WIDE?1:ST); } for(int k=0;k<WG;++k){ bar_new(wgot+k); bar_new(wused+k); } for(int k=0;k<L;++k){ bar_new(done+k); bar_new(freed+k,RW); } } }
  __syncthreads();
  if(w>=RW&&w<W2){ static const int K=18/BW,V=AHEAD?2:1,NB=GB*BW*32; static_assert(18%BW==0,"576 places, 32 a warp"); const int gang=(w-RW)/BW,bw=(w-RW)%BW,NS=NI*S,r=t-RW*32; const U4 sb=fixed_at(shm)+(bw*32+l32)*16,list=fixed_at(todo);
    // ---- gangs load, average and bend: a lane all 16 channels of every BW * 32nd place, so that a warp loads neighbouring places and fills whole lines of shared memory. (Copies straight into shared memory wait for nothing, but every 16 bytes that arrive take it a clock: together that is as long as the whole step)
    // What a step needs is worked out once, by all of them, and lies in a list: x: where its layer and channels begin in X, in bytes; y: where the scales of its channels lie in shared memory; z: its buffer; w: its bells, and which sides of the region hang over the picture
    static const U4 TOP=1u<<18,LEFT=1u<<19,END=1u<<20; auto entry=[&](int n){ const int i=min(n,NS-1),u=i%S,bu=n%BUF; const Walk p=walk(l,i0+i/S); int z,c; step(u,z,c); const U4 at=(U4)(p.s*D+z)*l.x.layer+(U4)c*l.x.block+(U4)(p.y*4*l.W+p.x*2)*l.x.place;
      return make_uint4(at*16,where(ab)+(p.s-i0/(l.rx*l.ry))*C*8+c*128,(U4)(bu*NAD),bell_word(where(full+bu),n/BUF)|(p.y==0?TOP:0)|(p.x==0?LEFT:0)|(p.y+16>l.H?END:0)); };
    U4 v[V][8*K],scales[V]; int loc[K]; Duo a[4],e[4];
    UNROLL
    for(int k=0;k<K;++k){ int y,x; if(!spot((bw+BW*k)*32+l32,y,x)) y=x=0; loc[k]=(y*2*l.W+x)*(int)l.x.place*16; }
    auto send=[&](int A,uint2 d,U4 none){ scales[A]=d.y;          // places outside the picture bring anything and become zeros later
      UNROLL
      for(int k=0;k<K;++k) get32(v[A]+8*k,(const uint4*)((const char*)X+(U8)min(d.x+none+(U4)loc[k],l.last))); };
    { const uint4 d=entry(gang); send(0,make_uint2(d.x,d.y),0); }
    for(int n=r;n<NS+GB;n+=NB) todo[n]=entry(n);          // (the last ones, for steps that don't exist, are never worked on)
    { const int s0=i0/(l.rx*l.ry),q=(i1-1)/(l.rx*l.ry)-s0+1;          // scale and shift of every channel, for all the squares this block will see: of two channels both scales, then both shifts
      for(int g=r;g<q*l.Ga;g+=NB){ float f,m; finish(Px+((size_t)s0*l.Ga+g)*3,o.N,o.cv,o.cm,o.eps,f,m); sh[g]=make_float2(f,m); } meet(1,NB);
      for(int c=r;c<q*C;c+=NB){ float a,e; line(sh+c/C*l.Ga,o,C/l.Ga,c%C,a,e); ab[(c&~1)*2+(c&1)]=a*A2; ab[(c&~1)*2+2+(c&1)]=e*A2; } meet(1,NB); }
    for(int n=gang;n<NS;)
      UNROLL
      for(int A=0;A<V;++A,n+=GB) if(n<NS){ U4 none=0; const uint2 my=sh_two(list,n*16+8); if(bw==0) MARK(0,n,0);
        UNROLL
        for(int k=0;k<K;++k) none|=v[A][8*k];          // the numbers of this step have to be there before the next ones are sent for: otherwise they'd hold the warp's few scoreboards together, and the bending would wait for the card's memory. l.none is 0, which the compiler doesn't know
        none&=l.none; const U4 to=sb+my.x+none,bell=my.y&BELL; if(AHEAD) send(1-A,sh_two(list,(n+GB)*16),none); if(bw==0) MARK(0,n,1);
        ring_at(bell+BUF*8,my.y); if(bw==0) MARK(0,n,2); int most=-2147483647-1; auto scale=[&](int h){
          UNROLL
          for(int j=0;j<4;++j){ const uint4 q=sh_get(scales[A],h*64+j*16); a[j]=asduo(q.x,q.y); e[j]=asduo(q.z,q.w); } };
        UNROLL
        for(int h=0;h<2;++h){ scale(h);
          UNROLL
          for(int k=0;k<K;++k) sh_put(to,h*HAD+k*BW*512,bend8<T>(v[A]+8*k+4*h,a,e,most)); }
        if(__builtin_expect(far_off(most)|(my.y&(TOP|LEFT|END))!=0,0)){          // what seldom happens
          if(far_off(most))
            UNROLL
            for(int h=0;h<2;++h)
              UNROLL
              for(int k=0;k<K;++k){ const U4*const g=v[A]+8*k+4*h; sh_put(to,h*HAD+k*BW*512,bend8far<T>(make_uint4(g[0],g[1],g[2],g[3]),scales[A]+h*64)); }
          for(int k=0;k<K;++k){ int y,x; if(spot((bw+BW*k)*32+l32,y,x)&&((y<0&&(my.y&TOP))||(x<0&&(my.y&LEFT))||(y>=16&&(my.y&END)))) sh_put(to,k*BW*512,make_uint4(0,0,0,0)),sh_put(to,HAD+k*BW*512,make_uint4(0,0,0,0)); } }          // places outside the picture are zeros
        if(bw==0) MARK(0,n,3); to_unit(); warp_meet(); if(l32==0) arrive_at(bell); if(bw==0) MARK(0,n,4); if(!AHEAD) send(0,sh_two(list,(n+GB)*16),0); } }
  else if(w<RW){                                                                // ---- readers: every lane one place of the answer; a set of four warps takes BR of the BK blocks of 16 channels
    static const int GN=N/Gb,GS=Gb/SETS,BR=BK/SETS,TW=WIDE||BR%2||GS>=8||G::TH>768?1:2; const int set=w/4,row=w%4*32+l32; const U4 col=*tmp+((U4)(w%4*32)<<16); Tot a={0,0,0,0}; Sums<GS,GS<=8> m; m.clear(); Walk p=walk(l,i0);          // GS: groups a set
    for(int g=0,j=0;j<NI;++j){ const int s=p.s,yr=p.y+row/8; const bool in=yr<l.H; uint4*y=Y+((size_t)((U4)(s*Do)*l.y.layer)+(U4)(yr*l.W+p.x+row%8)*l.y.place); on(l,p);
      for(int e=0;e<Do;++e,++g,y+=l.y.layer){ if(w==0) MARK(2,g,0); if(!WIDE||e==0) ring(done+g%L,g/L); if(WIDE&&e+1<Do) ring(done+(g+1)%L,(g+1)/L); unit_seen(); if(w==0) MARK(2,g,1); const U4 c0=col+g%L*NW+(WIDE?N:0),c1=col+(g+L-1)%L*NW+2*N,c2=col+(g+1)%L*NW;
        UNROLL
        for(int b=0;b<BR;b+=TW){ float f[TW*16]; const int cb=(set*BR+b)*16;
            UNROLL
            for(int v=0;v<TW;++v) tm_read<16>(f+v*16,c0+cb+v*16);
            if(WIDE){ float q[16]; if(e>0){ tm_read<16>(q,c1+cb); tm_ready();
                UNROLL
                for(int k=0;k<16;++k) f[k]+=q[k]; }
              if(e+1<Do){ tm_read<16>(q,c2+cb); tm_ready();
                UNROLL
                for(int k=0;k<16;++k) f[k]+=q[k]; } }
            else tm_ready();
            if(b+TW>=BR){ unit_free(); warp_meet(); if(l32==0){ if(!WIDE||e+1==Do) bar_arrive(freed+g%L); if(WIDE&&e>0) bar_arrive(freed+(g+L-1)%L); } if(w==0) MARK(2,g,2); }
            if(in)
              UNROLL
              for(int v=0;v<TW;++v){ const float*const q=f+v*16; U4 d[8];
                UNROLL
                for(int k=0;k<8;++k) d[k]=pack<T>(q[2*k],q[2*k+1]);
                put32(y+(set*BR+b+v)*l.y.block,d);
                m.template add16<GN>((b+v)*16,q); } }
        if(e+1==Do) m.in(a); if(w==0) MARK(2,g,3); }
      if(j+1==NI||p.s!=s) hand_over<GS>(a,(uint4*)(Q+set*2048),2+set,P+((size_t)s*Gb+set*GS)*3,over+s); } }
  else if(w<W2+ST){ const U4 col=*tmp; const int me=w-W2;                       // ---- ST warps start the instructions, each for every ST-th window (and so always the same places of the ring): while one waits the unit works for the other
    if(SD==1){ if(me==0&&elect()){ bring_expect(wgot,CI*3*PC);
        UNROLL
        for(int c=0;c<CI;++c) bring(B+c*3*(size_t)PC,(const char*)V+c*3*(size_t)PC,3*PC,wgot); } ring(wgot,0); }
    if(WIDE) for(int g=me;g<NI*D;g+=ST){ const int sl=g%L; const U4 to=col+sl*NW; MARK(1,g*CI,0); if(g>=L){ ring(freed+sl,g/L-1); unit_seen(); } MARK(1,g*CI,1);
        UNROLL
        for(int c=0;c<CI;++c){ const int n=g*CI+c,bu=n%BUF; ring(full+bu,n/BUF); if(c==0) MARK(1,g*CI,2);
          if(elect()){ const U8 A=matrix(shm+bu*NAD,HAD,17*16),Be=matrix(B+c*3*(size_t)PC,3*N*16,128); const U4 id=order<T>(NW);
            UNROLL
            for(int q=0;q<9;++q) unit(to,A+(U8)near9(q),Be+(U8)(q*6*N),id,q>0||c>0);
            bar_after(empty+bu); if(c==CI-1) bar_after(done+sl); } } MARK(1,g*CI,3); }
    else if(FAT) for(int j=0,G_=0,n=0;j<NI;++j) for(int c=0;c<CI;++c,n+=4){          // 256 answers: the weights of one input layer and 16 channels are 72 KB, so they run past in groups of three neighbours. Answer 0 takes layers 0, 1; answer 1 takes 2, 3, 1: first both middle layers, then both upper ones, then the lower one
        for(int ph=0;ph<3;++ph) for(int e=ph==2;e<2;++e){ const int m=n+(ph==0?e:ph==1?2+e:2),bu=m%BUF,g=j*2+e; const bool first=c==0&&ph==0; if(e==0&&ph==0) MARK(1,n/4,0); if(ph<2) ring(full+bu,m/BUF); if(first&&j>0){ ring(freed+g%L,g/L-1); unit_seen(); } if(e==0&&ph==0) MARK(1,n/4,1);
            for(int r=0;r<3;++r){ const int G=G_+r; if(e==0||ph==2) ring(wgot+G%WG,G/WG);
              if(elect()){ const U8 A=matrix(shm+bu*NAD,HAD,17*16),Be=matrix(B+G%WG*(size_t)(6*N*16),N*16,128); const U4 id=order<T>(N);
                UNROLL
                for(int k=0;k<3;++k) unit(col+e*N,A+(U8)near9(r*3+k),Be+(U8)(k*2*N),id,r+k>0||!first);
                if(e==1) bar_after(wused+G%WG); } }
            if(elect()){ if(ph!=1||e==1) bar_after(empty+bu); if(c==CI-1&&(ph==1&&e==0||ph==2)) bar_after(done+g%L); }
            if(e==1) G_+=3; }
        MARK(1,n/4,2); }
    else{ int n=0; for(int j=0;j<NI;++j) for(int u=0;u<S;++u,++n){ int z,c; step(u,z,c); const int g0=j*Do,bu=n%BUF; const bool odd=SD==2&&(z&1);          // this layer goes to the answers za..zb
          const int za=SD==1?max(z-1,0):z/2,zb=SD==1?min(z+1,D-1):odd?min(z/2+1,Do-1):z/2,p=j*2*CI+u/(D/2),wide=SD==1?3:odd?2:1; MARK(1,n,0);
          if(SD==2&&u%(D/2)==0) ring(wgot+(p&1),p>>1);
          ring(full+bu,n/BUF); MARK(1,n,1); U4 fresh=0;                         // an answer's first number replaces what stands there
          for(int e=za;e<=zb;++e) if(c==0&&(SD==1?z==max(e-1,0):odd&&z==max(2*e-1,1))){ const int g=g0+e; fresh|=1u<<(e-za); if(g>=L){ ring(freed+g%L,g/L-1); unit_seen(); } }
          if(elect()){ const U8 A=matrix(shm+bu*NAD,HAD,17*16),Be=matrix(SD==1?B+c*3*(size_t)PC:B+(odd?0:2*(size_t)PC),wide*N*16,128); const U4 id=order<T>(N); U4 to[3]; U8 bb[3];
            UNROLL
            for(int v=0;v<3;++v){ const int e=za+v; to[v]=col+(g0+e)%L*N; bb[v]=Be+(U8)((SD==1?e-z+1:e-z/2)*N); }
            UNROLL
            for(int q=0;q<9;++q){ const U8 aq=A+(U8)near9(q); unit_first(to[0],aq,bb[0]+(U8)(q*2*wide*N),id,q>0||!(fresh&1)); if(zb>za) unit_again(to[1],aq,bb[1]+(U8)(q*2*wide*N),id,q>0||!(fresh&2)); if(zb>za+1) unit_again(to[2],aq,bb[2]+(U8)(q*2*wide*N),id,q>0||!(fresh&4)); }
            for(int e=za;e<=zb;++e) if(c==CI-1&&z==(SD==1?min(e+1,D-1):2*e)) bar_after(done+(g0+e)%L);
            bar_after(empty+bu); if(SD==2&&u%(D/2)==D/2-1) bar_after(wused+(p&1)); } MARK(1,n,2); } }
    const int NG=NI*Do; for(int g=max(NG-L,0);g<NG;++g) if(g%ST==me) ring(freed+g%L,g/L); if(ST>1) meet(7,ST*32); if(me==0) tm_give(col,512); }
  else if(FAT) for(int G=0;G<NI*CI*9;++G){ static const int z=6*N*16; if(G>=WG) ring(wused+G%WG,G/WG-1); if(elect()){ bring_expect(wgot+G%WG,z); bring(B+G%WG*(size_t)z,(const char*)V+(size_t)(G%(CI*9))*z,z,wgot+G%WG); } }          // ---- one brings the weights
  else for(int p=0;p<NI*2*CI;++p){ if(p>=2) ring(wused+(p&1),(p>>1)-1); if(elect()){ const int r=p%(2*CI),z=(r&1?1:2)*PC; bring_expect(wgot+(p&1),z); bring(B+(p&1)*2*(size_t)PC,(const char*)V+(size_t)(r/2*3+(r&1)*2)*PC,z,wgot+(p&1)); } } }          // ---- one brings the weights
template<class T,int N,int Gb,int SD,int CI,int D,int SETS,int GB,int BW,int BUF,int ST,bool WIDE,int AHEAD> static int down_(cudaStream_t q,const Shrink&l,const Norm&o,const void*X,const I8*Px,const void*V,void*Y,I8*P,int*over){ typedef PlanD<N,Gb,SD,CI,D,SETS,GB,BW,BUF,ST,WIDE,AHEAD> G; const int sqr=l.rx*l.ry; if(l.Gb!=Gb) return -1; Shrink k=l; int nb=0; size_t n=0;
  // a block's list of steps lies in shared memory, so it can take only so many regions (256 answers: 9, 64 answers: 7): with more, two or more rounds of blocks
  for(int m=1;;++m){ nb=min(units()*m,l.items); const int most=(l.items+nb-1)/nb; k.qs=min(l.B,(most+sqr-2)/sqr+1); k.list=((most*G::S+GB)*16+127)/128*128; n=(size_t)G::TAB+k.list+(size_t)k.qs*(CI*16+l.Ga)*8+G::BELLS*8+16; if(n<=232448) break; if(nb==l.items) return -1; }
  return launch(down<T,N,Gb,SD,CI,D,SETS,GB,BW,BUF,ST,WIDE,AHEAD>,nb,G::TH,n,q,k,o,(const uint4*)X,Px,(const uint4*)V,(uint4*)Y,P,over); }
// H, W: of the answer (half of the input's); D input layers, C channels in, CO out, sd: step in depth. way: +1 X lies in blocks of 16 channels, +2 Y (otherwise one layer a picture, a place's channels side by side). kind: 0 (others only for measuring). V: shrink() in down.py. -1: not a layer this step can do
extern "C" int downx(ST q,int half,int way,int kind,int B,int H,int W,int D,int C,int CO,int sd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,void*Y,I8*P,int*over){ const I8 bytes=(I8)B*D*4*H*W*C*2; if(H%8||W%8||C%Ga||CO%Gb||bytes>>32) return -1; Shrink l={H,W,B,Ga,Gb,(H+15)/16,W/8,0,0,0,0,0,{0,0,0},{0,0,0}}; l.items=B*l.ry*l.rx;
  auto lay=[&](bool blocks,int c,U4 hw){ Lay a; a.place=blocks?2:c/8; a.block=blocks?2*hw:2; a.layer=hw*(c/8); return a; }; l.x=lay(way&1,C,(U4)4*H*W); l.last=(U4)(bytes-32); l.y=lay(way&2,CO,(U4)H*W);
  Norm o; o.G=Ga; o.N=(I8)4*H*W*D*(C/Ga); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0;
#ifndef SHAPE
#define SHAPE 0                                                                 // 1..5: only this one of the convolutions below (so that they can be compiled side by side), 0: all
#endif
#define GOES(...) return half?down_<HF,__VA_ARGS__>(q,l,o,X,Px,V,Y,P,over):down_<BF,__VA_ARGS__>(q,l,o,X,Px,V,Y,P,over)
#ifdef MORE                                                                     // two more ways to share out the work for each, in float16 only, to be timed against kind 0
#define ALSO(k,...) case k: if(half) return down_<HF,__VA_ARGS__>(q,l,o,X,Px,V,Y,P,over); return -1;
#else
#define ALSO(...)
#endif
  // (after answers, groups, step in depth, blocks of 16 channels, layers:) SETS GB BW BUF ST WIDE AHEAD
#if SHAPE==0||SHAPE==1
  if(sd==1&&D==21&&C==16&&CO==32) switch(kind){ case 0: GOES(32,8,1,1,21, 1,3,6,8,1,false,0); ALSO(1, 32,8,1,1,21, 1,2,9,8,1,false,0) ALSO(2, 32,8,1,1,21, 1,1,18,6,1,false,1) }
#endif
#if SHAPE==0||SHAPE==2
  if(sd==1&&D==21&&C==32&&CO==48) switch(kind){ case 0: GOES(48,8,1,2,21, 1,2,9,6,1,false,0); ALSO(1, 48,8,1,2,21, 1,3,6,7,1,false,0) ALSO(2, 48,8,1,2,21, 1,1,18,6,1,false,1) }
#endif
#if SHAPE==0||SHAPE==3
  if(sd==1&&D==21&&C==48&&CO==64) switch(kind){ case 0: GOES(64,8,1,3,21, 1,2,9,3,1,false,0); ALSO(1, 64,8,1,3,21, 1,1,9,3,1,false,1) ALSO(2, 64,8,1,3,21, 2,1,18,3,1,false,1) }
#endif
#if SHAPE==0||SHAPE==4
  if(sd==2&&D==8&&C==48&&CO==96) switch(kind){ case 0: GOES(96,16,2,3,8, 1,2,9,4,1,false,1); ALSO(1, 96,16,2,3,8, 1,2,9,6,1,false,0) ALSO(2, 96,16,2,3,8, 1,2,9,4,1,false,0) }
#endif
#if SHAPE==0||SHAPE==5
  if(sd==2&&D==4&&C==96&&CO==256) switch(kind){ case 0: GOES(256,16,2,6,4, 2,1,18,4,1,false,1); ALSO(1, 256,16,2,6,4, 1,1,9,4,1,false,1) ALSO(2, 256,16,2,6,4, 1,1,18,4,1,false,1) }
#endif
  return -1; }
