// The start of the planar net on the matrix unit of Blackwell cards. The first convolution (one number a place and layer in, 16 out) is cheap there, so it is worked out wherever it is needed and never written to the card's memory:
//   alone: only its averages.   two: once more, averaged and bent in 32-bit floats, rounded once, and at once through the second convolution (16 -> 16, 3 layers deep), whose answers are written and averaged.
// Averages: 32-bit float sums over a small chunk that depends on the place in the square only, then whole numbers, so a square gives the same whatever stands beside it.
#include "base.h"
#include "unit.h"
#ifndef EMU
// waiting for a bell with leave to sleep up to 20 microseconds at a time (it wakes when the bell rings): asking again and again takes shared memory's time away from the matrix unit
DEV void bell_wait(U8*b,U4 phase){ U4 ok; do{ asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 20000;\n\tselp.b32 %0, 1, 0, p;\n\t}":"=r"(ok):"r"(where(b)),"r"(phase):"memory"); }while(!ok); }
#define bar_wait bell_wait
#endif
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); memset(emu_shm+bytes,-1,sizeof emu_shm-bytes); emu::go(nb,th,f)(a...); for(size_t k=bytes;k<sizeof emu_shm;++k) if(emu_shm[k]!=-1){ fprintf(stderr,"emu: shared memory written %ld bytes past its end\n",(long)(k-bytes)); abort(); } return 0; }
static int units(){ return 3; }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ const unsigned __int128 v=(((unsigned __int128)c<<64)|((U8)b<<32)|a)+z; a=(U4)v; b=(U4)(v>>32); c=(U4)(v>>64); }
static inline U4 __float2uint_rn(float x){ const double r=rint((double)x); return r>=4294967295.?0xffffffffu:r<=0?0u:(U4)r; }
static inline long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; return (long long)rint((double)x); }
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, %4;\n\taddc.u32 %2, %2, 0;":"+r"(a),"+r"(b),"+r"(c):"r"((U4)z),"r"((U4)(z>>32))); }
#endif
// for measuring: where each group of threads spends its time (one thread of each warp counts)
#ifdef CLOCKS
#define CLOCK(n) U4 tick_[n]={}; U4 last_=clock();
#define TICK(i) { const U4 n_=clock(); tick_[i]+=n_-last_; last_=n_; }
#define TELL(role) if(threadIdx.x%32==0) for(int i_=0;i_<8;++i_) atomicAdd(((unsigned long long*)over)+64+role*8+i_,(unsigned long long)tick_[i_]);
#else
#define CLOCK(n)
#define TICK(i)
#define TELL(role)
#endif
struct Begin{ int H,W,D,B,rx,ry,items,R; };                                     // R: layers of answers one weight table of the first convolution reaches over
// a sum times 2^16 and a sum of squares times 2^32 as whole numbers, to the nearest: the same as __float2ll_rn(u*65536) and __float2ll_rn(q*2^32), but by 32-bit steps only. The B300 does conversions to 64 bits (like all double precision) at about one a clock for a whole unit
#ifdef SLOW64
DEV I8 fix16(float u){ return __float2ll_rn(u*65536.f); }
DEV U8 fix32(float q){ return (U8)__float2ll_rn(q*4294967296.f); }
#else
DEV I8 fix16(float u){ const float h=rintf(u); return ((I8)__float2int_rn(h)<<16)+__float2int_rn((u-h)*65536.f); }         // |u| below 2^31
DEV U8 fix32(float q){ const float h=floorf(q); return ((U8)__float2uint_rn(h)<<32)|__float2uint_rn((q-h)*4294967296.f); }     // 0 <= q < 2^32
#endif
// a block's regions one after the other: square, line, place, without a division at every step
struct Spot{ int s,y,x; }; DEV Spot spot(const Begin&l,int i,int dy,int dx){ const int per=l.rx*l.ry,r=i%per; return {i/per,r/l.rx*dy,r%l.rx*dx}; }
DEV void on(const Begin&l,Spot&p,int dy,int dx){ p.x+=dx; if(p.x==l.W){ p.x=0; p.y+=dy; if(p.y==l.H) p.y=0,++p.s; } }
struct Tot{ I8 m; U4 a,b,c,bad; };                                              // whole numbers: sum * 2^16, squares * 2^32 in 96 bits
DEV void hand_over(Tot&t,I8*P,int G,int*over,int c){ I8*const d=P+c/(16/G)*3; atomicAdd((U8*)d,(U8)t.m); atomicAdd((U8*)d+1,(U8)t.a); atomicAdd((U8*)d+2,((U8)t.c<<32)|t.b); if(t.bad) atomicAdd(over,1); t={0,0,0,0,0}; }
#define SHM(name) SHM_(name)
#ifdef EMU
#define SHM_(name) char*const name=emu_shm;
#else
#define SHM_(name) extern __shared__ __align__(128) char name[];
#endif
#ifdef EMU
// the stand-in stops when a window is started while another one that overlaps it, with another start or width, is still running, whoever started that (unit.h asks besides whether this warp has heard that it is through)
struct Window{ U4 c; int n; }; static std::vector<Window> open_;
DEV void unit_in(U4 c,U8 a,U8 b,U4 id,bool keep){ const int n=(int)(id>>17&63)<<3; for(const Window&o:open_) if(o.c<c+n&&c<o.c+o.n&&(o.c!=c||o.n!=n)){ fprintf(stderr,"emu: window %u+%d started while %u+%d may still run\n",c,n,o.c,o.n); abort(); } open_.push_back({c,n}); unit(c,a,b,id,keep); emu_do([=]{ for(size_t k=0;k<open_.size();++k) if(open_[k].c==c&&open_[k].n==n){ open_.erase(open_.begin()+k); break; } }); }
static float emu_other[1024]; DEV float trade(float x,int m){ const int t=emu::cur; emu_other[t]=x; emu::yield(2); x=emu_other[t^m]; emu::yield(2); return x; }
#else
DEV void unit_in(U4 c,U8 a,U8 b,U4 id,bool keep){ unit(c,a,b,id,keep); }
DEV float trade(float x,int m){ return __shfl_xor_sync(0xffffffffu,x,m); }
#endif
// ---- the averages of the first convolution, 16 or 17 layers. Roles turned round: the weights are the matrix with 128 rows (8 layers x 16 outputs), 128 places the one with the columns, so a thread adds up one channel over 32 places directly.
// A region: 32 lines x 16 places in two halves, the even and the odd places of every line; a set is 16 lines of one half and 8 layers. The unit's memory holds four sets: a set may start when the one four before it has been read.
// Layer 16 needs only two layers of input (the third is zeros): both halves' nine neighbours are gathered, 18 words a pair of places, and three instructions do for it what would take eighteen
DEV int slot(int x){ return x&1?8+(x-1)/2:16+x/2; }                              // place -1..16 of a line; -1 lies before the odd ones, 16 behind the even ones (the first slot of the next line, which that one doesn't use)
static const int AL=32,AE=24*(AL+2)+8,AB=3*AE*16,ABUF=AB+6*256*16,AW0=9*4096,AW1=3*4096,ATH=20*32,ASC=512*8,ABELLS=42,AALL=2*ABUF+AW0+AW1+ASC+ABELLS*8+16;
template<class T> __global__ void __launch_bounds__(ATH,1) alone(Begin l,int G,const uint4*__restrict__ X,const uint4*__restrict__ V,I8*__restrict__ P,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,NJ=l.D>16?10:8,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),NR=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)-i0; Spot at_=spot(l,i0,AL,16);
  char*const W=shm+2*ABUF,*const W2=W+AW0; I8*const sc=(I8*)(W2+AW1); U8*const bar=(U8*)(sc+512),*const full=bar,*const ready=bar+2,*const freed=bar+22; U4*const tmp=(U4*)(bar+ABELLS);
  auto rung=[&](U8*b,int j,int k){ if(k<0) k+=NJ,--j; if(j>=0) bar_wait(b+(j&1)*10+k,(j>>1)&1); };                      // the bell of set k of region j: ready (the unit is through) or freed (read)
  if(w==18){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<2;++k) bar_new(full+k,2); for(int k=0;k<20;++k) bar_new(ready+k),bar_new(freed+k,16); } }
  for(int k=t;k<(AW0+(l.D>16?AW1:0))/16;k+=ATH) ((uint4*)W)[k]=V[k]; to_unit(); __syncthreads(); const U4 col=*tmp;
  if(w<16){ const U4 at=col+w/4*32+((U4)(w%4*32)<<16); Tot a={0,0,0,0,0}; float u=0,q=0; CLOCK(8)     // ---- readers: one layer and channel, 32 places each time (layer 16: only the first 32 rows hold something)
    for(int j=0,n=0;j<NR;++j){ const int s=at_.s; on(l,at_,AL,16); for(int k=0;k<NJ;++k,++n){ const bool some=k<8||w%4==0; float f[32]; TICK(2) bar_wait(ready+(j&1)*10+k,(j>>1)&1); unit_seen(); TICK(0)
      if(some){ tm_read<32>(f,at+(n&3)*128); tm_ready(); }
      unit_free(); warp_meet(); if(t%32==0) bar_arrive(freed+(j&1)*10+k); TICK(1)
      if(some){ float v=0,r=0;
        UNROLL
        for(int e=0;e<32;++e){ v+=f[e]; r=__fmaf_rn(f[e],f[e],r); }
        if(k&1){ u+=v; q+=r; a.m+=fix16(u); add96(a.a,a.b,a.c,fix32(q)); a.bad|=!(q<1073741824.f); } else{ u=v; q=r; } } }                  // two sets are a chunk: 64 places, rounded once
      if(j+1==NR||at_.s!=s){ const int n16=16/G; if(a.bad) atomicAdd(over+s,1);
        UNROLL
        for(int j=0;j<3;++j){ sc[t]=j==0?a.m:j==1?(I8)a.a:(I8)(((U8)a.c<<32)|a.b); meet(1,512); if(t<G){ I8 z=0; for(int e=t*n16;e<512;e+=16) for(int c=0;c<n16;++c) z+=sc[e+c]; atomicAdd((U8*)(P+((size_t)s*G+t)*3+j),(U8)z); } meet(1,512); }
        a={0,0,0,0,0}; } } TELL(0) }
  else if(w>17){ const U8 A0=matrix(W,2048,128),A2=matrix(W2,2048,128); const U4 id=order<T>(128); CLOCK(8)                 // ---- two warps in turn start the sets
    for(int j=0;j<NR;++j) for(int k=w-18;k<NJ;k+=2){ char*const S=shm+(j&1)*ABUF; const U4 to=col+((j*NJ+k)&3)*128; TICK(2) bar_wait(full+(j&1),(j>>1)&1); TICK(0) rung(freed,j,k-4); unit_seen(); TICK(1)
      if(elect()){ if(k<8){ const U8 B0=matrix(S+(k>>2)*AE*16,AE*16,24*16)+(U8)((k&1)*16*24);
          UNROLL
          for(int q=0;q<9;++q) unit_in(to,A0+(U8)(q*256),B0+(U8)(q/3*24+slot((k>>1&1)+q%3-1)),id,q>0); }
        else{ const U8 B2=matrix(S+AB,256*16,128)+(U8)((k&1)*128);
          UNROLL
          for(int q=0;q<3;++q) unit_in(to,A2+(U8)(q*256),B2+(U8)(q*512),id,q>0); }
        bar_after(ready+(j&1)*10+k); } }
    TICK(2) TELL(2) if(w==18){ for(int k=0;k<NJ;++k) bar_wait(freed+((NR-1)&1)*10+k,((NR-1)>>1)&1); tm_give(col,512); } }
  else{ CLOCK(8) for(int j=0;j<NR;++j){ const int b=j&1,s=at_.s,y0=at_.y,x0=at_.x,tl=t-512; on(l,at_,AL,16); char*const S=shm+b*ABUF; TICK(2) if(j>1) for(int k=0;k<NJ;++k) rung(ready,j-2,k); TICK(0)          // ---- two warps bring the input
      for(int k=tl;k<(AL+2)*18;k+=64){ const int y=k/18-1,x=k%18-1,at=(y+1)*24+slot(x); const bool in=y0+y>=0&&x0+x>=0&&y0+y<l.H&&x0+x<l.W; const uint4*const from=X+((size_t)((U4)s*l.H+y0+y)*l.W+x0+x)*3;
        UNROLL
        for(int c=0;c<3;++c) if(in) bring16(S+(c*AE+at)*16,from+c); else ((uint4*)S)[c*AE+at]=make_uint4(0,0,0,0); }
      brought(); TICK(1) if(l.D>16){ meet(2,64); const U4*const g=(const U4*)(S+2*AE*16); for(int k=tl;k<256;k+=64){ U4 v[24];
          UNROLL
          for(int e=0;e<24;++e) v[e]=e<18?g[((k/8+e%9/3)*24+slot(k%8*2+e/9+e%9%3-1))*4]:0;
          UNROLL
          for(int e=0;e<6;++e) ((uint4*)(S+AB))[e*256+k]=make_uint4(v[4*e],v[4*e+1],v[4*e+2],v[4*e+3]); } }
      to_unit(); warp_meet(); if(tl%32==0) bar_arrive(full+b); } TICK(2) TELL(1) } }
// ---- both convolutions, 17 layers. A region: 16 lines x 8 places. The first convolution is wanted on one place more on every side: a box of 18 lines of 10 places, 180 entries; the matrix unit's rows, the bent numbers and the first convolution's input all lie in that order, so threads side by side write side by side.
// First convolution: a run is 3 layers of answers (48 outputs) from 5 layers x 3 places of input in one go; the three lines are the same matrix started 10 entries further. Two instructions' rows (128 + 52 entries) x 3 lines = 6 instructions a run.
// Second convolution: 9 instructions (the neighbours) a layer of input, into the window of the three answers it touches. The unit keeps the order of two instructions only if their windows are the same (PTX ISA 9.7.18.6.2), so windows that overlap wait for each other:
// layers go through in the order 1 4 7 10 13 16, 2 5 8 11 14, 0 3 6 9 12 15 (groups 0..16). Within a class no two windows overlap; a group of the next class waits for the bells of the two groups before it that it overlaps, which have long been done by then. The first class covers every answer with a whole window, so it replaces what was there.
// Bent layers lie in three rings, one a class (6, 7 and 9 buffers): a buffer is free again when its group's bell has rung
// (Tried on the card and slower, 1.65 ms instead of 1.24: four warps that copy the first matrices into the unit's own memory, where a multiplication takes half the time)
#ifndef STARTERS
#define STARTERS 3
#endif
#ifndef WAITALL
#define WAITALL 0                                                               // 1: for a test: every window waits for the one before
#endif
// PACKED: the bent numbers are rounded before the bend and bent two at a time (what lies above zero comes out the same; below, the slope .01 is a 16-bit number and the product is rounded a second time)
#ifndef PACKED
#define PACKED 1
#endif
// warps: 0..7 bend, 8..15 read the answers, 16, 17 bring the input, QST.. start the second convolution, QLAST the first. The four schedulers of a unit each serve every fourth warp, so the work is laid out evenly over warps mod 4. QC: regions a chunk of the averages
static const int QE=10,QN=180,QB=QN*32,QLY=22,QRAW=240*16,QF=200*16,QFH=6*QF,QW1=2*4608,QW2=9*1536,QS=STARTERS,QST=18,QLAST=QST+QS,QTH=(QLAST+1)*32,QC=2,QBELLS=68,QALL=QLY*QB+QW1+QW2+2*QFH+6*QRAW+128+128+QBELLS*8+16;
// bells by their 32-bit address (fixed_at): the compiler then doesn't work the address out again at every use
#ifdef EMU
DEV void bell_at(U4 a,U4 phase){ bar_wait((U8*)(emu_shm+a),phase); } DEV void ring_at(U4 a){ bar_arrive((U8*)(emu_shm+a)); } DEV void ring_after(U4 a){ bar_after((U8*)(emu_shm+a)); }
#else
DEV void bell_at(U4 a,U4 phase){ U4 ok; do{ asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 20000;\n\tselp.b32 %0, 1, 0, p;\n\t}":"=r"(ok):"r"(a),"r"(phase):"memory"); }while(!ok); }
DEV void ring_at(U4 a){ asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(a):"memory"); }
DEV void ring_after(U4 a){ asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"::"r"(a):"memory"); }
#endif
DEV int wrap(int x,int n){ return (int)min((U4)x,(U4)(x-n)); }                  // x mod n for 0 <= x < 2n
// max(y, .01 y), two 16-bit numbers at once
template<class T> DEV U4 slope2(U4 y);
#ifdef EMU
template<> DEVX U4 slope2<HF>(U4 y){ const float c=emu_h2f(0x211F),a=lo<HF>(y),b=hi<HF>(y); return pack<HF>(fmaxf(a,emu_h2f(emu_f2h(a*c))),fmaxf(b,emu_h2f(emu_f2h(b*c)))); }
template<> DEVX U4 slope2<BF>(U4 y){ const float c=lo<BF>(0x3C24),a=lo<BF>(y),b=hi<BF>(y); return pack<BF>(fmaxf(a,lo<BF>(near16(a*c))),fmaxf(b,lo<BF>(near16(b*c)))); }
#else
template<> DEVX U4 slope2<HF>(U4 y){ U4 s,r; asm("mul.rn.f16x2 %0, %1, %2;":"=r"(s):"r"(y),"r"(0x211F211Fu)); asm("max.f16x2 %0, %1, %2;":"=r"(r):"r"(y),"r"(s)); return r; }
template<> DEVX U4 slope2<BF>(U4 y){ U4 s,r; asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(s):"r"(y),"r"(0x3C243C24u)); asm("max.bf16x2 %0, %1, %2;":"=r"(r):"r"(y),"r"(s)); return r; }
#endif
DEV int layer_of(int g){ return g<6?3*g+1:g<11?3*(g-6)+2:3*(g-11); }
DEV int buffer_of(int j,int g){ return g<6?g:g<11?6+(5*j+g-6)%7:13+(6*j+g-11)%9; }
// a warp's chunk sums (16 channels a lane) added up over 16 lanes, halving the channels each time: lane l ends with one channel, channel16(l); then rounded to whole numbers once
DEV int channel16(int l){ return (l&1)<<3|(l&2)<<1|(l&4)>>1|(l&8)>>3; }
DEV void whole16(Tot&t,float*m,float*q){ const int l=threadIdx.x%32;
  UNROLL
  for(int s=0;s<4;++s){ const int n=8>>s; const bool up=(l>>s)&1;
    UNROLL
    for(int k=0;k<n;++k){ const float a=up?m[k]:m[k+n],b=up?q[k]:q[k+n]; m[k]=(up?m[k+n]:m[k])+trade(a,1<<s); q[k]=(up?q[k+n]:q[k])+trade(b,1<<s); } }
  t.m+=fix16(m[0]); add96(t.a,t.b,t.c,fix32(q[0])); t.bad|=!(q[0]<1073741824.f); }
#ifdef EMU
#define ONCE
#else
#define ONCE _Pragma("unroll 1")                                                // the compiler shall not write a loop out several times: it would keep all the addresses and run out of registers
#endif
template<class T,int ACT> __global__ void __launch_bounds__(QTH,1) two(Begin l,Norm o,int G1,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,HW=l.H*l.W,nc=(l.rx+QC-1)/QC; auto starts=[&](int b){ const int c=(int)((I8)b*(l.B*l.ry*nc)/gridDim.x); return c/nc*l.rx+c%nc*QC; }; const int i0=starts(blockIdx.x),NR=starts(blockIdx.x+1)-i0; static const bool PK=PACKED&&ACT==2;      // blocks begin and end with a chunk
  char*const S=shm,*const W1=S+QLY*QB,*const W2=W1+QW1,*const F=W2+QW2,*const R=F+2*QFH; float*const ab=(float*)(R+6*QRAW); float2*const sh=(float2*)(ab+32); U8*const bar=(U8*)(sh+16); U4*const tmp=(U4*)(bar+QBELLS);
  // bells, by number. BENT+[region&1][run]: three bent layers are there. DONE+[region&1][group]: a group of the second convolution is through. READ+[region&1][k]: the answers of group 11+k are read. FIRST+[run]: a run of the first convolution is through. SEEN+[run&1]: its answers are read. INPUT+[half]: half a region's input is there
  static const int BENT=0,DONE=12,READ=46,FIRST=58,SEEN=64,INPUT=66; const U4 B0=fixed_at(bar); auto heard=[&](int k,int phase){ bell_at(B0+k*8,phase&1); }; auto ring=[&](int k){ warp_meet(); if(t%32==0) ring_at(B0+k*8); };
  Spot at=spot(l,i0,16,8);
  if(w==QLAST){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<12;++k) bar_new(bar+BENT+k,6),bar_new(bar+READ+k,4); for(int k=0;k<34;++k) bar_new(bar+DONE+k); for(int k=0;k<6;++k) bar_new(bar+FIRST+k); for(int k=0;k<2;++k) bar_new(bar+SEEN+k,6),bar_new(bar+INPUT+k,2); } }
  for(int k=t;k<(QW1+QW2)/16;k+=QTH) ((uint4*)W1)[k]=V[k]; to_unit(); __syncthreads(); const U4 col=*tmp;
  if(w<8){                                                                      // ---- bending warps: every lane one entry of the box, 16 channels, run after run. Warps 0..3 have the first 128 entries; the other 52 are for warps 4, 5 (even runs) and 6, 7 (odd runs, whose rows begin 64 entries earlier) in turn
    const int en=w<4?t:128+t%64; const bool some=en<QN; const U4 from=col+w/4*48+((U4)(w%4*32)<<16),to=fixed_at(S)+(some?en*16:0); int sq=-1; bool was=false; float a[16],e[16]; CLOCK(8)
    const int ey=en/QE-1,ex=en%QE-1; int r1=0,r2=0; for(int j=0;j<NR;++j){ const int s=at.s,y=at.y+ey,x=at.x+ex,o1=DONE+(~j&1)*17,o2=DONE+(j&1)*17,p1=(j-1)>>1,p2=(j-2)>>1; const bool in=y>=0&&x>=0&&y<l.H&&x<l.W; on(l,at,16,8);      // o1, p1: the groups of the region before; o2, p2: of the one before that; r1, r2: where this region's layers begin in the second and third ring
      if(s!=sq){ meet(1,256); if(t<o.G){ float u,v; finish(Px+((size_t)s*o.G+t)*3,o.N,o.cv,o.cm,o.eps,u,v); sh[t]=make_float2(u,v); } meet(1,256); if(t<16) line(sh,o,16/o.G,t,ab[t],ab[16+t]); meet(1,256); sq=s; was=!in; }
      if(in!=was){ was=in;                                                      // an entry outside the picture is 0 times the answer + 0
        UNROLL
        for(int k=0;k<16;++k) a[k]=in?ab[k]:0.f,e[k]=in?ab[16+k]:0.f; }
      ONCE
      for(int m=w<4?0:w>5;m<6;m+=w<4?1:2){ TICK(3) if(j){ heard(o1+m,p1); if(j>1||m>2) m<3?heard(o2+14+m,p2):heard(o1+8+m,p1); if(j>1||m>1) if(m<5) m<2?heard(o2+9+m,p2):heard(o1+4+m,p1); }      // room for layers 3m+1, 3m and 3m+2 (layer 17 isn't there)
        TICK(2) heard(FIRST+m,j); unit_seen(); TICK(0) const U4 b0=to+m*QB,b1=to+(6+wrap(r1+m,7))*QB,b2=to+(13+wrap(r2+m,9))*QB;
        UNROLL
        for(int u=0;u<3;++u){ if(u==1&&m==5) continue; float f[16]; U4 d[8]; tm_read<16>(f,from+(m&1)*96+(u+1)%3*16); tm_ready(); if(u==2){ unit_free(); ring(SEEN+(m&1)); }
          UNROLL
          for(int k=0;k<8;++k){ const float p=__fmaf_rn(a[2*k],f[2*k],e[2*k]),q=__fmaf_rn(a[2*k+1],f[2*k+1],e[2*k+1]); d[k]=PK?slope2<T>(pack<T>(p,q)):pack<T>(bend<ACT>(p),bend<ACT>(q)); }
          if(some){ const U4 at=u==0?b0:u==1?b1:b2; sh_put(at,0,make_uint4(d[0],d[1],d[2],d[3])); sh_put(at,QN*16,make_uint4(d[4],d[5],d[6],d[7])); } }
        to_unit(); ring(BENT+(j&1)*6+m); TICK(1) } r1=wrap(r1+5,7); r2=wrap(r2+6,9); } TELL(0) }
  else if(w<16){                                                                // ---- reading warps: every lane one place of the answers; two sets take the windows of three layers in turn. Sums are rounded once a chunk (QC regions of a line, counted from its start)
    const int row=t%128; const U4 from=col+192+((U4)(w%4*32)<<16); Tot a={0,0,0,0,0}; float m[16],q[16]; CLOCK(8)
    for(int j=0;j<NR;++j){ const int s=at.s,c=(at.x>>3)%QC; const bool end=at.x+8==l.W||c==QC-1; uint4*const to=Y+((U4)(s*17)*HW+(at.y+row/8)*l.W+at.x+row%8)*2; on(l,at,16,8); if(c==0)
        UNROLL
        for(int k=0;k<16;++k) m[k]=q[k]=0;
      for(int k=w/4-2;k<6;k+=2){ TICK(1) heard(DONE+(j&1)*17+11+k,j>>1); unit_seen(); TICK(0)
        UNROLL
        for(int i=0;i<3;++i){ const int z=3*k-1+i; if(z<0) continue; float f[16]; U4 v[8]; tm_read<16>(f,from+z*16); tm_ready(); if(i==2){ unit_free(); ring(READ+(j&1)*6+k); }
          UNROLL
          for(int e=0;e<8;++e) v[e]=pack<T>(f[2*e],f[2*e+1]);
          put32(to+(U4)z*HW*2,v);
          UNROLL
          for(int e=0;e<16;++e) m[e]+=f[e],q[e]=__fmaf_rn(f[e],f[e],q[e]); } }
      TICK(1) if(end){ whole16(a,m,q); if(j+1==NR||at.s!=s) hand_over(a,P+(size_t)s*G1*3,G1,over+s,channel16(t%32)); } TICK(2) } TELL(1) }
  else if(w<QST){                                                               // ---- two warps bring the input, one region ahead, and lay it down for the first convolution, half a region (3 runs) at a time
    const int tl=t-512; auto ask=[&](int j){ const int s=at.s,y0=at.y,x0=at.x; on(l,at,16,8); char*const Q=R+(j&1)*3*QRAW; for(int k=tl;k<240;k+=64){ const int y=y0+k/12-2,x=x0+k%12-2; const bool in=y>=0&&x>=0&&y<l.H&&x<l.W; const uint4*const from=X+((size_t)((U4)s*l.H+y)*l.W+x)*3;
        UNROLL
        for(int c=0;c<3;++c) if(in) bring16(Q+(c*240+k)*16,from+c); else ((uint4*)Q)[c*240+k]=make_uint4(0,0,0,0); } };
    ask(0); for(int j=0;j<NR;++j){ brought(); meet(2,64); if(j+1<NR) ask(j+1); const uint4*const Q=(const uint4*)(R+(j&1)*3*QRAW);
      UNROLL
      for(int h=0;h<2;++h){ if(j)
          UNROLL
          for(int v=0;v<3;++v) heard(FIRST+3*h+v,j-1);
        uint4*const f=(uint4*)(F+h*QFH); for(int e=tl;e<200;e+=64){ U4 v[3][8],n[8]; const int k=e/10*12+e%10;
          UNROLL
          for(int d=0;d<3;++d){ const uint4 p=Q[h*240+k+d],q=Q[(h+1)*240+k+d]; v[d][0]=p.x; v[d][1]=p.y; v[d][2]=p.z; v[d][3]=p.w; v[d][4]=q.x; v[d][5]=q.y; v[d][6]=q.z; v[d][7]=q.w; }
          UNROLL
          for(int u=0;u<3;++u){ const int m=3*h+u,b=(m&1?(3*m-1)/2:3*m/2)-4*h;       // numbers 3m .. 3m+4 of a place: two pairs that lie in whole words, and a single one
            UNROLL
            for(int d=0;d<3;++d){ n[2*d]=v[d][b+(m&1)]; n[2*d+1]=v[d][b+1+(m&1)]; }
            if(m&1){ n[6]=(v[0][b]>>16)|(v[1][b]&0xffff0000u); n[7]=v[2][b]>>16; } else{ n[6]=(v[0][b+2]&0xffff)|(v[1][b+2]<<16); n[7]=v[2][b+2]&0xffff; }
            f[2*u*200+e]=make_uint4(n[0],n[1],n[2],n[3]); f[(2*u+1)*200+e]=make_uint4(n[4],n[5],n[6],n[7]); } }
        to_unit(); ring(INPUT+h); } } }
  else if(w<QLAST){ const U8 M=matrix(W2,48*16,128); CLOCK(8)                   // ---- QS warps in turn start the second convolution's groups: while one of them gets its next nine ready, the unit works on the others'
    for(int j=0,g=w-QST;j<NR;g+=QS,g>16?g-=17,++j:0){ const int z=layer_of(g),k=g<6?g:g<11?g-6:g-11,o=DONE+(j&1)*17,ph=j>>1; TICK(3) heard(BENT+(j&1)*6+k,ph); TICK(0)
      if(g<6){ if(j){ const int q=READ+(~j&1)*6+k,p=(j-1)>>1; heard(q,p); if(k<5) heard(q+1,p); } } else if(g<11){ heard(o+k,ph); heard(o+k+1,ph); } else{ if(k) heard(o+5+k,ph); if(k<5) heard(o+6+k,ph); } unit_seen(); TICK(g<6?1:g<11?4:5)
      if(elect()){ const U8 A=matrix(S+buffer_of(j,g)*QB,QN*16,QE*16),B=M+(U8)(z?0:16); const U4 to=col+192+max(z-1,0)*16,id=order<T>(z%16?48:32);
        UNROLL
        for(int q=0;q<9;++q) unit_in(to,A+(U8)(q/3*QE+q%3),B+(U8)(q*96),id,g>5||q>0);
        ring_after(B0+(o+g)*8); } if(WAITALL) heard(o+g,ph); TICK(2) } TELL(2) }
  else{ const U4 id=order<T>(48);                                               // ---- one thread starts the first convolution; an odd run's second instructions begin 64 entries earlier
    for(int j=0;j<NR;++j) for(int m=0;m<6;++m){ const int r=6*j+m; if(m%3==0) heard(INPUT+m/3,j); if(r>1) heard(SEEN+(r&1),(r>>1)-1); unit_seen();
      if(elect()){ const U8 A=matrix(F+m/3*QFH+m%3*2*QF,QF,128),B=matrix(W1+(m&1)*4608,48*16,128);
        UNROLL
        for(int k=0;k<2;++k)
          UNROLL
          for(int d=0;d<3;++d) unit_in(col+(r&1)*96+k*48,A+(U8)(k*(m&1?64:128)+d*QE),B+(U8)(d*96),id,d>0);
        ring_after(B0+(FIRST+m)*8); } }
    for(int k=0;k<6;++k) heard(READ+((NR-1)&1)*6+k,(NR-1)>>1); tm_give(col,512); } }
// ---- the depth of the planar net: 17 layers of 16 channels, averaged and bent (LeakyReLU); one weighted sum of the channels says how much a layer counts (softmax over the layers); out: the weighted mean and the largest value of every channel.
// Two threads a place, 8 channels each, layer after layer, so nothing has to be kept but the sums. Weights of layers are taken against layer 0; if one is more than e^60 times larger, the places of that warp are done once more against the largest
#ifdef EMU
static float emu_one[1024]; DEV float with_partner(float g){ const int t=emu::cur; emu_one[t]=g; emu::yield(2); g+=emu_one[t^1]; emu::yield(2); return g; }
static bool emu_yes[1024]; DEV bool warp_any(bool b){ const int t=emu::cur; emu_yes[t]=b; emu::yield(2); bool r=false; for(int k=0;k<32;++k) r|=emu_yes[t/32*32+k]; emu::yield(2); return r; }
#else
DEV float with_partner(float g){ return g+__shfl_xor_sync(0xffffffffu,g,1); }
DEV bool warp_any(bool b){ return __any_sync(0xffffffffu,b); }
#endif
// The numbers come straight into shared memory, three groups of about six layers ahead, so memory is always busy whatever the threads do
static const int MRING=4*6*256*16,MALL=MRING+128+128;
template<class T> __global__ void __launch_bounds__(256,2) mix(int HW,int items,const uint4*__restrict__ X,const I8*__restrict__ P,Norm o,const float*__restrict__ w,float wb,uint4*__restrict__ Y){
  SHM(shm) float2*const sh=(float2*)(shm+MRING); float*const ab=(float*)(sh+16); static const int DD=17; const int t=threadIdx.x,c0=t%2*8,per=HW/128,i0=(int)((I8)blockIdx.x*items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*items/gridDim.x); const size_t st=(size_t)HW*2; float A[8],E[8],V[8]; int sq=-1; if(i0>=i1) return;
  UNROLL
  for(int k=0;k<8;++k) V[k]=w[c0+k];
  int s=i0/per,p=i0%per*128,sa=s,pa=p,ia=i0,ga=0,q=0; const uint4*const X0=X+t/2*2+t%2; const U4 ring=fixed_at(shm)+t*16;
  auto ask=[&](){ if(ia<i1){ const uint4*const x=X0+((size_t)sa*DD*HW+pa)*2+(size_t)(6*ga)*st; const U4 to=ring+(q&3)*(6*256*16);
      UNROLL
      for(int k=0;k<6;++k) if(k<5||ga<2) ask16(to+k*(256*16),x+k*st);
      if(++ga==3){ ga=0; ++ia; pa+=128; if(pa==HW) pa=0,++sa; } } asked(); ++q; };
  float S[8],M[8],Z,ref=0,top;
  auto clear=[&](){ Z=0; top=-1e30f;
    UNROLL
    for(int k=0;k<8;++k) S[k]=0,M[k]=-1e30f; };
  auto layer=[&](const uint4&c,bool first){ const U4 c4[4]={c.x,c.y,c.z,c.w}; float f[8],g=t%2?0.f:wb;
    UNROLL
    for(int k=0;k<4;++k){ f[2*k]=__fmaf_rn(A[2*k],lo<T>(c4[k]),E[2*k]); f[2*k+1]=__fmaf_rn(A[2*k+1],hi<T>(c4[k]),E[2*k+1]); }
    UNROLL
    for(int k=0;k<8;++k){ f[k]=__fmaf_rn(f[k],.505f,.495f*fabsf(f[k])); g=__fmaf_rn(V[k],f[k],g); }
    g=with_partner(g); if(first) ref=g; top=fmaxf(top,g); const float e=two((g-ref)*1.44269504f); Z+=e;
    UNROLL
    for(int k=0;k<8;++k){ S[k]=__fmaf_rn(e,f[k],S[k]); M[k]=fmaxf(M[k],f[k]); } };
  ask(); ask(); ask();
  for(int it=i0;it<i1;++it){ if(s!=sq){ __syncthreads(); all_groups(sh,P,o,s); __syncthreads(); if(t<16) line(sh,o,16/o.G,t,ab[t],ab[16+t]); __syncthreads(); sq=s;
      UNROLL
      for(int k=0;k<8;++k) A[k]=ab[c0+k],E[k]=ab[16+c0+k]; }
    clear();
    UNROLL
    for(int g=0;g<3;++g){ const U4 from=ring+((q-3)&3)*(6*256*16); here<2>(); ask();
      UNROLL
      for(int k=0;k<6;++k) if(k<5||g<2) layer(sh_get(from,k*(256*16)),g==0&&k==0); }
    if(warp_any(!(top-ref<60.f))){ const uint4*const y=X0+((size_t)s*DD*HW+p)*2; ref=top; clear(); for(int z=0;z<DD;++z) layer(y[z*st],false); }
    const float r=1.f/Z; uint4*const u=Y+((size_t)s*HW+p+t/2)*4+t%2; u[0]=make_uint4(pack<T>(S[0]*r,S[1]*r),pack<T>(S[2]*r,S[3]*r),pack<T>(S[4]*r,S[5]*r),pack<T>(S[6]*r,S[7]*r)); u[2]=make_uint4(pack<T>(M[0],M[1]),pack<T>(M[2],M[3]),pack<T>(M[4],M[5]),pack<T>(M[6],M[7])); p+=128; if(p==HW) p=0,++s; }
  here<0>(); }
// ---- the end of the first stage (32 channels at the full grid): y = bend(average(x) + bend(average(r))). r is what the convolution after the depth mix gave, still raw: its averaged and bent numbers are worked out here once more instead of being written and read again. Four threads a place, 8 channels each; seven steps' numbers are always on their way into shared memory
static const int CR=8,CALL=CR*2*256*16+1024;
template<class T> __global__ void __launch_bounds__(256,2) closing(int HW,int items,const uint4*__restrict__ X,const uint4*__restrict__ R,const I8*__restrict__ P,Norm o,const I8*__restrict__ Pr,Norm u,uint4*__restrict__ Y){
  SHM(shm) float2*const sh=(float2*)(shm+CR*2*256*16),*const sr=sh+32; float*const ab=(float*)(sr+32); const int t=threadIdx.x,c=t%4,per=HW/64,i0=(int)((I8)blockIdx.x*items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*items/gridDim.x); if(i0>=i1) return;
  int s=i0/per,p=i0%per*64,sa=s,pa=p,ia=i0,sq=-1,q=0; float A[8],E[8],F[8],H[8]; const U4 ring=fixed_at(shm)+t*16;
  auto ask=[&](){ if(ia<i1){ const U4 to=ring+(q&CR-1)*(2*256*16); ask16(to,X+((size_t)sa*HW+pa+t/4)*4+c); ask16(to+256*16,R+((size_t)(sa*2+c/2)*HW+pa+t/4)*2+c%2); ++ia; pa+=64; if(pa==HW) pa=0,++sa; } asked(); ++q; };
  UNROLL
  for(int k=0;k<CR-1;++k) ask();
  for(int it=i0;it<i1;++it){ if(s!=sq){ __syncthreads(); all_groups(sh,P,o,s); all_groups(sr,Pr,u,s); __syncthreads(); if(t<32) line(sh,o,32/o.G,t,ab[t],ab[32+t]),line(sr,u,32/u.G,t,ab[64+t],ab[96+t]); __syncthreads(); sq=s;
      UNROLL
      for(int e=0;e<8;++e) A[e]=ab[c*8+e],E[e]=ab[32+c*8+e],F[e]=ab[64+c*8+e],H[e]=ab[96+c*8+e]; }
    const U4 from=ring+(it-i0&CR-1)*(2*256*16); here<CR-2>(); ask(); const uint4 v=sh_get(from,0),z=sh_get(from,256*16); const U4 x4[4]={v.x,v.y,v.z,v.w},r4[4]={z.x,z.y,z.z,z.w}; U4 d[4];
    UNROLL
    for(int e=0;e<4;++e) d[e]=pack<T>(bend<2>(__fmaf_rn(A[2*e],lo<T>(x4[e]),E[2*e])+bend<2>(__fmaf_rn(F[2*e],lo<T>(r4[e]),H[2*e]))),bend<2>(__fmaf_rn(A[2*e+1],hi<T>(x4[e]),E[2*e+1])+bend<2>(__fmaf_rn(F[2*e+1],hi<T>(r4[e]),H[2*e+1]))));
    Y[((size_t)s*HW+p+t/4)*4+c]=make_uint4(d[0],d[1],d[2],d[3]); p+=64; if(p==HW) p=0,++s; }
  here<0>(); }
// a big copy to a 32-bit address of shared memory, bell too (bring() turns both round from 64 bits every time, which takes the starting thread longer than the copy's start)
#ifdef EMU
DEV void bring_at(U4 to,const uint4*from,int n,U4 bell){ bring(emu_shm+to,from,n,(U8*)(emu_shm+bell)); }
static U8 emu_kept=0; DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ emu_kept=a; unit_in(c,a,b,id,keep); } DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ if(a!=emu_kept){ fprintf(stderr,"emu: another first matrix than the one the unit has kept\n"); abort(); } unit_in(c,a,b,id,keep); }
#else
DEV void bring_at(U4 to,const uint4*from,int n,U4 bell){ asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(to),"l"(from),"r"(n),"r"(bell):"memory"); }
DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::fill [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::use [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
#endif
// ---- the end of the first stage and the start of the second in one step: y = bend(average(x) + bend(average(r))) as in `closing`, written for the way up, and at once through the two convolutions with step 2 that begin the second stage (3x3, and the 2x2 of the way past), whose answers are written and averaged.
// ps, bs: from place to place and from block to block of 16 channels in the answers (channels last, or block after block)
// A region: 32 lines x 16 places, that is 128 places of the answers, one row of the unit's first matrix each. The box holds one line more above and one place more to the left: 33 x 17 entries, in every line first the 9 places left of an even one, then the 8 even ones, so that every second place lies side by side.
// Weights: 128 outputs (64 of each convolution) from 2x16 channels at 9 neighbours, zeros where the 2x2 doesn't reach: 18 instructions a region
static const int TE=33*17,TS=4*TE*16,TW=18*4096,TR=8,TRG=TR*2*256*16,TAN=8*128*16,TTH=16*32,TMR=49*4*16,TALL=2*TS+TW+TRG+TAN+TMR+1024+64;
DEV int eo(int lx){ return lx&1?9+lx/2:lx/2; }                                   // where entry lx of a line of the box lies
template<class T> __global__ void __launch_bounds__(TTH,1) turn(Begin l,Norm o,Norm u,int G1,int G2,int way,const uint4*__restrict__ X,const I8*__restrict__ P,const uint4*__restrict__ R,const I8*__restrict__ Pr,const uint4*__restrict__ V,uint4*__restrict__ Y,uint4*__restrict__ Y1,I8*__restrict__ P1,uint4*__restrict__ Y2,I8*__restrict__ P2,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i0=(int)((I8)blockIdx.x*(l.items/2)/gridDim.x)*2,NR=(int)((I8)(blockIdx.x+1)*(l.items/2)/gridDim.x)*2-i0;
  char*const W=shm+2*TS,*const RG=W+TW; uint4*const an=(uint4*)(RG+TRG); uint4*const mr=an+8*128; float2*const sh=(float2*)(mr+49*4),*const sr=sh+32; float*const ab=(float*)(sr+32); U8*const bar=(U8*)(ab+128),*const full=bar,*const done=bar+2,*const read=bar+4; U4*const tmp=(U4*)(bar+6); Spot at=spot(l,i0,32,16);
  if(w==7){ tm_take(tmp,256); tm_permit(); if(elect()) for(int k=0;k<2;++k) bar_new(full+k,8),bar_new(done+k),bar_new(read+k,8); }
  for(int k=t;k<TW/16;k+=TTH) ((uint4*)W)[k]=V[k]; to_unit(); __syncthreads(); const U4 col=*tmp;
  if(w<8){                                                                      // ---- bending warps: 4 threads a place. Rounds 0..7: the region's own places, 4 lines each time, asked for one region ahead (slot e of the ring is round e). At last the line above and the column to the left: their x comes straight into the box, their r into a small place of its own
    const int c=t%4,q=t/4,my=q<17?-1:q-17,mx=q<17?q-1:-1; const U4 ring=fixed_at(RG)+t*16,box=fixed_at(shm)+c*TE*16,side=fixed_at(mr)+t*16,own=(U4)((q/16+1)*17+eo(q%16+1))*16,edge=(U4)((my+1)*17+eo(mx+1))*16; const size_t HW=(size_t)l.H*l.W; const long st=(long)l.W*16; float A[8],F[8],H[8],K[8],N[8]; int sq=-1; Spot aa=at; CLOCK(8)
    const long px=way&1?2:4; const size_t sx=(size_t)(c/2)*(way&1?HW*2:2)+c%2; const uint4*const X0=X+(q/16*l.W+q%16)*px+sx,*const R0=R+(q/16*l.W+q%16)*2+c%2+(size_t)(c/2)*HW*2,*xn,*rn; uint4*const YY=Y+(q/16*l.W+q%16)*4+c;
    auto next=[&](){ const size_t z=(size_t)(aa.y*l.W+aa.x); xn=X0+(size_t)aa.s*HW*4+z*px; rn=R0+((size_t)(2*aa.s)*HW+z)*2; on(l,aa,32,16); };
    auto one=[&](const uint4&v,const uint4&z,U4*d){ const U4 x4[4]={v.x,v.y,v.z,v.w},r4[4]={z.x,z.y,z.z,z.w}; float r[8],y[8];                    // bend(F r + H) + E = the larger one of F r + (H+E) and .01 F r + (.01 H + E)
      UNROLL
      for(int k=0;k<4;++k) r[2*k]=lo<T>(r4[k]),r[2*k+1]=hi<T>(r4[k]),y[2*k]=lo<T>(x4[k]),y[2*k+1]=hi<T>(x4[k]);
      UNROLL
      for(int k=0;k<8;++k) y[k]=bend<2>(__fmaf_rn(A[k],y[k],fmaxf(__fmaf_rn(F[k],r[k],H[k]),__fmaf_rn(K[k],r[k],N[k]))));
      UNROLL
      for(int k=0;k<4;++k) d[k]=pack<T>(y[2*k],y[2*k+1]); };
    auto two_=[&](const uint4&v,const uint4&z,const uint4&v2,const uint4&z2,U4*d){ const U4 x4[8]={v.x,v.y,v.z,v.w,v2.x,v2.y,v2.z,v2.w},r4[8]={z.x,z.y,z.z,z.w,z2.x,z2.y,z2.z,z2.w}; float r[16],y[16];
      UNROLL
      for(int k=0;k<8;++k) r[2*k]=lo<T>(r4[k]),r[2*k+1]=hi<T>(r4[k]),y[2*k]=lo<T>(x4[k]),y[2*k+1]=hi<T>(x4[k]);
      UNROLL
      for(int k=0;k<16;++k) y[k]=bend<2>(__fmaf_rn(A[k&7],y[k],fmaxf(__fmaf_rn(F[k&7],r[k],H[k&7]),__fmaf_rn(K[k&7],r[k],N[k&7]))));
      UNROLL
      for(int k=0;k<8;++k) d[k]=pack<T>(y[2*k],y[2*k+1]); };
    next();
    UNROLL
    for(int e=0;e<8;++e){ ask16(ring+e*8192,xn+e*(4*l.W*px)); ask16(ring+e*8192+4096,rn+e*(st/2)); asked(); }
    for(int j=0;j<NR;++j){ const int s=at.s,y0=at.y,x0=at.x; on(l,at,32,16); if(s!=sq){ meet(1,256); if(t<o.G){ float a,b; finish(P+((size_t)s*o.G+t)*3,o.N,o.cv,o.cm,o.eps,a,b); sh[t]=make_float2(a,b); } if(t<u.G){ float a,b; finish(Pr+((size_t)s*u.G+t)*3,u.N,u.cv,u.cm,u.eps,a,b); sr[t]=make_float2(a,b); } meet(1,256); if(t<32) line(sh,o,32/o.G,t,ab[t],ab[32+t]),line(sr,u,32/u.G,t,ab[64+t],ab[96+t]); meet(1,256); sq=s;
        UNROLL
        for(int e=0;e<8;++e){ const float E=ab[32+c*8+e]; A[e]=ab[c*8+e]; F[e]=ab[64+c*8+e]; H[e]=ab[96+c*8+e]+E; K[e]=F[e]*.01f; N[e]=__fmaf_rn(ab[96+c*8+e],.01f,E); } }
      TICK(2) if(j>1) bar_wait(done+(j&1),((j-2)>>1)&1); TICK(0) const U4 bx=box+(j&1)*TS; const bool in=q<49&&y0+my>=0&&x0+mx>=0; if(in){ const size_t z=(size_t)((y0+my)*l.W+x0+mx); ask16(bx+edge,X+(size_t)s*HW*4+z*px+sx); ask16(side,R+((size_t)(s*2+c/2)*HW+z)*2+c%2); } asked();
      uint4*y=YY+((size_t)s*HW+(size_t)(y0*l.W+x0))*4; const bool more=j+1<NR; if(more) next();
      for(int e=0;e<8;e+=2){ here<7>(); const U4 from=ring+e*8192; const uint4 v=sh_get(from,0),z=sh_get(from,4096),v2=sh_get(from,8192),z2=sh_get(from,12288); if(more){ ask16(from,xn); ask16(from+4096,rn); } asked(); if(more){ ask16(from+8192,xn+4*l.W*px); ask16(from+12288,rn+st/2); xn+=8*l.W*px; rn+=st; } asked(); U4 d[8]; two_(v,z,v2,z2,d); const uint4 b=make_uint4(d[0],d[1],d[2],d[3]),b2=make_uint4(d[4],d[5],d[6],d[7]); *y=b; y[st]=b2; y+=2*st; const U4 to=bx+own+e*(4*17*16); sh_put(to,0,b); sh_put(to,4*17*16,b2); }
      TICK(3) here<8>(); TICK(1) if(q<49){ U4 d[4]={0,0,0,0}; if(in) one(sh_get(bx+edge,0),sh_get(side,0),d); sh_put(bx+edge,0,make_uint4(d[0],d[1],d[2],d[3])); }
      to_unit(); warp_meet(); if(t%32==0) bar_arrive(full+(j&1));
      if(w==7){ bar_wait(full+(j&1),(j>>1)&1); if(j>1) bar_wait(read+(j&1),((j-2)>>1)&1); unit_seen();                      // this warp has no part in the edge: it starts the unit instead
        if(elect()){ const U8 A0=matrix(shm+(j&1)*TS,TE*16,2*17*16),B=matrix(W,2048,128); const U4 id=order<T>(128);
          UNROLL
          for(int q=0;q<18;++q) unit_in(col+(j&1)*128,A0+(U8)(q/9*2*TE+q%9/3*17+eo(q%3)),B+(U8)(q*256),id,q>0);
          bar_after(done+(j&1)); } } }
    here<0>(); if(w==7){ for(int j=max(NR-2,0);j<NR;++j) bar_wait(read+(j&1),(j>>1)&1); tm_give(col,256); } TELL(0) }
  else{                                                                         // ---- reading warps, four for each convolution: every lane one place of the answers, 32 channels at a time, which go to the card's memory and to a small buffer; from there every lane adds up 4 channels over 8 places. Two regions side by side are one chunk (16 places), then whole numbers
    const int v=w/4-2,r=t%128,g4=r%8,G=v?G2:G1; const U4 from=col+v*64+((U4)(w%4*32)<<16); uint4*const buf=an+v*512; const uint2*const mine=(const uint2*)(buf+g4/2*128+r/8)+g4%2; const size_t hw=(size_t)(l.H/2)*(l.W/2)*2; const bool last=way&(v?4:8); const int ps=last?8:2; const size_t bs=last?2:hw; uint4*const y0=(v?Y2:Y1)+(r/8*(l.W/2)+r%8)*ps; float a[8],b[8]; I8 M[8]; U8 Q[8]; bool bad=false; CLOCK(8)
    UNROLL
    for(int e=0;e<8;++e) a[e]=b[e]=0,M[e]=0,Q[e]=0;
    for(int j=0;j<NR;++j){ const int s=at.s; const bool second=at.x&16; uint4*const y=y0+(size_t)s*4*hw+(size_t)((at.y/2)*(l.W/2)+at.x/2)*ps; on(l,at,32,16); TICK(2) bar_wait(done+(j&1),(j>>1)&1); unit_seen(); TICK(0)
      UNROLL
      for(int k=0;k<2;++k){ float f[32]; tm_read<32>(f,from+(j&1)*128+k*32); tm_ready(); if(k){ unit_free(); warp_meet(); if(t%32==0) bar_arrive(read+(j&1)); } U4 d[16];
        UNROLL
        for(int c=0;c<16;++c) d[c]=pack<T>(f[2*c],f[2*c+1]);
        UNROLL
        for(int c=0;c<4;++c) buf[c*128+r]=make_uint4(d[4*c],d[4*c+1],d[4*c+2],d[4*c+3]);
        put32(y+2*k*bs,d); put32(y+(2*k+1)*bs,d+8); TICK(1) meet(2+v,128); TICK(3)
        UNROLL
        for(int i=0;i<8;++i){ const uint2 z=mine[i*32]; const float g[4]={lo<T>(z.x),hi<T>(z.x),lo<T>(z.y),hi<T>(z.y)};
          UNROLL
          for(int e=0;e<4;++e) a[4*k+e]+=g[e],b[4*k+e]=__fmaf_rn(g[e],g[e],b[4*k+e]); }
        TICK(4) meet(2+v,128); TICK(5) }
      if(second)
        UNROLL
        for(int e=0;e<8;++e){ M[e]+=fix16(a[e]); Q[e]+=fix32(b[e]); bad|=!(b[e]<8388608.f); a[e]=b[e]=0; }
      if(j+1==NR||at.s!=s){ if(bad) atomicAdd(over+s,1); bad=false;
        for(int e=0;e<8;++e){ I8*const o=(v?P2:P1)+((size_t)s*G+(e/4*32+4*g4+e%4)/(64/G))*3; atomicAdd((U8*)o,(U8)M[e]); atomicAdd((U8*)o+1,(U8)(U4)Q[e]); atomicAdd((U8*)o+2,Q[e]>>32); M[e]=0; Q[e]=0; } } } TELL(1) } }
// ---- 32 -> 32 channels, 3x3, on the full grid (the convolution after the depth mix and the two of the first stage): x averaged and bent (ACT 2) or as it is (0), the answers written and averaged.
// A region: 32 lines x 16 places, 128 blocks of 2x2 places, one row of the unit's first matrix each: a block's answers need 4x4 places. The box: 34 lines of 18 entries for each quarter of the channels, first the 9 even entries of every line, then the 9 odd ones, so that every second place lies side by side.
// A place of the 4x4 is a neighbour of one, two or four places of the block: the unit reads it once and keeps it for them (unit_again).
// One thread brings the raw numbers, a region ahead, as whole lines (big copies); eight warps average and bend them into the box; one thread starts the unit; eight warps write the answers and add them up in registers, over 8 regions side by side (a chunk; blocks begin and end with one), then over 16 lanes.
// Shared memory hands out 8 pieces of 16 bytes a clock, one from each of its 8 columns: the odd entries lie SO=309 further and the quarters SE=615, so that the 8 pieces of two neighbouring places lie in 8 different columns
#ifndef BOXES
#define BOXES 2
#endif
#ifndef RAWS
#define RAWS 3
#endif
#ifndef SODD
#define SODD 309                                                                // how much further the odd entries lie
#endif
#ifndef SPAD
#define SPAD 0
#endif
static const int SN=BOXES,SR=RAWS,SC=8,SO=SODD,SE=SO+34*9+SPAD,SS=4*SE*16,SH=34*18*32+64,SW=18*1024,STH=18*32,SBELLS=2*SR+SN+8,SALL=SN*SS+SR*2*SH+SW+256+256+SBELLS*8+16;
DEV int en(int lx){ return lx/2+(lx&1?SO:0); }                                  // where entry lx of the box's first line lies; a line is 9 further
template<class T,int ACT> __global__ void __launch_bounds__(STH,1) same(Begin l,Norm o,int G1,int way,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,nc=(l.rx+SC-1)/SC; const size_t HW=(size_t)l.H*l.W; auto starts=[&](int b){ const int c=(int)((I8)b*(l.B*l.ry*nc)/gridDim.x); return c/nc*l.rx+c%nc*SC; }; const int i0=starts(blockIdx.x),NR=starts(blockIdx.x+1)-i0; Spot at=spot(l,i0,32,16);
  char*const R=shm+SN*SS,*const W=R+SR*2*SH; float2*const sh=(float2*)(W+SW); float*const ab=(float*)(sh+32); U8*const bar=(U8*)(ab+64),*const there=bar,*const used=bar+SR,*const full=bar+2*SR,*const done=full+SN,*const read=done+4; U4*const tmp=(U4*)(bar+SBELLS);
  if(w==16){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<SR;++k) bar_new(there+k),bar_new(used+k,8); for(int k=0;k<SN;++k) bar_new(full+k,8); for(int k=0;k<4;++k) bar_new(done+k),bar_new(read+k,8); } }
  for(int k=t;k<SW/16;k+=STH) ((uint4*)W)[k]=V[k]; to_unit(); __syncthreads(); const U4 col=*tmp;
  if(w<8){                                                                      // ---- bending: 4 threads a place, 64 places a round. Rounds 0..7: 4 lines of the box without its two outer columns; round 8: the last two lines and 32 places of the outer columns; round 9: the other 36
    const int c=t%4,q=t/4,ly8=q<32?32+q/16:(q-32)/2,lx8=q<32?1+q%16:(q&1)*17,ly9=16+q/2,lx9=(q&1)*17,rp=way&1?32:64,st=4*18*rp; const U4 box=fixed_at(shm)+c*SE*16,own=(U4)(q/16*9+en(1+q%16))*16,e8=(U4)(ly8*9+en(lx8))*16,e9=(U4)(ly9*9+en(lx9))*16; const U4 raw=fixed_at(R)+(way&1?c/2*SH+c%2*16:c*16),r0=(U4)((q/16*18+1+q%16)*rp),r8=(U4)((ly8*18+lx8)*rp),r9=(U4)((ly9*18+lx9)*rp); float A[8],E[8]; int sq=-1; CLOCK(8)
    auto in0=[&](const Spot&a){ return q>=16||a.y>0; }; auto in8=[&](const Spot&a){ const int y=a.y+ly8-1,x=a.x+lx8-1; return y>=0&&y<l.H&&x>=0&&x<l.W; }; auto in9=[&](const Spot&a){ const int y=a.y+ly9-1,x=a.x+lx9-1; return y<l.H&&x>=0&&x<l.W; };
    auto two_=[&](U4 r1,U4 r2,U4 p1,U4 p2,bool i1,bool i2){ const uint4 v=sh_get(r1,0),v2=sh_get(r2,0); U4 d[8]={v.x,v.y,v.z,v.w,v2.x,v2.y,v2.z,v2.w}; if(ACT){ float y[16];
        UNROLL
        for(int k=0;k<8;++k) y[2*k]=lo<T>(d[k]),y[2*k+1]=hi<T>(d[k]);
        UNROLL
        for(int k=0;k<16;++k) y[k]=bend<ACT>(__fmaf_rn(A[k&7],y[k],E[k&7]));
        UNROLL
        for(int k=0;k<8;++k) d[k]=pack<T>(y[2*k],y[2*k+1]); }
      if(!i1) d[0]=d[1]=d[2]=d[3]=0; if(!i2) d[4]=d[5]=d[6]=d[7]=0;
      sh_put(p1,0,make_uint4(d[0],d[1],d[2],d[3])); sh_put(p2,0,make_uint4(d[4],d[5],d[6],d[7])); };
    for(int j=0,jr=0,jb=0;j<NR;++j){ const Spot me=at; on(l,at,32,16); TICK(2) bar_wait(there+jr,(j/SR)&1); TICK(0) if(j>=SN) bar_wait(done+((j-SN)&3),((j-SN)>>2)&1); TICK(1)
      if(ACT&&me.s!=sq){ sq=me.s; meet(1,256); if(t<o.G){ float a,b; finish(Px+((size_t)sq*o.G+t)*3,o.N,o.cv,o.cm,o.eps,a,b); sh[t]=make_float2(a,b); } meet(1,256); if(t<32) line(sh,o,32/o.G,t,ab[t],ab[32+t]); meet(1,256);
        UNROLL
        for(int e=0;e<8;++e) A[e]=ab[c*8+e],E[e]=ab[32+c*8+e]; TICK(3) }
      const U4 from=raw+jr*2*SH,to=box+jb*SS; const bool last=q<36; U4 r=from+r0;
      UNROLL
      for(int e=0;e<8;e+=2){ two_(r,r+st,to+own+e*(4*9*16),to+own+(e+1)*(4*9*16),e>0||in0(me),true); r+=2*st; }
      const bool i8=in8(me); two_(from+r8,last?from+r9:from+r8,to+e8,last?to+e9:to+e8,i8,last?in9(me):i8);
      to_unit(); warp_meet(); if(t%32==0) bar_arrive(full+jb),bar_arrive(used+jr); jr=jr+1==SR?0:jr+1; jb=jb+1==SN?0:jb+1; }
    TICK(2) TELL(0) }
  else if(w<16){                                                                // ---- reading: a lane is one block of 2x2 places, four warps take its first 16 channels, four the others
    const int v=w/4-2,r=t%128,grp=(16*v+channel16(t%16))/(32/G1); const U4 from=col+v*16+((U4)(w%4*32)<<16); const long ps=way&2?2:4,ln=l.W*ps; uint4*const Y0=Y+(way&2?v*HW*2:(size_t)v*2)+(long)(r/8*2)*ln+r%8*2*ps; Tot a={0,0,0,0,0}; float m[16],q[16]; CLOCK(8)
    UNROLL
    for(int k=0;k<16;++k) m[k]=q[k]=0;
    for(int j=0;j<NR;++j){ const int s=at.s; const bool end=at.x+16==l.W||(at.x>>4)%SC==SC-1; uint4*const y=Y0+(size_t)s*HW*4+(long)at.y*ln+at.x*ps; on(l,at,32,16); TICK(2) bar_wait(done+(j&3),(j>>2)&1); unit_seen(); TICK(0)
      UNROLL
      for(int k=0;k<4;++k){ float f[16]; tm_read<16>(f,from+(j&3)*128+k*32); tm_ready(); if(k==3){ unit_free(); warp_meet(); if(t%32==0) bar_arrive(read+(j&3)); } U4 d[8];
        UNROLL
        for(int e=0;e<8;++e) d[e]=pack<T>(f[2*e],f[2*e+1]);
        put32(y+k/2*ln+k%2*ps,d);
        UNROLL
        for(int e=0;e<16;++e) m[e]+=f[e],q[e]=__fmaf_rn(f[e],f[e],q[e]); }
      TICK(1) if(end){ whole16(a,m,q);
        UNROLL
        for(int k=0;k<16;++k) m[k]=q[k]=0;
        if(j+1==NR||at.s!=s){ I8*const d=P+((size_t)s*G1+grp)*3; atomicAdd((U8*)d,(U8)a.m); atomicAdd((U8*)d+1,(U8)a.a); atomicAdd((U8*)d+2,((U8)a.c<<32)|a.b); if(a.bad) atomicAdd(over+s,1); a={0,0,0,0,0}; } } TICK(3) } TELL(1) }
  else if(w==16){ const U8 B0=matrix(W,512,128); const U4 id=order<T>(32); CLOCK(8) // ---- one warp starts the unit: 2 x 16 channels, 16 places of the window, the places of the block that touch it
    for(int j=0,jb=0;j<NR;++j){ TICK(2) bar_wait(full+jb,(j/SN)&1); TICK(0) if(j>3) bar_wait(read+(j&3),((j>>2)-1)&1); unit_seen(); TICK(1)
      if(elect()){ const U8 A0=matrix(shm+jb*SS,SE*16,2*9*16); const U4 to=col+(j&3)*128;
        UNROLL
        for(int h=0;h<2;++h)
          UNROLL
          for(int n=0;n<16;++n){ const int dy=n/4,dx=n%4; const U8 A=A0+(U8)(h*2*SE+dy*9+en(dx)); bool first=true;
            UNROLL
            for(int k=0;k<4;++k){ const int ky=dy-k/2,kx=dx-k%2; if(ky<0||ky>2||kx<0||kx>2) continue; const U8 B=B0+(U8)((h*9+ky*3+kx)*64); const bool keep=h||ky||kx; if(first) unit_first(to+k*32,A,B,id,keep); else unit_again(to+k*32,A,B,id,keep); first=false; } }
        bar_after(done+(j&3)); } jb=jb+1==SN?0:jb+1; }
    TICK(2) TELL(2) for(int j=max(NR-4,0);j<NR;++j) bar_wait(read+(j&3),(j>>2)&1); tm_give(col,512); }
  else{ const U4 raw=fixed_at(R),bell=fixed_at(there); for(int j=0,jr=0;j<NR;++j){            // ---- one warp brings the raw lines: a region's 34 lines of 18 places, as far as they lie in the picture
    const int s=at.s,y0=at.y-1,x0=at.x-1,ya=max(y0,0),yb=min(y0+34,l.H),xa=max(x0,0),xb=min(x0+18,l.W); on(l,at,32,16); if(j>=SR) bar_wait(used+jr,(j/SR-1)&1);
    if(elect()){ bring_expect(there+jr,(yb-ya)*(xb-xa)*64); const U4 b=bell+jr*8; const int e=(ya-y0)*18+xa-x0,rp=way&1?32:64,n=(xb-xa)*rp; const long up=(long)l.W*(rp/16); U4 to=raw+jr*2*SH+e*rp; const uint4*f=X+(size_t)s*HW*4+((size_t)ya*l.W+xa)*(rp/16); int k=yb-ya;
      if(way&1){ const uint4*g=f+HW*2; for(;k>0;--k){ bring_at(to,f,n,b); bring_at(to+SH,g,n,b); to+=18*32; f+=up; g+=up; } } else for(;k>0;--k){ bring_at(to,f,n,b); to+=18*64; f+=up; } }
    jr=jr+1==SR?0:jr+1; } } }
// ---- handles. X: (B, H, W, 24) 16-bit numbers: a zero, the layers, zeros; V: weights as alone_table() and two_table() in start.py lay them. -1: not a shape these steps can do
extern "C" int alonex(ST q,int half,int B,int H,int W,int D,int G,const void*X,const void*V,I8*P,int*over){ if(H%AL||W%16||(D!=16&&D!=17)||16%G) return -1; const Begin l={H,W,D,B,W/16,H/AL,B*(W/16)*(H/AL),0};
  return half?launch(alone<HF>,min(units(),l.items),ATH,AALL,q,l,G,(const uint4*)X,(const uint4*)V,P,over):launch(alone<BF>,min(units(),l.items),ATH,AALL,q,l,G,(const uint4*)X,(const uint4*)V,P,over); }
extern "C" int twox(ST q,int half,int act,int B,int H,int W,int D,int G0,int G1,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,void*Y,I8*P,int*over){ if(H%16||W%8||D!=17||16%G0||16%G1) return -1; const Begin l={H,W,D,B,W/8,H/16,B*(W/8)*(H/16),0};
  Norm o; o.G=G0; o.N=(I8)H*W*D*(16/G0); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0; static_assert(QALL<=232448,"shared memory");
#define RUN(T,A) launch(two<T,A>,min(units(),B*(H/16)*((W/8+QC-1)/QC)),QTH,QALL,q,l,o,G1,(const uint4*)X,Px,(const uint4*)V,(uint4*)Y,P,over)
  return half?(act==1?RUN(HF,1):RUN(HF,2)):(act==1?RUN(BF,1):RUN(BF,2)); }
// X: (B, 17, H, W, 16) 16-bit numbers, one layer a picture; w: 16 weights, wb: their shift; Y: (B, H, W, 32). The third number isn't used
extern "C" int mixx(ST q,int half,int,int B,int HW,int G,const void*X,const I8*P,float eps,const float*g,const float*b,const float*w,float wb,void*Y){ if(HW%128||16%G) return -1; Norm o; o.G=G; o.N=(I8)HW*17*(16/G); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0; const int items=B*(HW/128);
return half?launch(mix<HF>,min(units()*2,items),256,MALL,q,HW,items,(const uint4*)X,P,o,w,wb,(uint4*)Y):launch(mix<BF>,min(units()*2,items),256,MALL,q,HW,items,(const uint4*)X,P,o,w,wb,(uint4*)Y); }
// X: (B, H, W, 32) and its averages P for a norm of G groups (eps, g, b); R: (B, 2, H, W, 16), in blocks of 16 channels, with its own; Y: (B, H, W, 32)
extern "C" int closex(ST q,int half,int B,int HW,const void*X,const I8*P,int G,float eps,const float*g,const float*b,const void*R,const I8*Pr,int Gr,float epsr,const float*gr,const float*br,void*Y){ if(HW%64||32%G||32%Gr) return -1; const int items=B*(HW/64); auto norm=[&](int G,float eps,const float*g,const float*b){ Norm o; o.G=G; o.N=(I8)HW*(32/G); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0; return o; }; const Norm o=norm(G,eps,g,b),u=norm(Gr,epsr,gr,br);
  return half?launch(closing<HF>,min(units()*2,items),256,CALL,q,HW,items,(const uint4*)X,(const uint4*)R,P,o,Pr,u,(uint4*)Y):launch(closing<BF>,min(units()*2,items),256,CALL,q,HW,items,(const uint4*)X,(const uint4*)R,P,o,Pr,u,(uint4*)Y); }
// as closex; way 1: X lies in blocks of 16 channels like R; Y1, Y2: (B, 4, H/2, W/2, 16) in blocks of 16 channels, the answers of the 3x3 and the 2x2 convolution with step 2 (32 -> 64), P1, P2: their averages for norms of G1 and G2 groups; V: weights as turn_table() in start.py lays them
extern "C" int turnx(ST q,int half,int way,int B,int H,int W,const void*X,const I8*P,int G,float eps,const float*g,const float*b,const void*R,const I8*Pr,int Gr,float epsr,const float*gr,const float*br,const void*V,void*Y,void*Y1,I8*P1,int G1,void*Y2,I8*P2,int G2,int*over){ if(H%32||W%32||32%G||32%Gr||64%G1||64%G2) return -1; const Begin l={H,W,1,B,W/16,H/32,B*(W/16)*(H/32),0}; auto norm=[&](int G,float eps,const float*g,const float*b){ Norm o; o.G=G; o.N=(I8)H*W*(32/G); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0; return o; }; const Norm o=norm(G,eps,g,b),u=norm(Gr,epsr,gr,br); static_assert(TALL<=232448,"shared memory");
#define TURN(T) launch(turn<T>,min(units(),l.items/2),TTH,TALL,q,l,o,u,G1,G2,way,(const uint4*)X,P,(const uint4*)R,Pr,(const uint4*)V,(uint4*)Y,(uint4*)Y1,P1,(uint4*)Y2,P2,over)
  return half?TURN(HF):TURN(BF); }
// x, Y: (B, H, W, 32), or in blocks of 16 channels (B, 2, H, W, 16) with way 1 (x) and 2 (Y); act 0: x as it is, 2: averaged with Px (norm of G groups: eps, g, b) and bent (LeakyReLU); V: weights as same_table() in start.py lays them; P: averages of the answers for a norm of G1 groups
extern "C" int samex(ST q,int half,int act,int way,int B,int H,int W,int G,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,void*Y,I8*P,int G1,int*over){ if(H%32||W%16||32%G||32%G1||(act&&act!=2)) return -1; const Begin l={H,W,1,B,W/16,H/32,B*(W/16)*(H/32),0}; Norm o; o.G=G; o.N=(I8)H*W*(32/G); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0; static_assert(SALL<=232448,"shared memory");
#define SAME(T,A) launch(same<T,A>,min(units(),B*(H/32)*((W/16+SC-1)/SC)),STH,SALL,q,l,o,G1,way,(const uint4*)X,Px,(const uint4*)V,(uint4*)Y,P,over)
  return half?(act?SAME(HF,2):SAME(HF,0)):(act?SAME(BF,2):SAME(BF,0)); }
