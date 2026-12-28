// The way up of Reader V5 around its wide layers, for Blackwell cards. Four steps instead of thirteen a level:
//   stats:   from mean and spread of the depth to 16 numbers a place, through their 3x3 convolution, with averages
//   join:    what comes across (averaged, bent) and those 16 through one 1x1 convolution, plus the level below twice as large, rounded once, with averages
//   bent:    average, bend, write, and the averages of what was written
//   head:    average, bend and the last 1x1 convolution to one 32-bit number a place
// Several blocks share a compute unit, so one works while another waits for memory. Averages: 32-bit float sums over chunks of 16 places that depend on the place in the square only, then whole numbers.
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static int units(){ return 3; }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ const unsigned __int128 v=(((unsigned __int128)c<<64)|((U8)b<<32)|a)+z; a=(U4)v; b=(U4)(v>>32); c=(U4)(v>>64); }
static inline long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; return (long long)rint((double)x); }
#define SHM(name) char*const name=emu_shm;
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); full(f)<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, %4;\n\taddc.u32 %2, %2, 0;":"+r"(a),"+r"(b),"+r"(c):"r"((U4)z),"r"((U4)(z>>32))); }
#define SHM(name) extern __shared__ __align__(128) char name[];
#endif
#ifdef CLOCKS                                                                   // for measuring: how long the first thread of a block takes from mark to mark
__device__ unsigned long long clk[16]; extern "C" void clocksx(unsigned long long*o){ cudaMemcpyFromSymbol(o,clk,sizeof clk); unsigned long long z[16]={0}; cudaMemcpyToSymbol(clk,z,sizeof clk); }
#define START unsigned long long c_[8]={0,0,0,0,0,0,0,0}; long long l_=clock64();
#define TICK(n) if(threadIdx.x==0){ const long long n_=clock64(); c_[n]+=n_-l_; l_=n_; }
#define TELL(n) if(threadIdx.x==0) for(int k=0;k<8;++k) atomicAdd(clk+k,c_[k]);
#else
#define START
#define TICK(n)
#define TELL(n)
#endif
static int most=4; extern "C" void upways(int n){ most=n; }                     // blocks a compute unit (for measuring)
#ifndef EMU
__host__ __device__
#endif
static int ce2(size_t a,size_t b){ return (int)((a+b-1)/b); }
struct Up{ int H,W,B,C,N,G,items,parts; };                                      // squares of H x W places; C numbers a place in, N out, G groups of the averages handed on; parts: the N answers in shares, each block one share
// ---- sums over a warp: 32 numbers in every lane -> lane i holds the sum of all lanes' number i (31 exchanges)
#ifdef EMU
static float emu_give[1024][32];
DEV void fold(float*v){ const int t=threadIdx.x,l=t%32; for(int s=16;s;s>>=1){ for(int k=0;k<s;++k) emu_give[t][k]=l&s?v[k]:v[k+s]; emu::yield(2); for(int k=0;k<s;++k) v[k]=(l&s?v[k+s]:v[k])+emu_give[t^s][k]; emu::yield(2); } }
#else
template<int S> DEV void fold_(float*v){ const bool up=threadIdx.x&S;
  UNROLL
  for(int k=0;k<S;++k){ const float give=up?v[k]:v[k+S]; v[k]=(up?v[k+S]:v[k])+__shfl_xor_sync(0xffffffffu,give,S); } }
DEV void fold(float*v){ fold_<16>(v); fold_<8>(v); fold_<4>(v); fold_<2>(v); fold_<1>(v); }
#endif
// a lane's total: either a sum (kept in 64 bits, * 2^16) or a sum of squares (* 2^32, in 96 bits)
struct One{ I8 m; U4 c,bad; }; DEV void clear(One&o){ o={0,0,0}; }
DEV void add_sum(One&o,float s){ o.m+=__float2ll_rn(s*UP); }
DEV void add_squares(One&o,float q){ U4 x=(U4)o.m,y=(U4)((U8)o.m>>32); add96(x,y,o.c,(U8)__float2ll_rn(q*4294967296.f)); o.m=(I8)(((U8)y<<32)|x); o.bad|=!(q<1073741824.f); }
// totals of the block's WN warps together, then into the square's. The warps are in `sets` halves with channels of their own, or all hold the same ones; which(j,set) tells a lane's channel and whether it is a sum of squares
template<int NB,int WN,class W> DEV void hand_in(One*a,I8*sc,int sets,W which,I8*P,int per,int*over){ static const int TH=WN*32; const int t=threadIdx.x; __syncthreads();
  UNROLL
  for(int j=0;j<NB;++j){ sc[(j*TH+t)*2]=a[j].m; sc[(j*TH+t)*2+1]=a[j].c; } __syncthreads();
  if(t/32<sets)
    UNROLL
    for(int j=0;j<NB;++j){ I8 s=0; U8 lo2=0,hi2=0; const int set=t/32,at=(j*TH+set*(TH/sets)+t%32)*2; for(int w=0;w<WN/sets;++w){ const I8 x=sc[at+w*64]; s+=x; lo2+=(U4)x; hi2+=((U8)sc[at+w*64+1]<<32)|((U8)x>>32); } int ch; bool sq; which(j,set,ch,sq); I8*const d=P+ch/per*3; if(sq){ atomicAdd((U8*)d+1,lo2); atomicAdd((U8*)d+2,hi2); } else atomicAdd((U8*)d,(U8)s); }
  bool bad=false;
  UNROLL
  for(int j=0;j<NB;++j) bad|=a[j].bad!=0,clear(a[j]);
  if(bad) atomicAdd(over,1); __syncthreads(); }
#ifdef EMU
DEV float root(float x){ return sqrtf(x); }
#else
DEV float root(float x){ float r; asm("sqrt.approx.f32 %0, %1;":"=f"(r):"f"(x)); return r; }                                    // off by at most 2^-23 of itself; rounded to 16 bits right after
#endif
DEV float4 add4(float4 a,float4 b){ return make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w); }
// ---- mean and spread (4 + 4 numbers) -> those, the distance of the means from the mean of their 5x5 neighbours (zeros outside, always over 25), their steepness -> 3x3 convolution 16 -> 16.
// A region is 16 lines x 32 places, four tiles of 16 lines x 8 places; several small blocks share a unit, so that one works while others wait for memory
template<class T> __global__ void __launch_bounds__(128,4) stats(Up l,const float4*__restrict__ F,const uint4*__restrict__ V,uint4*__restrict__ Z,I8*__restrict__ P,int*over){
  SHM(shm) static const int R=32,RY=16,BX=R+2,BY=RY+2,MX=R+6,MY=RY+6,NB=BX*BY,NM=MX*MY,JM=(NM+127)/128,JB=(NB+127)/128,NS=MY*BX,NA=NB*16; const int t=threadIdx.x,w=t/32,rx=ce2(l.W,R),rs=rx*ce2(l.H,RY),i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x);
  char*const A=shm,*const Bw=A+2*NA; float4*const M=(float4*)(Bw+4608),*const S5=M+NM; I8*const sc=(I8*)M; U8*const bell=(U8*)(S5+NS); U4*const tmp=(U4*)(bell+1);
  if(w==0){ tm_take(tmp,64); tm_permit(); if(elect()) bar_new(bell); } for(int k=t;k<288;k+=128) ((uint4*)Bw)[k]=V[k]; __syncthreads(); const U4 col=*tmp; One a[1]; clear(a[0]); const float4 none={0,0,0,0}; START
  for(int i=i0;i<i1;++i){ const int s=i/rs,r=i%rs,y0=r/rx*RY,x0=r%rx*R; const float4*const f=F+(size_t)s*l.H*l.W*2;
    { float4 m[JM],v[JB];                                                       // the means go into M, the spreads, rounded, straight into their place of the convolution's input
      UNROLL
      for(int j=0;j<JM;++j){ const int k=t+j*128,y=y0+k/MX-3,x=x0+k%MX-3; m[j]=k<NM&&y>=0&&x>=0&&y<l.H&&x<l.W?f[((size_t)y*l.W+x)*2]:none; }
      UNROLL
      for(int j=0;j<JB;++j){ const int k=t+j*128,y=y0+k/BX-1,x=x0+k%BX-1; v[j]=k<NB&&y>=0&&x>=0&&y<l.H&&x<l.W?f[((size_t)y*l.W+x)*2+1]:none; } TICK(0)
      UNROLL
      for(int j=0;j<JM;++j) if(t+j*128<NM) M[t+j*128]=m[j];
      UNROLL
      for(int j=0;j<JB;++j) if(t+j*128<NB) ((uint2*)A)[(t+j*128)*2+1]=make_uint2(pack<T>(v[j].x,v[j].y),pack<T>(v[j].z,v[j].w)); }
    __syncthreads(); TICK(1)
    if(t<MY*5){ const int y=t/5,g=t%5*7; const float4*const q=M+y*MX+g; float4*const o=S5+y*BX+g; float4 e[5];              // five across: a thread does seven places side by side
      UNROLL
      for(int k=0;k<4;++k) e[k+1]=q[k];
      UNROLL
      for(int k=0;k<7;++k) if(g+k<BX){
          UNROLL
          for(int n=0;n<4;++n) e[n]=e[n+1];
          e[4]=q[k+4]; o[k]=add4(add4(add4(e[0],e[1]),add4(e[2],e[3])),e[4]); } } __syncthreads(); TICK(2)
    if(t<BX*3){ const int bx=t%BX,g=t/BX*6,x=x0+bx-1; const float4*const q=S5+g*BX+bx,*const c=M+(g+2)*MX+bx+2; float4 e[5],m0=c[0];          // five down: a thread does six places below each other
      UNROLL
      for(int k=0;k<4;++k) e[k+1]=q[k*BX];
      UNROLL
      for(int k=0;k<6;++k){ const int by=g+k,y=y0+by-1; if(by>=BY) break;
        UNROLL
        for(int n=0;n<4;++n) e[n]=e[n+1];
        e[4]=q[(k+4)*BX]; const float4 a4=add4(add4(add4(e[0],e[1]),add4(e[2],e[3])),e[4]),dn=c[(k+1)*MX],rt=c[k*MX+1]; uint2 p=make_uint2(0,0); uint4 z=make_uint4(0,0,0,0); if(y>=0&&x>=0&&y<l.H&&x<l.W){ const float4 R1=x+1<l.W?rt:m0,D1=y+1<l.H?dn:m0; const float M4[4]={m0.x,m0.y,m0.z,m0.w},R4[4]={R1.x,R1.y,R1.z,R1.w},D4[4]={D1.x,D1.y,D1.z,D1.w},A4[4]={a4.x,a4.y,a4.z,a4.w}; float e4[4],g4[4];
          UNROLL
          for(int n=0;n<4;++n){ const float dx=R4[n]-M4[n],dy=D4[n]-M4[n]; e4[n]=fabsf(M4[n]-A4[n]*.04f); g4[n]=root(__fmaf_rn(dx,dx,dy*dy)+1e-6f); }
          p=make_uint2(pack<T>(m0.x,m0.y),pack<T>(m0.z,m0.w)); z=make_uint4(pack<T>(e4[0],e4[1]),pack<T>(e4[2],e4[3]),pack<T>(g4[0],g4[1]),pack<T>(g4[2],g4[3])); }
        ((uint2*)A)[(by*BX+bx)*2]=p; ((uint4*)(A+NA))[by*BX+bx]=z; m0=dn; } }
    to_unit(); __syncthreads(); TICK(3)
    if(w==0&&elect()){ const U8 A0=matrix(A,NA,BX*16),B0=matrix(Bw,256,128);
      for(int k=0;k<4;++k)
        UNROLL
        for(int q=0;q<9;++q) unit(col+k*16,A0+(U8)(q/3*BX+k*8+q%3),B0+(U8)(q*32),order<T>(16),q>0);
      bar_after(bell); }
    warp_meet(); bar_wait(bell,(i-i0)&1); unit_seen(); TICK(4) float v[32];
    UNROLL
    for(int k=0;k<32;++k) v[k]=0;
    UNROLL
    for(int h=0;h<4;++h){ const int k=h,row=w*32+t%32,y=y0+row/8,x=x0+k*8+row%8; float o[16]; tm_read<16>(o,(col+k*16)|((U4)(w*32)<<16)); tm_ready(); if(h==3) unit_free(); U4 d[8]; const bool in=y<l.H&&x<l.W;
      UNROLL
      for(int e=0;e<8;++e){ d[e]=pack<T>(o[2*e],o[2*e+1]); const float x0_=in?lo<T>(d[e]):0.f,x1_=in?hi<T>(d[e]):0.f; v[2*e]+=x0_; v[2*e+1]+=x1_; v[16+2*e]=__fmaf_rn(x0_,x0_,v[16+2*e]); v[17+2*e]=__fmaf_rn(x1_,x1_,v[17+2*e]); }
      if(in){ uint4*const z=Z+(((size_t)s*l.H+y)*l.W+x)*2; z[0]=make_uint4(d[0],d[1],d[2],d[3]); z[1]=make_uint4(d[4],d[5],d[6],d[7]); } }
    fold(v); if(t%32<16) add_sum(a[0],v[0]); else add_squares(a[0],v[0]); __syncthreads(); TICK(5)
    if(i+1==i1||(i+1)/rs!=s) hand_in<1,4>(a,sc,1,[&](int,int,int&ch,bool&sq){ ch=t%16; sq=t%32>=16; },P+(size_t)s*l.G*3,16/l.G,over+s); TICK(6) }
  if(w==0) tm_give(col,64); TELL(0) }
// ---- J = [Y averaged and bent (C channels), Z averaged and bent (16)] -> 1x1 convolution to N; plus X (N channels, half the size) twice as large (3/4 and 1/4 of the neighbours, the edge repeated), plus a shift.
// KP: 16 channels of J at a time; TL: tiles of 8 lines x 16 places in a region. The answers take the place of J once the unit is done. SP: places lie an odd number of 16-byte pieces apart, so that 32 threads don't all want the same memory bank. What is read from the card's memory lies side by side as far as possible, and the answers go back in whole lines
template<class T,int N,int KP,int TL,int TH> __global__ void __launch_bounds__(TH,(TH==128?4:KP>8?1:2)) join(Up l,Norm oy,Norm oz,const uint4*__restrict__ Y,const I8*__restrict__ Py,const uint4*__restrict__ Z,const I8*__restrict__ Pz,const uint4*__restrict__ V,const uint4*__restrict__ X,const float*__restrict__ sh,uint4*__restrict__ S,I8*__restrict__ P,int*over){
  SHM(shm) static const int KN=N/8,CW=N<=32?32:N<=64?64:N<=128?128:256,SP=KN|1,LY=4*TL+2,NL=LY*10*KN,JL=(NL+TH-1)/TH,WN=TH/32,SPLIT=TL*4<WN,HP=SPLIT?1:TL*4/WN,KY=2*KP-2,QY=KY%4==0?4:2,PB=KY/QY,JP=TL*4*QY/WN,JZ=TL*8/WN,LP=32/QY,N16=(N+15)/16,AT=SPLIT?N16/2:N16; const int t=threadIdx.x,w=t/32,CJ=KP*16,rx=l.W/16,rs=rx*(l.H/(8*TL)),nb=gridDim.x/l.parts,part=blockIdx.x/nb,b0=blockIdx.x%nb,i0=(int)((I8)b0*l.items/nb),i1=(int)((I8)(b0+1)*l.items/nb),NW=KP*N*2,KS=l.N/8,kp=part*KN;
  char*const A=shm,*const Bw=A+TL*KP*4096; uint4*const lowr=(uint4*)(Bw+NW*16),*const ans=(uint4*)A; float2*const ab=(float2*)(lowr+LY*10*SP),*const nm=ab+CJ; U8*const bell=(U8*)(nm+64); U4*const tmp=(U4*)(bell+1);
  if(w==0){ tm_take(tmp,TL*CW); tm_permit(); if(elect()) bar_new(bell); }
  for(int k=t;k<NW;k+=4*TH){ uint4 v[4];
    UNROLL
    for(int j=0;j<4;++j) if(k+j*TH<NW) v[j]=V[(size_t)part*NW+k+j*TH];
    UNROLL
    for(int j=0;j<4;++j) if(k+j*TH<NW) ((uint4*)Bw)[k+j*TH]=v[j]; }
  __syncthreads(); const U4 col=*tmp; One a[AT];
  UNROLL
  for(int k=0;k<AT;++k) clear(a[k]);
  int sq=-1; const int h=l.H/2,wl=l.W/2,lane=t%32; START
  for(int i=i0;i<i1;++i){ const int s=i/rs,r=i%rs,y0=r/rx*8*TL,x0=r%rx*16,ly=y0/2-1,lx=x0/2-1; if(s!=sq){ sq=s; __syncthreads();
      for(int g=t;g<oy.G+oz.G;g+=TH){ const bool y=g<oy.G; const Norm&o=y?oy:oz; const int e=y?g:g-oy.G; float u1,v1; finish((y?Py:Pz)+((size_t)s*o.G+e)*3,o.N,o.cv,o.cm,o.eps,u1,v1); nm[g]=make_float2(u1,v1); } __syncthreads();
      for(int c=t;c<CJ;c+=TH){ float u1,v1; if(c<l.C) line(nm,oy,l.C/oy.G,c,u1,v1); else line(nm+oy.G,oz,16/oz.G,c-l.C,u1,v1); ab[c]=make_float2(u1,v1); } __syncthreads(); }
    { uint4 v[PB*JP],z[JZ],x4[JL]; const uint4*const ys=Y+((size_t)((U4)s*l.H+y0)*l.W+x0)*KY,*const zs=Z+((size_t)((U4)s*l.H+y0)*l.W+x0)*2,*const xs=X+(size_t)s*h*wl*KS+kp;
      UNROLL
      for(int b=0;b<PB;++b)
        UNROLL
        for(int j=0;j<JP;++j){ const int p=(w+WN*j)*LP+lane/QY; v[b*JP+j]=ys[((U4)(p/16)*l.W+p%16)*KY+b*QY+lane%QY]; }
      UNROLL
      for(int j=0;j<JZ;++j){ const int p=(w+WN*j)*16+lane/2; z[j]=zs[((U4)(p/16)*l.W+p%16)*2+lane%2]; }
      UNROLL
      for(int j=0;j<JL;++j){ const int k=min(t+j*TH,NL-1),q=k/KN,y=min(max(ly+q/10,0),h-1),x=min(max(lx+q%10,0),wl-1); x4[j]=xs[((size_t)y*wl+x)*KS+k%KN]; } TICK(0) put_read(); __syncthreads();                   // the last region's answers have left, everybody's
      auto put8=[&](uint4 q,const float2*u,int p,int c){ const U4 z4[4]={q.x,q.y,q.z,q.w}; U4 d[4];
        UNROLL
        for(int e=0;e<4;++e) d[e]=pack<T>(silu(__fmaf_rn(u[2*e].x,lo<T>(z4[e]),u[2*e].y)),silu(__fmaf_rn(u[2*e+1].x,hi<T>(z4[e]),u[2*e+1].y)));
        ((uint4*)A)[(p/128*2*KP+c)*128+p%128]=make_uint4(d[0],d[1],d[2],d[3]); };
      float2 u[8];
      UNROLL
      for(int b=0;b<PB;++b){ const int c=b*QY+lane%QY;
        UNROLL
        for(int e=0;e<8;++e) u[e]=ab[c*8+e];
        UNROLL
        for(int j=0;j<JP;++j) put8(v[b*JP+j],u,(w+WN*j)*LP+lane/QY,c); }
      UNROLL
      for(int e=0;e<8;++e) u[e]=ab[l.C+lane%2*8+e];
      UNROLL
      for(int j=0;j<JZ;++j) put8(z[j],u,(w+WN*j)*16+lane/2,KY+lane%2);
      UNROLL
      for(int j=0;j<JL;++j) if(t+j*TH<NL) lowr[(t+j*TH)/KN*SP+(t+j*TH)%KN]=x4[j]; TICK(1) }
    to_unit(); __syncthreads(); TICK(2)
    if(w==0&&elect()){ const U8 A0=matrix(A,2048,128),B0=matrix(Bw,N*16,128); for(int q=0;q<TL;++q)
        UNROLL
        for(int k=0;k<KP;++k) unit(col+q*CW,A0+(U8)((q*KP+k)*256),B0+(U8)(k*2*N),order<T>(N),k>0);
      bar_after(bell); }
    warp_meet(); bar_wait(bell,(i-i0)&1); unit_seen(); TICK(4) const int row=w%4*32+lane; const float*const e8=sh+kp*8;
    UNROLL
    for(int n=0;n<AT;++n){ const int c=SPLIT?w/4+2*n:n; const bool half=N%16!=0&&n==AT-1; float v[32];        // 16 channels at a time (24 channels: the last 8 alone, their two places apart)
      UNROLL
      for(int k=0;k<32;++k) v[k]=0;
      UNROLL
      for(int g=0;g<HP;++g){ const int tl=SPLIT?0:w/4+WN/4*g,p=tl*128+row,by=tl*8+row/16,bx=row%16,yy=y0+by,xx=x0+bx,ya=(yy+1)/2-1-ly,xa=(xx+1)/2-1-lx; const float fy=(yy&1)?.25f:.75f,fx=(xx&1)?.25f:.75f,w0=(1-fy)*(1-fx),w1=(1-fy)*fx,w2=fy*(1-fx),w3=fy*fx; const uint4*const q=lowr+(ya*10+xa)*SP+2*c; const U4 from=(col+tl*CW+c*16)|((U4)(w%4*32)<<16); float f[16]; if(half) tm_read<8>(f,from); else tm_read<16>(f,from); tm_ready();
        UNROLL
        for(int k=0;k<2;++k) if(!(half&&k)){ const uint4 a0=q[k],a1=q[SP+k],a2=q[10*SP+k],a3=q[11*SP+k]; const U4 b0[4]={a0.x,a0.y,a0.z,a0.w},b1[4]={a1.x,a1.y,a1.z,a1.w},b2[4]={a2.x,a2.y,a2.z,a2.w},b3[4]={a3.x,a3.y,a3.z,a3.w}; U4 d[4];
            UNROLL
            for(int e=0;e<4;++e){ const float u=__fmaf_rn(w3,lo<T>(b3[e]),__fmaf_rn(w2,lo<T>(b2[e]),__fmaf_rn(w1,lo<T>(b1[e]),w0*lo<T>(b0[e])))),v1=__fmaf_rn(w3,hi<T>(b3[e]),__fmaf_rn(w2,hi<T>(b2[e]),__fmaf_rn(w1,hi<T>(b1[e]),w0*hi<T>(b0[e])))); d[e]=pack<T>(u+f[8*k+2*e]+e8[c*16+8*k+2*e],v1+f[8*k+2*e+1]+e8[c*16+8*k+2*e+1]); const float x0_=lo<T>(d[e]),x1_=hi<T>(d[e]); const int at=half?16*(g&1)+2*e:8*k+2*e,sqs=half?at+8:at+16; v[at]+=x0_; v[at+1]+=x1_; v[sqs]=__fmaf_rn(x0_,x0_,v[sqs]); v[sqs+1]=__fmaf_rn(x1_,x1_,v[sqs+1]); }
            ans[p*SP+2*c+k]=make_uint4(d[0],d[1],d[2],d[3]); } }
      fold(v); if(half?(lane&8)!=0:lane>=16) add_squares(a[n],v[0]); else add_sum(a[n],v[0]); }
    unit_free(); to_unit(); __syncthreads(); TICK(5)
    if(l.parts==1&&SP==KN){ if(t%16==0) for(int y=t/16;y<8*TL;y+=TH/16) put(S+(((size_t)s*l.H+y0+y)*l.W+x0)*KS,ans+y*16*SP,256*KN); }
    else for(int p=t;p<TL*128;p+=TH) put(S+(((size_t)s*l.H+y0+p/16)*l.W+x0+p%16)*KS+kp,ans+p*SP,16*KN);
    if(i+1==i1||(i+1)/rs!=s){ put_read(); hand_in<AT,WN>(a,(I8*)A,SPLIT?2:1,[&](int j,int set,int&ch,bool&sqr){ const int c=SPLIT?2*j+set:j; const bool hf=N%16!=0&&c==N16-1; ch=c*16+(hf?lane%8:lane%16); sqr=hf?(lane&8)!=0:lane>=16; },P+((size_t)s*l.G+part*(l.G/l.parts))*3,l.N/l.G,over+s); } TICK(6) }
  put_done(); if(w==0) tm_give(col,TL*CW); TELL(0) }
// ---- average, bend, write, and the averages of what was written. A thread holds 8 channels and every `rows`th of the block's places; its share is one chunk
template<class T> __global__ void __launch_bounds__(256,3) bent(Up l,Norm o,int nb,const uint4*__restrict__ X,const I8*__restrict__ Px,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  __shared__ I8 sc[2048]; float2*const nm=(float2*)sc; const int t=threadIdx.x,K=l.C/8,rows=blockDim.x/K,k0=t%K,s=blockIdx.x/nb,b=blockIdx.x%nb,HW=l.H*l.W; all_groups(nm,Px,o,s); __syncthreads(); float a[8],e[8],m[8],q[8];
  UNROLL
  for(int k=0;k<8;++k){ line(nm,o,l.C/o.G,k0*8+k,a[k],e[k]); m[k]=q[k]=0; }
  const int p0=(int)((I8)b*HW/nb),p1=(int)((I8)(b+1)*HW/nb); const uint4*const x=X+(size_t)s*HW*K+k0; uint4*const y=Y+(size_t)s*HW*K+k0;
  if(t<rows*K) for(int p=p0+t/K;p<p1;p+=4*rows){ uint4 v[4];
    UNROLL
    for(int j=0;j<4;++j) if(p+j*rows<p1) v[j]=x[(size_t)(p+j*rows)*K];
    UNROLL
    for(int j=0;j<4;++j) if(p+j*rows<p1){ const U4 v4[4]={v[j].x,v[j].y,v[j].z,v[j].w}; U4 d[4];
        UNROLL
        for(int k=0;k<4;++k){ const float f=silu(__fmaf_rn(a[2*k],lo<T>(v4[k]),e[2*k])),g=silu(__fmaf_rn(a[2*k+1],hi<T>(v4[k]),e[2*k+1])); d[k]=pack<T>(f,g); m[2*k]+=f; m[2*k+1]+=g; q[2*k]=__fmaf_rn(f,f,q[2*k]); q[2*k+1]=__fmaf_rn(g,g,q[2*k+1]); }
        y[(size_t)(p+j*rows)*K]=make_uint4(d[0],d[1],d[2],d[3]); } }
  I8 sum=0,sq=0; bool bad=false; __syncthreads();
  if(t<rows*K)
    UNROLL
    for(int k=0;k<8;++k) sc[t*8+k]=__float2ll_rn(m[k]*UP),bad|=!(q[k]<1073741824.f);
  __syncthreads(); if(t<l.C) for(int r=0;r<rows;++r) sum+=sc[(r*K+t/8)*8+t%8]; __syncthreads();
  if(t<rows*K)
    UNROLL
    for(int k=0;k<8;++k) sc[t*8+k]=__float2ll_rn(q[k]*4294967296.f);
  __syncthreads(); if(t<l.C){ U8 lo2=0,hi2=0; for(int r=0;r<rows;++r){ sq=sc[(r*K+t/8)*8+t%8]; lo2+=(U4)sq; hi2+=(U8)sq>>32; } I8*const d=P+((size_t)s*l.G+t/(l.C/l.G))*3; atomicAdd((U8*)d,(U8)sum); atomicAdd((U8*)d+1,lo2); atomicAdd((U8*)d+2,hi2); } if(bad) atomicAdd(over+s,1); }
// ---- the last step of the net: average, bend, one weighted sum a place, in 32 bits throughout
template<class T> __global__ void head(Up l,Norm o,int nb,const uint4*__restrict__ X,const I8*__restrict__ Px,const float*__restrict__ v,float shift,float*__restrict__ Y){
  __shared__ float2 nm[64]; __shared__ float ab[64]; const int t=threadIdx.x,s=blockIdx.x/nb,b=blockIdx.x%nb,HW=l.H*l.W; all_groups(nm,Px,o,s); __syncthreads(); if(t<l.C) line(nm,o,l.C/o.G,t,ab[2*t],ab[2*t+1]); __syncthreads(); float a[24],e[24],w[24];
  UNROLL
  for(int k=0;k<24;++k) a[k]=ab[2*k],e[k]=ab[2*k+1],w[k]=v[k];
  for(int p=(int)((I8)b*HW/nb)+t;p<(int)((I8)(b+1)*HW/nb);p+=blockDim.x){ const size_t at=(size_t)s*HW+p; float y=shift; uint4 u[3];
    UNROLL
    for(int k=0;k<3;++k) u[k]=X[at*3+k];
    UNROLL
    for(int k=0;k<3;++k){ const U4 v4[4]={u[k].x,u[k].y,u[k].z,u[k].w};
      UNROLL
      for(int j=0;j<4;++j){ const int c=k*8+2*j; y=__fmaf_rn(w[c],silu(__fmaf_rn(a[c],lo<T>(v4[j]),e[c])),y); y=__fmaf_rn(w[c+1],silu(__fmaf_rn(a[c+1],hi<T>(v4[j]),e[c+1])),y); } }
    Y[at]=y; } }
// ---- handles. All arrays channels last. stats: F (B, H*W, 8) 32-bit floats, V the 3x3 weights as up.py's stat() lays them. join: V as up.py's joined(). -1: not a shape these steps can do
static Norm nrm(int H,int W,int C,int G,float eps,const float*g,const float*b){ Norm o; o.G=G; o.N=(I8)H*W*(C/G); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0; return o; }
extern "C" int statsx(ST q,int half,int B,int H,int W,int G,const void*F,const void*V,void*Z,I8*P,int*over){ if(16%G) return -1; const Up l={H,W,B,16,16,G,B*ce2(H,16)*ce2(W,32),1}; const size_t n=2*34*18*16+4608+38*22*16+34*22*16+16; return launch(half?stats<HF>:stats<BF>,min(most*units(),l.items),128,n,q,l,(const float4*)F,(const uint4*)V,(uint4*)Z,P,over); }
extern "C" int joinx(ST q,int half,int B,int H,int W,int C,int N,int Gy,int Gz,int G,float ey,float ez,const float*gy,const float*by,const float*gz,const float*bz,const void*Y,const I8*Py,const void*Z,const I8*Pz,const void*V,const void*X,const float*sh,void*S,I8*P,int*over){ if(W%16||C%16||C%Gy||16%Gz||N%G||Gy+Gz>64) return -1; const Norm oy=nrm(H,W,C,Gy,ey,gy,by),oz=nrm(H,W,16,Gz,ez,gz,bz);
  const int CJ=C+16,one=N>96?128:N; if(N%one||G%(N/one)) return -1;
#define JOIN(M,K,TL,TH) if(one==M&&CJ==K*16){ if(H%(8*TL)) return -1; const Up l={H,W,B,C,N,G,B*(H/(8*TL))*(W/16),N/one}; const size_t n=(size_t)TL*K*4096+K*M*32+(4*TL+2)*10*(M/8|1)*16+(CJ+64)*8+16; const int per=(int)min((size_t)most,(size_t)232448/n); if(!per) return -1; return launch(half?join<HF,M,K,TL,TH>:join<BF,M,K,TL,TH>,min(ce2(per*units(),l.parts),l.items)*l.parts,TH,n,q,l,oy,oz,(const uint4*)Y,Py,(const uint4*)Z,Pz,(const uint4*)V,(const uint4*)X,sh,(uint4*)S,P,over); }
  JOIN(24,2,2,128) JOIN(48,4,2,128) JOIN(96,7,2,256) JOIN(128,17,1,256) return -1; }
extern "C" int bentx(ST q,int half,int B,int H,int W,int C,int Gx,int G,float eps,const float*g,const float*b,const void*X,const I8*Px,void*Y,I8*P,int*over){ if(C%8||C%Gx||C%G||Gx>64) return -1; const Up l={H,W,B,C,C,G,0,1}; const int rows=256/(C/8),nb=max(1,H*W/(rows*64)); GO(B*nb,256,q,(half?bent<HF>:bent<BF>))(l,nrm(H,W,C,Gx,eps,g,b),nb,(const uint4*)X,Px,(uint4*)Y,P,over); return (int)cudaGetLastError(); }
extern "C" int headx(ST q,int half,int B,int H,int W,int C,int Gx,float eps,const float*g,const float*b,const void*X,const I8*Px,const float*v,float shift,float*Y){ if(C!=24||Gx>24) return -1; const Up l={H,W,B,C,1,0,0,1}; const int nb=max(1,H*W/2048); GO(B*nb,256,q,(half?head<HF>:head<BF>))(l,nrm(H,W,C,Gx,eps,g,b),nb,(const uint4*)X,Px,v,shift,Y); return (int)cudaGetLastError(); }
