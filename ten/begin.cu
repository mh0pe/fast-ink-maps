// The steps on the largest grids, and the small ones that were too slow, on the matrix unit of Blackwell cards. Same meaning as the steps of the same name in ten.cu; only the weights lie differently (host: begin.py).
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static int units(){ return 3; }
#else
static int fail(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail(); f<<<nb,th,bytes,q>>>(a...); return fail(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
#endif
#ifdef EMU
#define SHM char*const shm=emu_shm
#else
#define SHM extern __shared__ __align__(128) char shm[]
#endif
// for measuring: where each group of threads spends its time (one thread of each warp counts), and steps left out
#ifdef CLOCKS
static int skip_=0; extern "C" void skipx(int s){ skip_=s; }
#define CLOCK(n) U4 tick_[n]={}; U4 last_=clock();
#define TICK(i) { const U4 n_=clock(); tick_[i]+=n_-last_; last_=n_; }
#define TELL(role) if(threadIdx.x%32==0) for(int i_=0;i_<12;++i_) atomicAdd(((unsigned long long*)over)+64+role*12+i_,(unsigned long long)tick_[i_]);
#else
#define CLOCK(n)
#define TICK(i)
#define TELL(role)
#endif
static int ce(size_t a,size_t b){ return (int)((a+b-1)/b); }
static Norm norm(I8 D,int C,int G,float eps,const float*g,const float*b,const float*cb){ Norm o; o.G=G; o.N=D*(C/G); const double N=(double)o.N; o.cv=(float)(1./4294967296./N/N); o.cm=(float)(1./65536./N); o.eps=eps; o.g=g; o.b=b; o.cb=cb; return o; }
#define TWO(E) (half?(E<HF>):(E<BF>))
DEV uint4 four(const U4*a){ return make_uint4(a[0],a[1],a[2],a[3]); }
DEV float mad(float a,float b,float c){ return __fmaf_rn(a,b,c); }
// ---- two 32-bit floats side by side in a 64-bit register: Blackwell adds and multiplies both in one instruction (PTX .f32x2), each with exactly the answer it would have alone. One number for both (twice) and swapped ones (swap) cost nothing
struct Duo{ U8 v; };
#ifdef EMU
DEV Duo duo(float a,float b){ return {(U8)__float_as_uint(a)|((U8)__float_as_uint(b)<<32)}; } DEV float at0(Duo a){ return __uint_as_float((U4)a.v); } DEV float at1(Duo a){ return __uint_as_float((U4)(a.v>>32)); }
DEV Duo add(Duo a,Duo b){ return duo(at0(a)+at0(b),at1(a)+at1(b)); } DEV Duo less(Duo a,Duo b){ return duo(at0(a)-at0(b),at1(a)-at1(b)); } DEV Duo mul(Duo a,Duo b){ return duo(at0(a)*at0(b),at1(a)*at1(b)); }
DEV Duo mad(Duo a,Duo b,Duo c){ return duo(mad(at0(a),at0(b),at0(c)),mad(at1(a),at1(b),at1(c))); }
#else
DEV Duo duo(float a,float b){ Duo r; asm("mov.b64 %0, {%1, %2};":"=l"(r.v):"f"(a),"f"(b)); return r; }
DEV float at0(Duo a){ float x,y; asm("mov.b64 {%0, %1}, %2;":"=f"(x),"=f"(y):"l"(a.v)); (void)y; return x; }
DEV float at1(Duo a){ float x,y; asm("mov.b64 {%0, %1}, %2;":"=f"(x),"=f"(y):"l"(a.v)); (void)x; return y; }
DEV Duo add(Duo a,Duo b){ Duo r; asm("add.rn.f32x2 %0, %1, %2;":"=l"(r.v):"l"(a.v),"l"(b.v)); return r; }
DEV Duo less(Duo a,Duo b){ Duo r; asm("sub.rn.f32x2 %0, %1, %2;":"=l"(r.v):"l"(a.v),"l"(b.v)); return r; }
DEV Duo mul(Duo a,Duo b){ Duo r; asm("mul.rn.f32x2 %0, %1, %2;":"=l"(r.v):"l"(a.v),"l"(b.v)); return r; }
DEV Duo mad(Duo a,Duo b,Duo c){ Duo r; asm("fma.rn.f32x2 %0, %1, %2, %3;":"=l"(r.v):"l"(a.v),"l"(b.v),"l"(c.v)); return r; }
#endif
DEV Duo asduo(U4 a,U4 b){ return duo(__uint_as_float(a),__uint_as_float(b)); } DEV Duo twice(float a){ return duo(a,a); } DEV Duo swap(Duo a){ return duo(at1(a),at0(a)); } DEV Duo two(Duo a){ return duo(two(at0(a)),two(at1(a))); } template<class T> DEV U4 pack(Duo a){ return pack<T>(at0(a),at1(a)); }
// N numbers f into sums u and sums of squares v, two at a time
template<int N> DEV void tally(Duo*u,Duo*v,const float*f){
  UNROLL
  for(int k=0;k<N/2;++k){ const Duo x=duo(f[2*k],f[2*k+1]); u[k]=add(u[k],x); v[k]=mad(x,x,v[k]); } }
template<int N> DEV void clear(Duo*u,Duo*v){
  UNROLL
  for(int k=0;k<N;++k) u[k]=v[k]=twice(0.f); }
template<int N> DEV void apart(float*to,const Duo*u){
  UNROLL
  for(int k=0;k<N;++k) to[2*k]=at0(u[k]),to[2*k+1]=at1(u[k]); }
// 16 numbers of one group at once: whole-number sum and squares (16*2^58 = 2^62), and whether one of them was 8192 or more
template<class T> DEV void group16(const U4*r,I8&m,U8&q,float&big){ int s=0;
  UNROLL
  for(int k=0;k<8;++k){ const float x=lo<T>(r[k]),y=hi<T>(r[k]); const int u=__float2int_rn(x*UP),v=__float2int_rn(y*UP); s=u; m+=s; s=v; m+=s; q+=(U8)((I8)u*u); q+=(U8)((I8)v*v); big=fmaxf(big,fmaxf(fabsf(x),fabsf(y))); } }
// ---- the last depth pooling of Reader V5: two layers of 256 channels a place, the answer N of its depth convolution (128 channels a layer) lies ready. 4 heads, softmax over the two layers, weighted sum and largest value (512 numbers), the 1x1 convolution behind them, and its averages.
// 128 places at a time, one block a unit: the pick is laid down in shared memory as the matrix unit wants it, the weights (32 pieces of 16 inputs, 8 KB each) run past in 8 buffers
struct Pick{ int B,HW,tiles; };
static const int PC=256,PM=128,PS=PC/8,PW=8,PWB=PC*32,PA=PS*2*128*16,PT=PA+PW*PWB,PALL=PT+256*8+256*16+512*4+64*8+(2*PW+1)*8+16;       // where the tables start
template<class T> __global__ void __launch_bounds__(256,1) pick(Pick l,const uint4*__restrict__ N,const uint4*__restrict__ X,const float*__restrict__ zb,const I8*__restrict__ Pn,Norm on,const float*__restrict__ H,const float*__restrict__ hb,const char*__restrict__ Q,I8*__restrict__ P,uint4*__restrict__ Y,float*__restrict__ F,int*over){ SHM;
  uint4*const A=(uint4*)shm; char*const W=shm+PA; float2*const ab=(float2*)(shm+PT); float4*const lg=(float4*)(ab+256); float*const hS=(float*)(lg+256); float2*const sn=(float2*)(hS+512); U8*const bar=(U8*)(sn+64),*const got=bar,*const used=bar+PW,*const done=bar+2*PW; U4*const tmp=(U4*)(done+1);
  const int t=threadIdx.x,w=t/32,p=t%128,z=t/128,total=l.B*l.tiles,i0=(int)((I8)blockIdx.x*total/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*total/gridDim.x),all=(i1-i0)*PS;
  for(int i=t;i<512;i+=256) hS[i]=H[i];
  if(w==0){ tm_take(tmp,PC); tm_permit(); if(elect()){ for(int k=0;k<PW;++k) bar_new(got+k),bar_new(used+k); bar_new(done); } }
  __syncthreads(); const U4 col=*tmp; float h4[4]; { const float*q=hb; h4[0]=q[0]; h4[1]=q[1]; h4[2]=q[2]; h4[3]=q[3]; }
  auto bring_piece=[&](int n){ const int b=n%PW; bring_expect(got+b,PWB); bring(W+b*PWB,Q+(size_t)(n%PS)*PWB,PWB,got+b); };
  if(w==0&&elect()) for(int n=0;n<min(PW,all);++n) bring_piece(n);
  int sq=-1; for(int it=i0;it<i1;++it){ const int s=it/l.tiles,pl=it%l.tiles*128+p; const bool in=pl<l.HW; const size_t at=((size_t)s*l.HW+pl)*PS;
    if(s!=sq){ all_groups(sn,Pn,on,s); __syncthreads(); float a,b; line(sn,on,PM/on.G,p,a,b); ab[t]=make_float2(a,__fmaf_rn(a,zb[z*PM+p],b)); __syncthreads(); sq=s; }
    // 1. the heads: this thread's place and layer
    float o[4]={h4[0],h4[1],h4[2],h4[3]}; if(in){ uint4 n[PM/8];
      UNROLL
      for(int k=0;k<PM/8;++k) n[k]=N[at+z*(PM/8)+k];
      UNROLL
      for(int k=0;k<PM/8;++k){ const U4 r[4]={n[k].x,n[k].y,n[k].z,n[k].w};
        UNROLL
        for(int e=0;e<4;++e){ const float2 q0=ab[z*PM+8*k+2*e],q1=ab[z*PM+8*k+2*e+1]; const U4 v=pack<T>(silu(__fmaf_rn(q0.x,lo<T>(r[e]),q0.y)),silu(__fmaf_rn(q1.x,hi<T>(r[e]),q1.y))); const float v0=lo<T>(v),v1=hi<T>(v);
          UNROLL
          for(int h=0;h<4;++h) o[h]=__fmaf_rn(v1,hS[h*PM+8*k+2*e+1],__fmaf_rn(v0,hS[h*PM+8*k+2*e],o[h])); } } }
    lg[t]=make_float4(o[0],o[1],o[2],o[3]); __syncthreads();
    // 2. the pick: this thread's place and half of the channels (two heads)
    { const float4 q0=lg[p],q1=lg[128+p]; const float a[2]={z?q0.z:q0.x,z?q0.w:q0.y},b[2]={z?q1.z:q1.x,z?q1.w:q1.y}; float w0[2],w1[2];
      UNROLL
      for(int h=0;h<2;++h){ const float top=fmaxf(a[h],b[h]),e0=two((a[h]-top)*1.44269504f),e1=two((b[h]-top)*1.44269504f),r=1.f/(e0+e1); w0[h]=e0*r; w1[h]=e1*r; if(in){ const float m=w1[h]-w0[h],d0=-1.f-m,d1=1.f-m; float*f=F+((size_t)s*l.HW+pl)*8+2*z+h; f[0]=m; f[4]=__fmaf_rn(w1[h]*d1,d1,w0[h]*d0*d0); } }
      const uint4 none=make_uint4(0,0,0,0); uint4 x0[4],x1[4];
      UNROLL
      for(int k=0;k<16;k+=4){ const int h=k/8; if(in)
          UNROLL
          for(int e=0;e<4;++e) x0[e]=X[at*2+z*16+k+e],x1[e]=X[at*2+PS+z*16+k+e];
        UNROLL
        for(int e=0;e<4;++e){ const int c=z*16+k+e; uint4 y=none,g=none; if(in){ const U4 a4[4]={x0[e].x,x0[e].y,x0[e].z,x0[e].w},b4[4]={x1[e].x,x1[e].y,x1[e].z,x1[e].w}; U4 y4[4],g4[4];
            UNROLL
            for(int i=0;i<4;++i){ const float u0=lo<T>(a4[i]),u1=hi<T>(a4[i]),v0=lo<T>(b4[i]),v1=hi<T>(b4[i]); y4[i]=pack<T>(__fmaf_rn(v0,w1[h],u0*w0[h]),__fmaf_rn(v1,w1[h],u1*w0[h])); g4[i]=pack<T>(fmaxf(u0,v0),fmaxf(u1,v1)); } y=four(y4); g=four(g4); }
          A[c*128+p]=y; A[(PS+c)*128+p]=g; } } }
    to_unit(); __syncthreads();
    // 3. the 1x1 convolution on the matrix unit
    if(w==0){ for(int i=0;i<PS;++i){ const int n=(it-i0)*PS+i,b=n%PW; bar_wait(got+b,(n/PW)&1); if(elect()){ unit(col,matrix(A+i*256,2048,128),matrix(W+b*PWB,PC*16,128),order<T>(PC),i>0); bar_after(used+b); }
        const int r=n-2; if(r>=0&&r+PW<all){ bar_wait(used+r%PW,(r/PW)&1); if(elect()) bring_piece(r+PW); } } if(elect()) bar_after(done); }
    warp_meet(); bar_wait(done,(it-i0)&1); unit_seen();
    // 4. the answer: this lane's place (the matrix' row) and half of the channels, 8 groups of 16
    I8*const sc=(I8*)A; float big=0;
    UNROLL
    for(int u=0;u<8;++u){ float f[16]; tm_read<16>(f,col+z*128+u*16+((U4)(w%4*32)<<16)); tm_ready(); U4 r[8]; I8 m=0; U8 q=0;
      UNROLL
      for(int k=0;k<8;++k) r[k]=pack<T>(f[2*k],f[2*k+1]); if(in){ Y[at+z*16+2*u]=four(r); Y[at+z*16+2*u+1]=four(r+4); group16<T>(r,m,q,big); } I8*d=sc+(z*8+u)*3*128+p; d[0]=m; d[128]=(I8)(U4)q; d[256]=(I8)(q>>32); }
    if(!(big<8192.f)) atomicAdd(over+s,1); unit_free(); __syncthreads();
    if(t<192){ const I8*d=sc+t%48*128+t/48; I8 m=0; for(int i=0;i<128;i+=4) m+=d[i]; atomicAdd((U8*)(P+(size_t)s*48+t%48),(U8)m); }
    __syncthreads(); }
  if(w==0) tm_give(col,PC); }
template<class T> static int pick_(ST q,Pick l,const void*N,const void*X,const float*zb,const I8*Pn,const Norm&on,const void*H,const float*hb,const void*Q,I8*P,void*Y,float*F,int*over){ return launch(pick<T>,min(units(),l.B*l.tiles),256,PALL,q,l,(const uint4*)N,(const uint4*)X,zb,Pn,on,(const float*)H,hb,(const char*)Q,P,(uint4*)Y,F,over); }
// ---- same arguments as choosex in ten.cu; H: the 4 heads as 32-bit floats [4][M] with every number rounded to 16 bits before, Q: pieces() of the 1x1 convolution
extern "C" int choosey(ST q,int half,int kind,int B,int HW,int m,int imgs,int W0,const void*N,const void*X,const void*V,const I8*Px,int G,float eps,const float*g,const float*b,const void*W,const float*zb,const I8*Pn,int Gn,const float*gn,const float*bn,const void*H,const float*hb,const void*Q,I8*P,void*Y,float*F,int*over){
  if(kind==3){ if(!N||m!=2||imgs!=1||Gn>64) return -1; Pick l={B,HW,ce(HW,128)}; return TWO(pick_)(q,l,N,X,zb,Pn,norm((I8)HW*2,PM,Gn,eps,gn,bn,0),H,hb,Q,P,Y,F,over); }
  return -1; }
// ==== the first level of Reader V5: 16 layers, 16 channels. Averages here are those of the unrounded 32-bit answers: added as 32-bit floats over small pieces of the picture that are always the same, then turned into whole numbers (so the order of the pieces doesn't matter)
#ifdef EMU
static inline long long __float2ll_rn(float x){ return llrintf(x); } static inline unsigned long long __float2ull_rn(float x){ return (unsigned long long)rintf(x); }
#endif
struct Tot{ I8 m,l,h; };                                                       // one channel's (or group's) whole-number sums
DEV void clear(Tot&a){ a.m=a.l=a.h=0; }
DEV void piece(Tot&a,float s,float q,bool&big){ if(!(q<67108864.f)){ big=true; return; } a.m+=__float2ll_rn(s*UP); const U8 z=__float2ull_rn(q*4294967296.f); a.l+=(U4)z; a.h+=(I8)(z>>32); }       // q < 2^26: none of the numbers was 8192 or more
struct Stem{ int H,W,B,ty,tx,items,G; };
static const int SL_=32,SX=8,SBW=SX+2,SNP=SBW*(SL_+2),SB=3,SRD=16*32,STH=SRD+64+32;                          // a tile: 32 lines of 8 places (256 columns of the unit's memory); readers, two warps that load, one that starts the unit
static const int SW0=SB*3*SNP*16,SW1=SW0+9*4096,SALL=SW1+SRD*8+(2*SB+4)*8+16;
// averages of the first convolution. The weights are the matrix with 128 rows (8 layers x 16 channels), the places the one with 256: so a thread reads one channel's numbers side by side
template<class T> __global__ void __launch_bounds__(STH,1) stem(Stem l,const uint4*__restrict__ X,const char*__restrict__ V,I8*__restrict__ P,int*over){ SHM;
  uint4*const S=(uint4*)shm; char*const W=shm+SW0; I8*const sc=(I8*)(shm+SW1); U8*const bar=(U8*)(sc+SRD),*const full=bar,*const empty=bar+SB,*const done=empty+SB,*const freed=done+2; U4*const tmp=(U4*)(freed+2);
  const int t=threadIdx.x,w=t/32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),tiles=l.ty*l.tx;
  if(w==18){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<SB;++k) bar_new(full+k,2),bar_new(empty+k); for(int k=0;k<2;++k) bar_new(done+k),bar_new(freed+k,16); } }
  for(int i=t;i<9*256;i+=STH) ((uint4*)W)[i]=((const uint4*)V)[i];
  to_unit(); __syncthreads(); const U4 col=*tmp;
  if(w==16||w==17){ const int tl=t-SRD; static const int KL=(3*SNP+63)/64; int at[KL]; U4 there=0,up=0,down=0,left=0,right=0;               // ---- loaders
    UNROLL
    for(int k=0;k<KL;++k){ const int i=tl+k*64,p=i%SNP,y=p/SBW-1,x=p%SBW-1; at[k]=(y*l.W+x)*3+i/SNP; there|=(U4)(i<3*SNP)<<k; up|=(U4)(y<0)<<k; down|=(U4)(y>=SL_)<<k; left|=(U4)(x<0)<<k; right|=(U4)(x>=SX)<<k; }
    for(int it=i0;it<i1;++it){ const int n=it-i0,b=n%SB,s=it/tiles,q=it%tiles,ty=q/l.tx,tx=q%l.tx; const uint4*x=X+((size_t)s*l.H*l.W+(size_t)ty*SL_*l.W+tx*SX)*3; U4 in=there; if(ty==0) in&=~up; if(ty==l.ty-1) in&=~down; if(tx==0) in&=~left; if(tx==l.tx-1) in&=~right; uint4 v[KL];
      UNROLL
      for(int k=0;k<KL;++k){ v[k]=make_uint4(0,0,0,0); if(in>>k&1) v[k]=x[at[k]]; }
      if(n>=SB) bar_wait(empty+b,(n/SB-1)&1); uint4*const o=S+b*3*SNP+tl;
      UNROLL
      for(int k=0;k<KL;++k) if(there>>k&1) o[k*64]=v[k];
      to_unit(); warp_meet(); if(tl%32==0) bar_arrive(full+b); } }
  else if(w==18){ for(int it=i0;it<i1;++it){ const int n=it-i0,b=n%SB; bar_wait(full+b,(n/SB)&1); for(int m=0;m<2;++m){ if(n>0) bar_wait(freed+m,(n-1)&1); unit_seen(); if(elect()){ const U8 A0=matrix(W,2048,128),B0=matrix(S+b*3*SNP+m*SNP,SNP*16,SBW*16);
          UNROLL
          for(int q=0;q<9;++q) unit(col+m*256,A0+(U8)(q*256),B0+(U8)(q/3*SBW+q%3),order<T>(256),q>0);
          bar_after(done+m); } } if(elect()) bar_after(empty+b); }
    for(int m=0;m<2;++m) if(i1>i0) bar_wait(freed+m,(i1-i0-1)&1); tm_give(col,512); }
  else { Tot a; clear(a); bool big=false; const U4 at=col+w/4*64+((U4)(w%4*32)<<16);          // ---- readers: 64 places of one layer and channel each time
    for(int it=i0;it<i1;++it){ const int n=it-i0,s=it/tiles;
      UNROLL
      for(int m=0;m<2;++m){ bar_wait(done+m,n&1); unit_seen(); float f[32],g[32]; Duo u=twice(0.f),q=u; tm_read<32>(f,at+m*256); tm_read<32>(g,at+m*256+32); tm_ready(); unit_free(); warp_meet(); if(t%32==0) bar_arrive(freed+m);
        UNROLL
        for(int k=0;k<16;++k) tally<2>(&u,&q,f+2*k);
        UNROLL
        for(int k=0;k<16;++k) tally<2>(&u,&q,g+2*k);
        piece(a,at0(u)+at1(u),at0(q)+at1(q),big); }
      if(it+1==i1||(it+1)/tiles!=s){ if(big) atomicAdd(over+s,1); big=false; const int n16=16/l.G;                // the square ends here (for this block): hand in
        UNROLL
        for(int j=0;j<3;++j){ sc[t]=j==0?a.m:j==1?a.l:a.h; meet(1,SRD); if(t<l.G){ I8 z=0; for(int k=0;k<SRD;k+=16) for(int e=0;e<n16;++e) z+=sc[k+t*n16+e]; atomicAdd((U8*)(P+((size_t)s*l.G+t)*3+j),(U8)z); } meet(1,SRD); }
        clear(a); } } } }
template<class T> static int stem_(ST q,Stem l,const void*X,const void*V,I8*P,int*over){ return launch(stem<T>,min(units(),l.items),STH,SALL,q,l,(const uint4*)X,(const char*)V,P,over); }
// X: 24 numbers a place (zero, 16 layers, zeros), H x W places; V: firstz(); -> P: whole-number sums as in ten.cu
extern "C" int stemx(ST q,int half,int B,int H,int W,int G,const void*X,const void*V,I8*P,int*over){ if(H%SL_||W%SX||(G!=16&&G!=4)) return -1; Stem l={H,W,B,H/SL_,W/SX,0,G}; l.items=B*l.ty*l.tx; return TWO(stem_)(q,l,X,V,P,over); }
// ==== first look: the first convolution on the unit, averaged and bent in 32-bit floats and rounded once; the bent layers are written (F), and the depth convolution on them is averaged.
// one lane waits for a bell of its own (bar_wait: the whole warp for the same one)
#ifdef EMU
DEV void lane_wait(U8*b,U4 phase){ while(((Bell*)b)->phase==(phase&1)) emu::yield(5); }
#else
DEV void lane_wait(U8*b,U4 phase){ bar_wait(b,phase); }
#endif
// SiLU y/(1+e^-y) from ky with k = -log2(e): ky/(k+k 2^ky). The norm lines carry the factor k already, so a number takes one operation less
static const float KS=-1.44269504f;
#ifdef EMU
DEV float rec_(float x){ const float r=1.f/x; return fabsf(r)<1.17549435e-38f?0.f*r:r; }          // as the card: what is too small for a normal number is 0
#else
DEV float rec_(float x){ return over1(x); }
#endif
// 2N numbers ky at once (N a multiple of 4), in place. 1/x is the slowest thing a thread can do (twice as slow as e^x, eight times as slow as a multiplication), so E numbers share one: 1/a = b c d * 1/(a b c d).
// Gives the smallest of those 1/x: 0 if a product was too large (its numbers lie more than 87 below zero together); then what stands in y is wrong and the caller does the whole piece again with E=1, a division for every number
#ifndef BEND_
#define BEND_ 1
#endif
#if BEND_!=1&&!defined(EMU)
#error "2 or 4 numbers a division hang on the card (B300, 24 December): a lane with an overflow reads the unit's memory again alone, but such a read needs all 32 lanes of the warp"
#endif
template<int N,int E> DEV float silus(Duo*y){ static_assert(E==1||E==2||E==4,"1, 2 or 4 numbers share a division"); const Duo k2=twice(KS); Duo d[N],p[N/2]; float least=1.f;
  UNROLL
  for(int k=0;k<N;++k) d[k]=two(y[k]);
  UNROLL
  for(int k=0;k<N;++k) d[k]=mad(k2,d[k],k2);
  if(E==1){
    UNROLL
    for(int k=0;k<N;++k) y[k]=mul(y[k],duo(rec_(at0(d[k])),rec_(at1(d[k]))));
    return least; }
  UNROLL
  for(int k=0;k<N/2;++k) p[k]=mul(d[2*k],d[2*k+1]);
  if(E==2)
    UNROLL
    for(int k=0;k<N/2;++k){ p[k]=duo(rec_(at0(p[k])),rec_(at1(p[k]))); least=fminf(least,fminf(at0(p[k]),at1(p[k]))); }
  else
    UNROLL
    for(int k=0;k<N/4;++k){ Duo q=mul(p[2*k],p[2*k+1]); q=duo(rec_(at0(q)),rec_(at1(q))); least=fminf(least,fminf(at0(q),at1(q))); const Duo u=mul(q,p[2*k+1]); p[2*k+1]=mul(q,p[2*k]); p[2*k]=u; }
  UNROLL
  for(int k=0;k<N/2;++k){ y[2*k]=mul(y[2*k],mul(p[k],d[2*k+1])); y[2*k+1]=mul(y[2*k+1],mul(p[k],d[2*k])); }
  return least; }
// the larger ones of two pairs of 16-bit numbers
#ifdef EMU
template<class T> DEV U4 max2(U4 a,U4 b){ return pack<T>(fmaxf(lo<T>(a),lo<T>(b)),fmaxf(hi<T>(a),hi<T>(b))); }
#else
template<class T> DEV U4 max2(U4 a,U4 b);
template<> DEVX U4 max2<HF>(U4 a,U4 b){ U4 r; asm("max.f16x2 %0, %1, %2;":"=r"(r):"r"(a),"r"(b)); return r; }
template<> DEVX U4 max2<BF>(U4 a,U4 b){ U4 r; asm("max.bf16x2 %0, %1, %2;":"=r"(r):"r"(a),"r"(b)); return r; }
#endif
template<class T> DEV U4 least(){ return pack<T>(-1e30f,-1e30f); }              // smaller than every number (fp16: minus infinity)
// F: (squares, 16 layers, 2 halves of the 16 channels, even or odd places, W/16 strips, H lines, 8 places, 8 numbers): a tile's 16 lines, and a strip's lines one after the other, are one piece, just as the matrix unit wants them.
// The input X: 24 numbers a place (zero, 16 layers, zeros), H x W places. Two tiles (the even and the odd places of 16 lines and columns) share their input: 18 lines of 18 places, laid down as six pieces (even or odd places, 3 runs of 8 numbers) of 18 lines of 9 places, even: 16tx+2k, odd: 16tx+2k-1 (k 0..8): all nine neighbours of a tile lie in them
// A tile: 16 lines of 8 places, every second one of a line. One block a unit; every group of warps has one job, and tiles flow from job to job: bring the input, start the first convolution, bend (8 warps), start the depth convolution, add up (4 warps), send the bent layers.
// All instructions on a column of the unit's memory have the same start and width: only then do they keep their order
struct Deep{ int H,W,B,tx,ty,items,skip; }; struct Walk{ int s,y0,tx,px; };                                          // tx, ty: tiles (each for even and odd places) along a line, lines of tiles
static const int LI=18*144,LX=6*LI,LF=16*4096,LO=2*LF,LV=LO+2*LX,LW=LV+9*4096,LS=LW+2*144*16,LB=LS+8*2048,LZ=LB+16*256,LN=LZ+344*16,LALL=LN+22*8+16,LTH=28*32;
// a warp's chunk sums, 16 channels a lane, turned round through shared memory (2 KB): every lane adds one channel of 16 lanes (32-bit floats, always the same ones), then whole numbers
// where tile i lies (square, first line, tile along the line, even or odd places); walk: the next one, by counting (a division by a number known only here costs a hundred clocks)
DEV Walk walk_to(const Deep&l,int i){ const int per=2*l.tx*l.ty; Walk a; a.s=i/per; i%=per; a.y0=i/(2*l.tx)*16; i%=2*l.tx; a.px=i&1; a.tx=i/2; return a; }
DEV void walk(Walk&a,const Deep&l){ a.px^=1; if(a.px) return; if(++a.tx<l.tx) return; a.tx=0; a.y0+=16; if(a.y0<l.H) return; a.y0=0; ++a.s; }
// the same as the number of the tile's first place in the picture, and how many tiles are left on its line of tiles; step: from tile n on to the next
struct Spot{ int at,left; };
DEV Spot spot(const Deep&l,int i){ const Walk a=walk_to(l,i); Spot p; p.at=(a.s*l.H+a.y0)*l.W+a.tx*16+a.px; p.left=2*(l.tx-a.tx)-a.px; return p; }
DEV void step(Spot&p,const Deep&l,int n){ p.at+=n&1?15:1; if(--p.left==0) p.left=2*l.tx,p.at+=15*l.W; }
DEV float turn1(float*sc,const float*m){ const int l=threadIdx.x%32,c=l%16;
  UNROLL
  for(int k=0;k<16;++k) sc[k*32+l]=m[k];
  warp_meet(); float u=0; const float*const p=sc+c*32;                         // the lanes start at different places, so no two want the same bank of shared memory at once
  UNROLL
  for(int i=0;i<16;++i) u+=p[(2*(i+c)+l/16)&31];
  warp_meet(); return u; }
DEV void turn(Tot&a,float*sc,const float*m,const float*q,bool&big){ const float u=turn1(sc,m),v=turn1(sc,q); piece(a,u,v,big); }
struct Shift{ float z[256]; };                                                 // what the positions add, by layer and channel: handed over with the call
// the unit adds it: every number as the sum of three 16-bit ones (all of its 24 bits) times a matrix of ones. Table: 256 columns of 8 numbers, 24 rows of ones, 64 of zeros
template<class T> DEV void shift_table(char*to,const Shift&zb){ const int t=threadIdx.x; uint4*const o=(uint4*)to; if(t<256){ const float z=zb.z[t],a=lo<T>(pack<T>(z,0.f)),b=lo<T>(pack<T>(z-a,0.f)); o[t]=make_uint4(pack<T>(a,b),pack<T>(z-a-b,0.f),0,0); } if(t<24) o[256+t]=make_uint4(pack<T>(1.f,1.f),pack<T>(1.f,0.f),0,0); if(t<64) o[280+t]=make_uint4(0,0,0,0); }
template<class T> DEV void add_shift(U4 to,const char*Z,int j){ unit(to,matrix(Z+4096,384,16),matrix(Z+j*1024,4480-j*1024,128),order<T>(64),true); }
// a square's norm lines for C channels from channel c0 on, for one warp (n: channels a group), into shared memory of its own: C factors, C shifts, both k times as large as they are, behind them room for the groups (8 bytes each)
template<int C> DEV void lines(char*own,const I8*P,const Norm&o,int s,int n,int c0=0){ const int L=threadIdx.x%32; float*const ab=(float*)own; float2*const sh=(float2*)(ab+2*C); if(L<o.G){ float r,u; finish(P+((size_t)s*o.G+L)*3,o.N,o.cv,o.cm,o.eps,r,u); sh[L]=make_float2(r,u); } warp_meet(); if(L<C){ float a,e; line(sh,o,n,c0+L,a,e); a*=KS; e*=KS; ab[L]=a; ab[C+L]=e; } warp_meet(); }
DEV void hand_in(I8*d,Tot&sum,bool&big,int*over){ if(big) atomicAdd(over,1); big=false; atomicAdd((U8*)d,(U8)sum.m); atomicAdd((U8*)d+1,(U8)sum.l); atomicAdd((U8*)d+2,(U8)sum.h); clear(sum); }
// the depth convolution of a tile for answers 4j..4j+3 (64 columns), from the layers 4j-1..4j+4; W: 144 columns, zeros around the 48 of one input layer
template<class T> DEV void deep4(U4 to,const char*Fs,U8 Bw,int j){
  UNROLL
  for(int i=0;i<6;++i){ const int z=4*j-1+i; if(z>=0&&z<16) unit(to,matrix(Fs+z*4096,2048,128),Bw+(U8)((5-i)*16),order<T>(64),z>max(4*j-1,0)); } }
// 16 numbers f of the unit normed (a f + e, both k times as large), bent and rounded, packed in twos. They belong to 8 channels twice (CH=8) or to 16; a: where the first one's factor lies in shared memory, e: its shift. top: the largest so far of 8 channels
template<class T,int CH,int E=BEND_> DEV float bend16(U4*d,const float*f,U4 a,U4 e,U4*top=0){ Duo y[8]; static const int M=CH/4; uint4 a4[M],e4[M];
  UNROLL
  for(int k=0;k<M;++k) a4[k]=sh_get(a,k*16),e4[k]=sh_get(e,k*16);
  UNROLL
  for(int k=0;k<8;++k){ const uint4&u=a4[k/2%M],&v=e4[k/2%M]; y[k]=mad(k%2?asduo(u.z,u.w):asduo(u.x,u.y),duo(f[2*k],f[2*k+1]),k%2?asduo(v.z,v.w):asduo(v.x,v.y)); }
  const float least=silus<8,E>(y);
  UNROLL
  for(int k=0;k<8;++k) d[k]=pack<T>(y[k]);
  if(top)
    UNROLL
    for(int k=0;k<4;++k) top[k]=max2<T>(top[k],max2<T>(d[k],d[4+k]));
  return least; }
template<class T> __global__ void __launch_bounds__(LTH,1) look0(Deep l,Norm o,const uint4*__restrict__ X,const char*__restrict__ V,const I8*__restrict__ Px,const char*__restrict__ W,Shift zb,I8*__restrict__ P,uint4*__restrict__ F,int*over){ SHM;
  const int t=threadIdx.x,w=t/32,L=t%32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),per=2*l.tx*l.ty,mine=(i1-i0)*4;
  U8*const full=(U8*)(shm+LN),*const used=full+2,*const done=used+2,*const read=done+2,*const bent=read+2,*const gone=bent+4,*const deep=gone+2,*const seen=deep+4; U4*const tmp=(U4*)(seen+4);
  if(w==24){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<2;++k) bar_new(full+k),bar_new(used+k),bar_new(done+k),bar_new(read+k,16),bar_new(gone+k,2); for(int k=0;k<4;++k) bar_new(bent+k,16),bar_new(deep+k),bar_new(seen+k,4); } }
  for(int k=t;k<9*256;k+=LTH) ((uint4*)(shm+LV))[k]=((const uint4*)V)[k]; if(t<288) ((uint4*)(shm+LW))[t]=((const uint4*)W)[t]; shift_table<T>(shm+LZ,zb); to_unit(); __syncthreads();
  const U4 col=*tmp,rows=(U4)(w%4*32)<<16; CLOCK(12)
  if(w<16){ const int h=w/4%2,m=w/8*4; char*const own=shm+LB+w*256; const U4 a=fixed_at(own)+h*32,e=a+64; int sq=-1; const U4 at=(col+m*16+h*8)|rows,to=fixed_at(shm)+m*4096+h*2048+(w%4*32+L)*16;                          // ---- bend: a lane has one place, a warp half of the channels and 4 of 8 layers
    int s=i0*4/per,left=(s+1)*per-i0*4; for(int n=0;n<mine;++n){ const int b=n&1; if(n==left) ++s,left+=per; if(s!=sq) lines<16>(own,Px,o,s,16/o.G),sq=s; TICK(0) if(n>1) bar_wait(gone+b,(n/2-1)&1); TICK(1) const U4 tb=to+b*LF; U4 top[4];
      UNROLL
      for(int k=0;k<4;++k) top[k]=least<T>();
      UNROLL
      for(int g=0;g<2;++g){ bar_wait(done+g,n&1); unit_seen(); TICK(2) U4 half[4]; float ok=1.f;
        UNROLL
        for(int k=0;k<4;++k) half[k]=least<T>();
        UNROLL
        for(int u=0;u<4;u+=2){ float f[16]; tm_read<8>(f,at+g*128+u*16); tm_read<8>(f+8,at+g*128+u*16+16); tm_ready(); U4 d[8]; ok=fminf(ok,bend16<T,8>(d,f,a,e,half)); sh_put(tb,(g*8+u)*4096,four(d)); sh_put(tb,(g*8+u+1)*4096,four(d+4)); }
        if(BEND_>1&&__builtin_expect(ok==0.f,0)){ for(int k=0;k<4;++k) half[k]=least<T>();                    // once more, a division for every number
          for(int u=0;u<4;u+=2){ float f[16]; tm_read<8>(f,at+g*128+u*16); tm_read<8>(f+8,at+g*128+u*16+16); tm_ready(); U4 d[8]; bend16<T,8,1>(d,f,a,e,half); sh_put(tb,(g*8+u)*4096,four(d)); sh_put(tb,(g*8+u+1)*4096,four(d+4)); } }
        UNROLL
        for(int k=0;k<4;++k) top[k]=max2<T>(top[k],half[k]);
        TICK(3) unit_free(); to_unit(); warp_meet(); if(L==0){ bar_arrive(read+g); bar_arrive(bent+b*2+g); } TICK(4) }
      F[(size_t)l.B*l.H*l.W*32+(size_t)(i0*4+n)*512+((w<8?2:0)+h)*128+w%4*32+L]=four(top); } TELL(0) }
  else if(w<24){ const int j0=w/4%2; Duo u[8],v[8]; Tot sum; clear(sum); bool big=false; int s=i0*4/per,left=(s+1)*per-i0*4;                       // ---- averages of the depth convolution: a warp has every second window of 4 layers
    for(int n=0;n<mine;++n){ if(n%4==0) clear<8>(u,v);
      UNROLL
      for(int j=0;j<4;++j) if(j%2==j0){ bar_wait(deep+j,n&1); unit_seen(); TICK(0)
        UNROLL
        for(int i=0;i<4;++i){ float f[16]; tm_read<16>(f,(col+256+j*64+i*16)|rows); tm_ready(); tally<16>(u,v,f); }
        unit_free(); warp_meet(); if(L==0) bar_arrive(seen+j); TICK(1) }
      if(n%4==3){ float u2[16],v2[16]; apart<8>(u2,u); apart<8>(v2,v); turn(sum,(float*)(shm+LS)+(w-16)*512,u2,v2,big); if(n+1==mine||n+1==left) hand_in(P+((size_t)s*16+t%16)*3,sum,big,over+s); if(n+1==left) ++s,left+=per; TICK(2) } } TELL(1) }
  else if(w==24){ const U8 Bv=matrix(shm+LV,2048,128); for(int n=0;n<mine;++n){ const int px=n&1,b=n/2&1; bar_wait(full+b,(n/4)&1); TICK(0)                       // ---- start the first convolution: 8 layers at once
      for(int g=0;g<2;++g){ if(n) bar_wait(read+g,(n-1)&1); unit_seen(); TICK(1+g) if(elect()){
          UNROLL
          for(int q=0;q<9;++q){ const int v=px+q%3; unit(col+g*128,matrix(shm+LO+b*LX+((v+1)%2*3+g)*LI+q/3*144+v/2*16,LI,144),Bv+(U8)(q*256),order<T>(128),q>0); }
          bar_after(done+g); if(g&&px) bar_after(used+b); } } } TELL(2) }
  else if(w==25){ const U8 Bw=matrix(shm+LW,144*16,128); for(int n=0;n<mine;++n){ const int b=n&1;                                // ---- start the depth convolution: 4 answers at once
      for(int j=0;j<4;++j){ if(j<2) bar_wait(bent+b*2+j,(n/2)&1); TICK(0) if(n) bar_wait(seen+j,(n-1)&1); unit_seen(); TICK(1) if(elect()){ deep4<T>(col+256+j*64,shm+b*LF,Bw,j); add_shift<T>(col+256+j*64,shm+LZ,j); bar_after(deep+j); if(j==3) bar_after(gone+b); } } } TELL(3) }
  else if(w==26){ const int x1=L/3,x2=(L+27)/3; auto at=[&](int q){ const int x=q/3; return LO+((x&1?0:3)+q%3)*LI+x/2*16; }; const U4 o1=fixed_at(shm)+at(L),o2=fixed_at(shm)+at(L+27); const uint4 none=make_uint4(0,0,0,0);                    // ---- bring the input of two tiles: 27 lanes, two numbers of 16 bytes of a line each
    Walk at_=walk_to(l,i0*4); for(int j=0;j<mine/2;++j,walk(at_,l),walk(at_,l)){ const int s=at_.s,y0=at_.y0,tx=at_.tx,b=j&1; const uint4*from=X+(((ptrdiff_t)s*l.H+y0-1)*l.W+tx*16-1)*3+L; const bool in1=!(tx==0&&x1==0),in2=!(tx==l.tx-1&&x2==17); if(j>1) bar_wait(used+b,(j/2-1)&1);
      if(L<27) for(int y=0;y<18;++y,from+=l.W*3){ const bool in=y0-1+y>=0&&y0-1+y<l.H; const U4 to=b*LX+y*144; if(in&&in1) ask16(o1+to,from); else sh_put(o1+to,0,none); if(in&&in2) ask16(o2+to,from+27); else sh_put(o2+to,0,none); }
      asked(); here<0>(); to_unit(); warp_meet(); if(L==0) bar_arrive(full+b); } }
  else { Walk at=walk_to(l,i0*4); for(int n=0;n<mine;++n,walk(at,l)){ const int s=at.s,y0=at.y0,tx=at.tx,px=at.px,b=n&1; for(int g=0;g<2;++g){ bar_wait(bent+b*2+g,(n/2)&1); if(L<16) put(F+(((((((size_t)s*16+g*8+L/2)*2+L%2)*2+px)*l.tx+tx)*l.H)+y0)*8,shm+b*LF+(g*8+L/2)*4096+L%2*2048,2048); } TICK(0)      // ---- send the bent layers
      put_read(); warp_meet(); if(L==0) bar_arrive(gone+b); TICK(1) } put_done(); TELL(4) }
  __syncthreads(); if(w==24) tm_give(col,512); }
template<class T> static int look0_(ST q,Deep l,const Norm&o,const void*X,const void*V,const I8*Px,const void*W,const Shift&zb,I8*P,void*F,int*over){ return launch(look0<T>,min(units(),l.items),LTH,LALL,q,l,o,(const uint4*)X,(const char*)V,Px,(const char*)W,zb,P,(uint4*)F,over); }
static Shift shift(const float*zb){ Shift z; for(int k=0;k<256;++k) z.z[k]=zb[k]; return z; }
// X: (squares, H, W, 24); V: firstz(); W: deepz() of the depth convolution; zb: (16 layers, 16) what the positions add, in the processor's memory; F: room for B*18*16*H*W numbers: behind the layers lies the largest of layers 0-3,8-11 and of 4-7,12-15 for every place and channel; P: the averages of the depth convolution, a group a channel
extern "C" int lookz2(ST q,int half,int B,int H,int W,int G,float eps,const float*g,const float*b,const void*X,const void*V,const I8*Px,const void*Wd,const float*zb,I8*P,void*F,int*over){ if(H%16||W%32||16%G) return -1; Deep l={H,W,B,W/16,H/16,0,0}; l.items=B*2*l.tx*l.ty/4; return TWO(look0_)(q,l,norm((I8)H*W*16,16,G,eps,g,b,0),X,V,Px,Wd,shift(zb),P,F,over); }
// ==== down2 of the first level: the bent layers F (16 channels, 16 layers) through the convolution with step 2 every way (48 out, 8 layers), rounded, written in blocks of 16 channels, averaged.
// A region: 16 lines of 8 answers; its input: 33 lines of a strip, one piece of memory for each layer, half and parity. Layers run past in RB buffers. The left neighbour of an odd place 0 lies in the strip before: when the unit
// is through with the other neighbours, one warp puts that column where the unit then finds it (the place before a line's first is the last of the line above), and keeps the column it overwrites for the next region.
// An odd layer serves two answer layers: the second instruction with the same first matrix takes it from the unit's own buffer (48 outputs: 24 clocks instead of 45, and shared memory isn't read again)
#ifdef EMU
static U8 emu_kept=0; static long emu_when=-1,emu_began=0;
DEV void unit_(U4 c,U8 a,U8 b,U4 id,bool keep){ ++emu_began; unit(c,a,b,id,keep); }
#define unit unit_
DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ unit(c,a,b,id,keep); emu_kept=a; emu_when=emu_began; }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ if(a!=emu_kept||emu_began!=emu_when){ fprintf(stderr,"emu: the unit's buffer holds another matrix\n"); abort(); } unit(c,a,b,id,keep); emu_when=emu_began; }
#else
DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::fill [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::use [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
#endif
// Each answer layer has its own 48 columns, filled by 27 instructions (9 neighbours in 3 layers) with the same start and width
struct Down{ int H,W,B,G,tx,ty,items; };                                        // H, W of the answer
#ifndef RB_
#define RB_ 5
#define LAG_ 1
#endif
static const int RB=RB_,LAG=LAG_,DE=33*128,DO_=DE+128,DL=2*DE+2*DO_,DW=RB*DL,DC=DW+9*144*32,DQ=DC+16*66*16,DN=DQ+8*2048,DALL=DN+(6*RB+16)*8+16,DTH=13*32;     // buffers, weights, kept columns, sums, bells
template<class T> __global__ void __launch_bounds__(DTH,1) down0(Down l,const char*__restrict__ F,const char*__restrict__ V,char*__restrict__ Y,I8*__restrict__ P,int*over){ SHM;
  const int t=threadIdx.x,w=t/32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),NR=i1-i0,NL=NR*16,per=l.tx*l.ty; U8*const full=(U8*)(shm+DN),*const moved=full+RB,*const part=moved+RB,*const empty=part+2*RB,*const done=empty+2*RB,*const freed=done+8; U4*const tmp=(U4*)(freed+8);
  if(w==8){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<6*RB;++k) bar_new(full+k); for(int k=0;k<8;++k) bar_new(done+k),bar_new(freed+k,4); } }
  for(int k=t;k<9*288;k+=DTH) ((uint4*)(shm+DW))[k]=((const uint4*)V)[k]; to_unit(); __syncthreads();
  auto strip=[&](int s,int z,int h,int px,int tx){ return F+(((((((size_t)s*16+z)*2+h)*2+px)*l.tx+tx)*(2*l.H)))*128; }; CLOCK(12)
  if(w<8){ const int set=w/4,tl=t%128; const U4 at=*tmp+((U4)(w%4*32)<<16); Tot sum; clear(sum); bool big=false;                  // ---- readers: every lane one place, 48 channels; a set takes every second layer
    for(int i=i0;i<i1;++i){ const int s=i/per,r=i%per,y0=r/l.tx*16,tx=r%l.tx; float u[16],v[16];
      UNROLL
      for(int k=0;k<16;++k) u[k]=v[k]=0;
      const size_t block=(size_t)l.H*l.W*32; char*y=Y+((((size_t)s*8+set)*3*l.H+y0+tl/8)*l.W+tx*8+tl%8)*32;
      for(int e=set;e<8;e+=2,y+=6*block){ TICK(5) bar_wait(done+e,(i-i0)&1); unit_seen(); TICK(0) float f[48]; tm_read<48>(f,at+e*48); tm_ready(); unit_free(); warp_meet(); if(t%32==0) bar_arrive(freed+e); TICK(1)
        UNROLL
        for(int b=0;b<3;++b){ U4 d[8]; const float*g=f+b*16;
          UNROLL
          for(int k=0;k<8;++k) d[k]=pack<T>(g[2*k],g[2*k+1]);
          put32((uint4*)(y+b*block),d); }
        TICK(3)
        UNROLL
        for(int k=0;k<48;++k){ u[k/3]+=f[k]; v[k/3]=__fmaf_rn(f[k],f[k],v[k/3]); } TICK(4) }
      turn(sum,(float*)(shm+DQ)+w*512,u,v,big);
      if(i+1==i1||(i+1)/per!=s){ const int n=16/l.G; hand_in(P+((size_t)s*l.G+t%16/n)*3,sum,big,over+s); } TICK(6) }
    TELL(0) }
  else if(w==8){ const U4 col=*tmp; const U8 Bw=matrix(shm+DW,144*16,128);      // ---- one thread starts the unit
    auto some=[&](int n,int d0,int d1){ const int z=n%16,b=n%RB,e=z/2,odd=z&1; const char*const S=shm+b*DL; const U8 E=matrix(S,DE,256),O=matrix(S+2*DE+128,DO_,256);
      UNROLL
      for(int d=d0;d<d1;++d){ const int q=d<3?d*3+1:d<6?(d-3)*3+2:(d-6)*3; const U8 A=(d<3?E:d<6?O:O-1)+(U8)(q/3*8),Be=Bw+(U8)(q*2*144);
        if(odd&&e<7){ unit_first(col+e*48,A,Be+48,order<T>(48),true); unit_again(col+e*48+48,A,Be+96,order<T>(48),d>0); } else if(odd) unit(col+e*48,A,Be+48,order<T>(48),true); else unit(col+e*48,A,Be,order<T>(48),d>0||z>0); } };
    for(int n=0;n<NL+LAG;++n){ if(n<NL){ const int z=n%16,b=n%RB,j=n/16; bar_wait(full+b,(n/RB)&1); TICK(0) if(j>0&&(z==0||(z&1&&z<15))){ bar_wait(freed+(z+1)/2,(j-1)&1); unit_seen(); } TICK(1) if(elect()){ some(n,0,6); bar_after(part+n%(2*RB)); } }
      if(n>=LAG){ const int m=n-LAG,b=m%RB; TICK(2) bar_wait(moved+b,(m/RB)&1); TICK(3) if(elect()){ some(m,6,9); bar_after(empty+m%(2*RB)); if(m&1) bar_after(done+m%16/2); } TICK(2) } }
    if(NR) for(int e=0;e<8;++e) bar_wait(freed+e,(NR-1)&1); TELL(1) }
  // the next two jobs have a warp for the even layers and one for the odd ones. A bell only tells one ring from the next, so whoever waits for a bell must see every ring of it: part and empty have a bell for every second time round, too
  else if(w<11){ const int k=t%32; for(int j=0;j<NR;++j){ const int i=i0+j,s=i/per,r=i%per,y0=r/l.tx*16,tx=r%l.tx,top=y0==0,from=2*y0-1+top,bytes=(33-top)*128; const char*const mine=strip(s,0,k%2,k/2%2,tx)+from*128; const size_t next=(size_t)4*l.tx*2*l.H*128;          // ---- start the copies; a line of zeros above the picture
      for(int z=w-9;z<16;z+=2){ const int n=j*16+z,b=n%RB,o=n-RB; char*const S=shm+b*DL; if(o>=0) bar_wait(empty+o%(2*RB),(o/(2*RB))&1); if(top){ char*const o=S+(k/16?2*DE+128+k/8%2*DO_:k/8%2*DE); ((uint4*)o)[k%8]=make_uint4(0,0,0,0); to_unit(); } warp_meet(); if(k==0) bring_expect(full+b,4*bytes);
        if(k<4) bring(S+(k/2?2*DE+128+k%2*DO_:k%2*DE)+top*128,mine+z*next,bytes,full+b); } } }
  else { const int k0=t%32; const uint4 none=make_uint4(0,0,0,0); for(int j=0;j<NR;++j){ const int i=i0+j,s=i/per,r=i%per,y0=r/l.tx*16,tx=r%l.tx;                                              // ---- put the column of the strip before in place
      for(int z=w-11;z<16;z+=2){ const int n=j*16+z,b=n%RB; uint4*const O=(uint4*)(shm+b*DL+2*DE+128),*const K=(uint4*)(shm+DC)+z*66; uint4 a[3],c[3];
        UNROLL
        for(int m=0;m<3;++m){ const int k=k0+m*32; if(k<66){ const int h=k/33,y=2*y0-1+k%33; c[m]=tx==0||y<0?none:j==0?*(const uint4*)(strip(s,z,h,1,tx-1)+y*128+112):K[k]; } }
        bar_wait(part+n%(2*RB),(n/(2*RB))&1);
        UNROLL
        for(int m=0;m<3;++m){ const int k=k0+m*32; if(k<66) a[m]=O[k/33*(DO_/16)+k%33*8+7]; }
        warp_meet();
        UNROLL
        for(int m=0;m<3;++m){ const int k=k0+m*32; if(k<66) O[k/33*(DO_/16)+k%33*8-1]=c[m],K[k]=a[m]; }
        to_unit(); warp_meet(); if(k0==0) bar_arrive(moved+b); } } }
  __syncthreads(); if(w==8) tm_give(*tmp,512); }
template<class T> static int down0_(ST q,Down l,const void*F,const void*V,void*Y,I8*P,int*over){ return launch(down0<T>,min(units(),l.items),DTH,DALL,q,l,(const char*)F,(const char*)V,(char*)Y,P,over); }
// F: as lookz writes it; V: downz() of the weights; Y: (squares*8 layers, 3 blocks, H, W, 16); G: groups of the averages (16 or fewer). H, W: of the answer
extern "C" int downy(ST q,int half,int B,int H,int W,int G,const void*F,const void*V,void*Y,I8*P,int*over){ if(H%16||W%8||G>16||16%G) return -1; Down l={H,W,B,G,W/8,H/16,0}; l.items=B*l.tx*l.ty; return TWO(down0_)(q,l,F,V,Y,P,over); }
// ==== second look and pick of the first level, from the bent layers F: the depth convolution on the unit again, averaged, bent and rounded; 4 heads on the unit; softmax over the 16 layers, the depth's mean and spread for each head, weighted sum and largest value of the bent layers (32 numbers),
// the 1x1 convolution behind them on the unit (16 numbers a place), rounded, and its averages. Tiles as in the first look; jobs: bring F, start the depth convolution, bend (16 warps), start the heads, mix (8 warps), start the 1x1 convolution, take its answers (4 warps). The largest values were taken in the first look, two for every place and channel
static const int CA=2*LF,CSL=3,CM=CA+CSL*16384,CW=CM+2*8192,CH_=CW+2*144*16,CQ=CH_+384,CS=CQ+1024,CB=CS+4*2048,CZ=CB+16*256,CN=CZ+344*16,CALL_=CN+(8+8+4+4+3+3+1+1+2+2+2+2+2)*8+16,CTH=32*32;     // two tiles of F, 3 windows of 4 bent layers, two mixes, weights, sums, norm lines, bells
template<class T> __global__ void __launch_bounds__(CTH,1) choose0(Deep l,Norm on,const uint4*__restrict__ F,const char*__restrict__ W,Shift zb,const I8*__restrict__ Pn,const char*__restrict__ H,const char*__restrict__ Q,I8*__restrict__ P,uint4*__restrict__ Y,float*__restrict__ Fo,int GP,int*over){ SHM;
  const int t=threadIdx.x,w=t/32,L=t%32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),per=2*l.tx*l.ty,mine=(i1-i0)*4;
  U8*const full=(U8*)(shm+CN),*const gone=full+8,*const deep=gone+8,*const seen=deep+4,*const bent=seen+4,*const free_=bent+CSL,*const head=free_+CSL,*const hseen=head+1,*const mixed=hseen+1,*const out=mixed+2,*const oseen=out+2,*const mfree=oseen+2,*const tops=mfree+2; U4*const tmp=(U4*)(tops+2);
  if(w==24){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<2;++k) bar_new(tops+k); for(int k=0;k<8;++k) bar_new(full+k),bar_new(gone+k,8); for(int k=0;k<2;++k) bar_new(mixed+k,8),bar_new(out+k),bar_new(oseen+k,4),bar_new(mfree+k); for(int k=0;k<4;++k) bar_new(deep+k),bar_new(seen+k,16); for(int k=0;k<CSL;++k) bar_new(bent+k,16),bar_new(free_+k); bar_new(head); bar_new(hseen,8); } }
  if(t<288) ((uint4*)(shm+CW))[t]=((const uint4*)W)[t]; if(t<24) ((uint4*)(shm+CH_))[t]=((const uint4*)H)[t]; if(t<64) ((uint4*)(shm+CQ))[t]=((const uint4*)Q)[t]; shift_table<T>(shm+CZ,zb); to_unit(); __syncthreads();
  const U4 col=*tmp,rows=(U4)(w%4*32)<<16; CLOCK(12)
  if(w<16){ const int h=w/4%2,m=w/8*2; char*const own=shm+CB+w*256; const U4 a=fixed_at(own)+h*32,e=a+64; int sq=-1; const U4 at=(col+m*16+h*8)|rows,to=fixed_at(shm+CA)+m*4096+h*2048+(w%4*32+L)*16;                    // ---- bend: a lane has one place, a warp half of the channels and 2 of a window's 4 layers
    int sl=0,ring=0,s=i0*4/per,left=(s+1)*per-i0*4; for(int n=0;n<mine;++n){ if(n==left) ++s,left+=per; if(s!=sq) lines<16>(own,Pn,on,s,16/on.G),sq=s;                    // sl: the window's place; ring: 0 in the first round, then 2 and 1 in turn
      UNROLL
      for(int j=0;j<4;++j){ TICK(0) bar_wait(deep+j,n&1); unit_seen(); TICK(1) float f[16]; tm_read<8>(f,at+j*64); tm_read<8>(f+8,at+j*64+16); tm_ready(); U4 d[8]; const float ok=bend16<T,8>(d,f,a,e); TICK(2)
        if(BEND_>1&&__builtin_expect(ok==0.f,0)){ tm_read<8>(f,at+j*64); tm_read<8>(f+8,at+j*64+16); tm_ready(); bend16<T,8,1>(d,f,a,e); }                    // once more, a division for every number
        if(ring) bar_wait(free_+sl,ring&1); TICK(3) sh_put(to,sl*16384,four(d)); sh_put(to,sl*16384+4096,four(d+4)); unit_free(); to_unit(); warp_meet(); if(L==0){ bar_arrive(seen+j); bar_arrive(bent+sl); } if(++sl==CSL) sl=0,ring=ring==2?1:2; } TICK(4) } TELL(0) }
  else if(w<24){ const int h=w/4%2,row=w%4*32+L,off=(row/8*l.W+row%8*2)*8+h*2;                        // ---- mix: a lane has one place and two heads with their 8 channels
    Spot at=spot(l,i0*4); for(int n=0;n<mine;step(at,l,n),++n){ const int b=n&1; TICK(0) bar_wait(head,n&1); unit_seen(); TICK(1) Duo g[16]; float t0=-1e30f,t1=-1e30f; const Duo k2=twice(-KS);                    // g: the two heads side by side
        UNROLL
        for(int q=0;q<4;++q){ float f[16]; tm_read<16>(f,(col+256+q*16)|rows); tm_ready();
          UNROLL
          for(int z=0;z<4;++z){ const float a=h?f[z*4+2]:f[z*4],b=h?f[z*4+3]:f[z*4+1]; g[q*4+z]=duo(a,b); t0=fmaxf(t0,a); t1=fmaxf(t1,b); } }
        unit_free(); warp_meet(); if(L==0) bar_arrive(hseen); float*const fo=Fo+(size_t)at.at*8+off; const Duo s2=duo(t0*KS,t1*KS); Duo all=twice(0.f),m=all,v=all;
        UNROLL
        for(int z=0;z<16;++z){ g[z]=two(mad(g[z],k2,s2)); all=add(all,g[z]); }
        all=duo(over1(at0(all)),over1(at1(all)));
        UNROLL
        for(int z=0;z<16;++z){ g[z]=mul(g[z],all); m=mad(g[z],twice(-1.f+2.f*z/15),m); }
        UNROLL
        for(int z=0;z<16;++z){ const Duo c=less(twice(-1.f+2.f*z/15),m); v=mad(mul(g[z],c),c,v); }
        *(float2*)fo=make_float2(at0(m),at1(m)); *(float2*)(fo+4)=make_float2(at0(v),at1(v));
        TICK(2) Duo x[4]; const U4 from=fixed_at(shm+b*LF)+h*2048+row*16;
        UNROLL
        for(int k=0;k<4;++k) x[k]=twice(0.f);
        UNROLL
        for(int z=0;z<16;++z){ const uint4 r=sh_get(from,z*4096); const U4 r4[4]={r.x,r.y,r.z,r.w}; const Duo g0=twice(at0(g[z])),g1=twice(at1(g[z]));
          UNROLL
          for(int k=0;k<4;++k) x[k]=mad(duo(lo<T>(r4[k]),hi<T>(r4[k])),k<2?g0:g1,x[k]);
          if(z%4==3){ warp_meet(); if(L==0) bar_arrive(gone+b*4+z/4); } }
        U4 d[4],c[4];
        UNROLL
        for(int k=0;k<4;++k) d[k]=pack<T>(x[k]);
        bar_wait(tops+b,(n/2)&1); const U4 M=fixed_at(shm+CM+b*8192)+h*2048+row*16; { const uint4 p0=sh_get(M,4096),p1=sh_get(M,0); const U4 q0[4]={p0.x,p0.y,p0.z,p0.w},q1[4]={p1.x,p1.y,p1.z,p1.w};                    // the largest of either half of the layers lie where this tile's sums go
          UNROLL
          for(int k=0;k<4;++k) c[k]=max2<T>(q0[k],q1[k]); }
        sh_put(M,0,four(d)); sh_put(M,4096,four(c)); to_unit(); warp_meet(); if(L==0) bar_arrive(mixed+b); TICK(3) } TELL(1) }
  else if(w>=28){ const int row=w%4*32+L,off=(row/8*l.W+row%8*2)*2; int s=i0*4/per,left=(s+1)*per-i0*4; Duo u[8],v[8]; Tot sum; clear(sum); bool big=false;                                                 // ---- the 1x1 convolution's answers
    Spot at=spot(l,i0*4); for(int n=0;n<mine;step(at,l,n),++n){ const int b=n&1; if(n%4==0) clear<8>(u,v);
      bar_wait(out+b,(n/2)&1); unit_seen(); TICK(0) uint4*const y=Y+(size_t)at.at*2+off;
      UNROLL
      for(int e=0;e<2;++e){ float f[8]; tm_read<8>(f,(col+384+b*16+e*8)|rows); tm_ready(); U4 d[4];
        UNROLL
        for(int k=0;k<4;++k) d[k]=pack<T>(f[2*k],f[2*k+1]);
        y[e]=four(d); tally<8>(u+e*4,v+e*4,f); }
      unit_free(); warp_meet(); if(L==0) bar_arrive(oseen+b);
      if(n%4==3){ float u2[16],v2[16]; apart<8>(u2,u); apart<8>(v2,v); turn(sum,(float*)(shm+CS)+(w-28)*512,u2,v2,big); if(n+1==mine||n+1==left) hand_in(P+((size_t)s*GP+t%16/(16/GP))*3,sum,big,over+s); if(n+1==left) ++s,left+=per; } TICK(1) } TELL(4) }
  else if(w==24){ const U8 Bw=matrix(shm+CW,144*16,128); for(int n=0;n<mine;++n){ const int b=n&1;                    // ---- start the depth convolution: answers 4j..4j+3 need the layers up to 4j+4
      for(int j=0;j<4;++j){ if(j==0) bar_wait(full+b*4,(n/2)&1); if(j<3) bar_wait(full+b*4+j+1,(n/2)&1); TICK(0) if(n) bar_wait(seen+j,(n-1)&1); unit_seen(); TICK(1) if(elect()){ deep4<T>(col+j*64,shm+b*LF,Bw,j); add_shift<T>(col+j*64,shm+CZ,j); bar_after(deep+j); } } } TELL(2) }
  else if(w==25){ const U8 Bh=matrix(shm+CH_,192,128); for(int r=0;r<mine*4;++r){ const int n=r/4,j=r%4,sl=r%CSL; bar_wait(bent+sl,(r/CSL)&1); TICK(0) if(j==0&&n) bar_wait(hseen,(n-1)&1); unit_seen(); TICK(1) if(elect()){                    // ---- start the heads: two layers share 8 columns, each adds zeros to the other's four
        UNROLL
        for(int u=0;u<4;++u) unit(col+256+(j*4+u)/2*8,matrix(shm+CA+sl*16384+u*4096,2048,128),Bh+(U8)(u%2*4),order<T>(8),u%2);
        bar_after(free_+sl); if(j==3) bar_after(head); } } TELL(3) }
  else if(w==26){ Walk at=walk_to(l,i0*4); for(int n=0;n<mine;++n,walk(at,l)){ const int s=at.s,y0=at.y0,tx=at.tx,px=at.px,b=n&1; for(int j=0;j<4;++j){ if(n>1) bar_wait(gone+b*4+j,(n/2-1)&1);                                // ---- bring the bent layers, four at a time
      if(L==0) bring_expect(full+b*4+j,16384); if(L<8) bring(shm+b*LF+(j*8+L)*2048,F+(((((((size_t)s*16+j*4+L/2)*2+L%2)*2+px)*l.tx+tx)*l.H)+y0)*8,2048,full+b*4+j); }
      if(n>1) bar_wait(mfree+b,(n/2-1)&1); if(L==0){ bring_expect(tops+b,8192); bring(shm+CM+b*8192,F+(size_t)l.B*l.H*l.W*32+(size_t)(i0*4+n)*512,8192,tops+b); } } }
  else { const U8 Bq=matrix(shm+CQ,256,128); for(int n=0;n<mine;++n){ const int b=n&1; bar_wait(mixed+b,(n/2)&1); TICK(0) if(n>1) bar_wait(oseen+b,(n/2-1)&1); unit_seen(); if(elect()){                     // ---- start the 1x1 convolution
        UNROLL
        for(int u=0;u<2;++u) unit(col+384+b*16,matrix(shm+CM+b*8192+u*4096,2048,128),Bq+(U8)(u*32),order<T>(16),u>0);
        bar_after(out+b); bar_after(mfree+b); } } }
  __syncthreads(); if(w==24) tm_give(col,512); }
template<class T> static int choose0_(ST q,Deep l,const Norm&on,const void*F,const void*W,const Shift&zb,const I8*Pn,const void*H,const void*Q,I8*P,void*Y,float*Fo,int GP,int*over){ return launch(choose0<T>,min(units(),l.items),CTH,CALL_,q,l,on,(const uint4*)F,(const char*)W,zb,Pn,(const char*)H,(const char*)Q,P,(uint4*)Y,Fo,GP,over); }
// F: as lookz writes it; W, zb: as for lookz; Pn: its averages (Gn groups); gn, bn: the norm's scale and shift; H: headz() of the 4 heads; Q: pieces() of the 1x1 convolution (16 out, weighted sums before largest values) -> P: averages of its answers (GP groups), Y: (squares, H*W, 16), Fo: (squares, H*W, 8)
extern "C" int choosez(ST q,int half,int B,int H,int W,float eps,const void*F,const void*Wd,const float*zb,const I8*Pn,int Gn,const float*gn,const float*bn,const void*Hd,const void*Q,int GP,I8*P,void*Y,float*Fo,int*over){ if(H%16||W%32||16%Gn||16%GP) return -1; Deep l={H,W,B,W/16,H/16,0,0}; l.items=B*2*l.tx*l.ty/4; return TWO(choose0_)(q,l,norm((I8)H*W*16,16,Gn,eps,gn,bn,0),F,Wd,shift(zb),Pn,Hd,Q,P,Y,Fo,GP,over); }
// ==== the depth poolings of the next two levels: D layers of C channels a place, channels last, one layer a picture (8 x 48 and 4 x 96) -> depth convolution to M=C/2 channels; no neighbours are needed, so a tile is 128 places one after the other: one piece of memory a layer.
// It comes in whole and is turned round where it lies (128 threads hold it for a moment): then a layer is C/16 matrices for the unit. Four windows of 48 columns a tile (2 or 1 answer layers)
template<int D,int C> struct Lev{ static const int M=C/2,WA=D/4,GL=C==48?12:16,LB=C*256,KC=C/16,WC=(2*WA+1)*M*32,NW=KC*WC; };       // GL: groups of the depth convolution's averages; WC: bytes of weights for 16 inputs
struct Mid{ int B,HW,tiles,items; };
// Several teams of warps share that work. A bell only tells one ring from the next, so whoever waits for a bell must see every ring of it: `here` has as many bells as it takes until the same team has the same buffer again
template<int D,int C,int NB> DEV void turn_round(char*buf,int tl,int team){ static const int K=C/8; uint4 v[K]; const int l=tl%K; const U4 from=fixed_at(buf)+tl*C*2,to=fixed_at(buf)+tl*16; 
  auto at=[&](int i){ const int q=l+i; return q<K?q:q-K; };          // every lane starts with another piece, so no two want the same bank of shared memory at once
  UNROLL
  for(int i=0;i<K;++i) v[i]=sh_get(from+at(i)*16,0);
  meet(team,128);
  UNROLL
  for(int i=0;i<K;++i) sh_put(to+at(i)*2048,0,v[i]);
  to_unit(); warp_meet(); }
// one warp brings the layers: every lane has one buffer and asks for its next layer as soon as the last use of the one before is over (free_ rings; HASTY, only for the tests: without waiting for that)
template<int D,int C,int NB,int MB,bool HASTY=false> DEV void bring_layers(const Mid&l,const char*X,char*shm,int i0,int mine,U8*here,U8*free_){ static const int LB=C*256; const int b=threadIdx.x%32; if(b<NB) for(int r=b;r<mine*D;r+=NB){ if(r>=NB&&!HASTY) lane_wait(free_+b,(r/NB-1)&1); const int i=i0+r/D,s=i/l.tiles;
    bring_expect(here+r%MB,LB); bring(shm+b*LB,X+(((size_t)s*D+r%D)*l.HW+(size_t)(i%l.tiles)*128)*C*2,LB,here+r%MB); } }
// window j (48 columns) of the depth convolution from the layers around it; layer(z): where layer z lies
template<class T,int D,int C,class F> DEV void deep_mid(U4 to,F layer,const char*W,const char*Z,int j){ typedef Lev<D,C> V; const int a0=j*V::WA,z0=max(a0-1,0),z1=min(a0+V::WA,D-1);
  for(int z=z0;z<=z1;++z){ const U8 A=matrix(layer(z),2048,128),Bw=matrix(W,V::WC/2,128)+(U8)((V::WA-(z-a0))*V::M);
    UNROLL
    for(int k=0;k<V::KC;++k) unit(to,A+(U8)(k*256),Bw+(U8)(k*V::WC/16),order<T>(48),z>z0||k>0); }
  unit(to,matrix(Z+4096,384,16),matrix(Z+j*768,4480-j*768,128),order<T>(48),true); }
static const int MTH=18*32;
template<class T,int D,int C> __global__ void __launch_bounds__(MTH,1) lookm(Mid l,const char*__restrict__ X,const char*__restrict__ W,Shift zb,I8*__restrict__ P,int*over){ SHM; typedef Lev<D,C> V;
  static const int NB=C==48?14:7,MB=2*NB,LB=V::LB,OW=NB*LB,OZ=OW+V::NW,OS=OZ+344*16,ON=OS+8*2048; const int t=threadIdx.x,w=t/32,L=t%32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x)*2,i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)*2,mine=i1-i0;
  U8*const here=(U8*)(shm+ON),*const flat=here+MB,*const free_=flat+NB,*const done=free_+NB,*const seen=done+8; U4*const tmp=(U4*)(seen+8);
  if(w==16){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<MB;++k) bar_new(here+k); for(int k=0;k<NB;++k) bar_new(flat+k,4),bar_new(free_+k); for(int k=0;k<8;++k) bar_new(done+k),bar_new(seen+k,4); } }
  for(int k=t;k<V::NW/16;k+=MTH) ((uint4*)(shm+OW))[k]=((const uint4*)W)[k]; shift_table<T>(shm+OZ,zb); to_unit(); __syncthreads(); const U4 col=*tmp; CLOCK(12)
  if(w<8){ const int tm=w/4,tl=t%128; for(int r=tm;r<mine*D;r+=2){ const int b=r%NB; TICK(0) bar_wait(here+r%MB,(r/MB)&1); TICK(1) turn_round<D,C,NB>(shm+b*LB,tl,1+tm); if(L==0) bar_arrive(flat+b); } TELL(0) }                    // ---- turn the layers round
  else if(w<16){ static const bool PAIRS=V::M/V::GL==2; const int j0=(w-8)/4; const U4 rows=(U4)(w%4*32)<<16; float u[16],v[16]; Duo u2[V::GL],v2[V::GL]; Tot sum; clear(sum); bool big=false;                                                       // ---- averages: a warp has every second window
    for(int n=0;n<mine;++n){ if(n%2==0){ clear<V::GL>(u2,v2);
        UNROLL
        for(int k=0;k<16;++k) u[k]=v[k]=0; }
      for(int j=j0;j<4;j+=2){ const int q=n%2*4+j; TICK(0) bar_wait(done+q,(n/2)&1); unit_seen(); TICK(1)
        UNROLL
        for(int e=0;e<48;e+=24){ float f[24]; tm_read<24>(f,(col+q*48+e)|rows); tm_ready();
          if(PAIRS) tally<24>(u2+(V::M==48?e/2:0),v2+(V::M==48?e/2:0),f);
          else
            UNROLL
            for(int k=0;k<24;++k){ const int g=(e+k)%V::M/(V::M/V::GL); u[g]+=f[k]; v[g]=__fmaf_rn(f[k],f[k],v[g]); } }
        unit_free(); warp_meet(); if(L==0) bar_arrive(seen+q); }
      if(n%2){ const int s=(i0+n)/l.tiles; if(PAIRS)
          UNROLL
          for(int k=0;k<V::GL;++k) u[k]=at0(u2[k])+at1(u2[k]),v[k]=at0(v2[k])+at1(v2[k]);
        turn(sum,(float*)(shm+OS)+(w-8)*512,u,v,big); if(n+1==mine||(i0+n+1)/l.tiles!=s){ if(t%16<V::GL) hand_in(P+((size_t)s*V::GL+t%16)*3,sum,big,over+s); else clear(sum); } } } TELL(1) }
  else if(w==16){ int got=0; for(int n=0;n<mine;++n) for(int j=0;j<4;++j){ const int q=n%2*4+j,z1=min((j+1)*V::WA,D-1); for(;got<=n*D+z1;++got) bar_wait(flat+got%NB,(got/NB)&1); TICK(0) if(n>1) bar_wait(seen+q,(n/2-1)&1); unit_seen(); TICK(1) if(elect()){                       // ---- start the unit
        deep_mid<T,D,C>(col+q*48,[&](int z){ return shm+(n*D+z)%NB*LB; },shm+OW,shm+OZ,j); bar_after(done+q); for(int z=0;z<D;++z) if(min((z+1)/V::WA,3)==j) bar_after(free_+(n*D+z)%NB); } } TELL(2) }
  else bring_layers<D,C,NB,MB>(l,X,shm,i0,mine,here,free_);
  __syncthreads(); if(w==16) tm_give(col,512); }
// second look and pick: average and bend the depth convolution (12 warps), 4 heads on the unit, softmax over the layers, depth's mean and spread, weighted sum and largest value of X (8 warps, 8 channels at a time), the 1x1 convolution 2C -> C on the unit, its answers rounded, written and averaged (the 4 warps that also turn the layers round)
static const int PTH=28*32;
template<class T,int D,int C> __global__ void __launch_bounds__(PTH,1) pickm(Mid l,Norm on,const char*__restrict__ X,const char*__restrict__ W,Shift zb,const I8*__restrict__ Pn,const char*__restrict__ H,const char*__restrict__ Q,I8*__restrict__ P,uint4*__restrict__ Y,float*__restrict__ Fo,int*over){ SHM; typedef Lev<D,C> V;
  static const int NB=C==48?12:4,MB=C==48?24:4,SL=2,MS=2,KH=(V::M+15)/16,LB=V::LB,OW=NB*LB,OZ=OW+V::NW,OQ=OZ+344*16,OH=OQ+2*V::KC*C*32,OA=OH+KH*384,OM=OA+SL*12288,OB=OM+MS*8192,OS=OB+12*256,ON=OS+4*2048,CH0=192,CO=192+D*4;
  const int t=threadIdx.x,w=t/32,L=t%32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x)*2,i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)*2,mine=i1-i0,row=w%4*32+L;
  U8*const here=(U8*)(shm+ON),*const flat=here+MB,*const gone=flat+NB,*const deep=gone+NB,*const seen=deep+4,*const bent=seen+4,*const afree=bent+SL,*const head=afree+SL,*const hseen=head+1,*const mixd=hseen+1,*const mfree=mixd+MS,*const out=mfree+MS,*const oseen=out+2; U4*const tmp=(U4*)(oseen+2);
  if(w==24){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<MB;++k) bar_new(here+k); for(int k=0;k<NB;++k) bar_new(flat+k,4),bar_new(gone+k,8); for(int k=0;k<4;++k) bar_new(deep+k),bar_new(seen+k,12); for(int k=0;k<SL;++k) bar_new(bent+k,12),bar_new(afree+k); bar_new(head); bar_new(hseen,8); for(int k=0;k<MS;++k) bar_new(mixd+k,8),bar_new(mfree+k); for(int k=0;k<2;++k) bar_new(out+k),bar_new(oseen+k,4); } }
  for(int k=t;k<V::NW/16;k+=PTH) ((uint4*)(shm+OW))[k]=((const uint4*)W)[k]; for(int k=t;k<2*V::KC*C*2;k+=PTH) ((uint4*)(shm+OQ))[k]=((const uint4*)Q)[k]; if(t<KH*24) ((uint4*)(shm+OH))[t]=((const uint4*)H)[t]; shift_table<T>(shm+OZ,zb); to_unit(); __syncthreads();
  const U4 col=*tmp,rows=(U4)(w%4*32)<<16; CLOCK(12)
  if(w<12){ static const int NA=V::M/3; const int b=w/4; char*const own=shm+OB+w*256; const U4 a=fixed_at(own),e=a+NA*4; int sq=-1; const U4 at=(col+b*NA)|rows,to=fixed_at(shm+OA)+(V::WA==2?b:2*b)*2048+row*16; static const int up=V::WA==2?3*2048:2048;                                   // ---- bend
    int s=i0/l.tiles,left=(s+1)*l.tiles-i0; for(int n=0;n<mine;++n){ if(n==left) ++s,left+=l.tiles; if(s!=sq) lines<NA>(own,Pn,on,s,V::M/on.G,b*NA),sq=s;
      for(int j=0;j<4;++j){ const int r=n*4+j,sl=r%SL; TICK(0) bar_wait(deep+j,n&1); unit_seen(); TICK(1) float f[16]; tm_read<8>(f,at+j*48); tm_read<8>(f+8,at+j*48+(V::WA==2?V::M:8)); tm_ready(); unit_free(); warp_meet(); if(L==0) bar_arrive(seen+j); U4 d[8]; bend16<T,NA,1>(d,f,a,e); TICK(2) if(r>=SL) bar_wait(afree+sl,(r/SL-1)&1); TICK(3) const U4 o=to+sl*12288; sh_put(o,0,four(d)); sh_put(o,up,four(d+4)); to_unit(); warp_meet(); if(L==0) bar_arrive(bent+sl); } } TELL(0) }
  else if(w<20){ const int m=(w-12)/4;                                                              // ---- mix: a lane has one place, a warp every second 8 channels
    for(int n=0;n<mine;++n){ TICK(3) for(int z=1+m;z<D;z+=3){ const int r=n*D+z,b=r%NB; bar_wait(here+r%MB,(r/MB)&1); turn_round<D,C,NB>(shm+b*LB,row,2+m); if(L==0) bar_arrive(flat+b); } TICK(0) bar_wait(head,n&1); unit_seen(); TICK(1) Duo g[2][D]; float top[4]={-1e30f,-1e30f,-1e30f,-1e30f};                    // g: heads 0 and 1, 2 and 3 side by side
      UNROLL
      for(int q=0;q<D;q+=4){ float f[16]; tm_read<16>(f,(col+CH0+q*4)|rows); tm_ready();
        UNROLL
        for(int z=0;z<4;++z){ g[0][q+z]=duo(f[z*4],f[z*4+1]); g[1][q+z]=duo(f[z*4+2],f[z*4+3]);
          UNROLL
          for(int h=0;h<4;++h) top[h]=fmaxf(top[h],f[z*4+h]); } }
      unit_free(); warp_meet(); if(L==0) bar_arrive(hseen); const int i=i0+n,s=i/l.tiles; float*const fo=Fo+((size_t)s*l.HW+(size_t)(i%l.tiles)*128+row)*8;
      UNROLL
      for(int h=0;h<2;++h){ const Duo k2=twice(-KS),s2=duo(top[2*h]*KS,top[2*h+1]*KS); Duo all=twice(0.f);
        UNROLL
        for(int z=0;z<D;++z){ g[h][z]=two(mad(g[h][z],k2,s2)); all=add(all,g[h][z]); }
        all=duo(over1(at0(all)),over1(at1(all)));
        UNROLL
        for(int z=0;z<D;++z) g[h][z]=mul(g[h][z],all);
        if(h==m){ Duo mm=twice(0.f),vv=mm;
          UNROLL
          for(int z=0;z<D;++z) mm=mad(g[h][z],twice(-1.f+2.f*z/(D-1)),mm);
          UNROLL
          for(int z=0;z<D;++z){ const Duo c=less(twice(-1.f+2.f*z/(D-1)),mm); vv=mad(mul(g[h][z],c),c,vv); }
          *(float2*)(fo+2*h)=make_float2(at0(mm),at1(mm)); *(float2*)(fo+4+2*h)=make_float2(at0(vv),at1(vv)); } }
      TICK(2) U4 from[D];
      UNROLL
      for(int z=0;z<D;++z) from[z]=where(shm+(n*D+z)%NB*LB)+m*2048+row*16;
      UNROLL
      for(int k=0;k<V::KC;++k){ Duo x[4]; U4 y[4];
        UNROLL
        for(int c=0;c<4;++c) x[c]=twice(0.f),y[c]=least<T>();
        UNROLL
        for(int mm=0;mm<2;++mm) if(mm==m)
          UNROLL
          for(int z=0;z<D;++z){ const uint4 r=sh_get(from[z],k*4096); const U4 r4[4]={r.x,r.y,r.z,r.w}; static_assert(C%32==0,"8 channels side by side have one head"); const int h=(2*k+mm)*8/(C/4); const Duo gz=twice(h%2?at1(g[h/2][z]):at0(g[h/2][z]));
            UNROLL
            for(int c=0;c<4;++c) x[c]=mad(duo(lo<T>(r4[c]),hi<T>(r4[c])),gz,x[c]),y[c]=max2<T>(y[c],r4[c]); }
        U4 d[4];
        UNROLL
        for(int c=0;c<4;++c) d[c]=pack<T>(x[c]);
        const int r=n*V::KC+k,sl=r%MS; if(r>=MS) bar_wait(mfree+sl,(r/MS-1)&1); uint4*const o=(uint4*)(shm+OM+sl*8192+m*2048)+row; o[0]=four(d); o[256]=four(y); to_unit(); warp_meet(); if(L==0) bar_arrive(mixd+sl); }
      warp_meet(); if(L==0) for(int z=0;z<D;++z) bar_arrive(gone+(n*D+z)%NB); TICK(4) } TELL(1) }
  else if(w<24){ Tot sum; clear(sum); bool big=false; for(int n=0;n<=mine;++n){ if(n<mine) for(int z=0;z<D;z+=3){ const int r=n*D+z,b=r%NB; TICK(0) bar_wait(here+r%MB,(r/MB)&1); TICK(1) turn_round<D,C,NB>(shm+b*LB,row,1); if(L==0) bar_arrive(flat+b); }                    // ---- turn the layers round; the answers of the tile before, 8 at a time, their sums handed on tile by tile: nothing has to go to the stack
      if(n){ const int k=n-1,b=k&1,i=i0+k,s=i/l.tiles; float u[16],v[16];
        UNROLL
        for(int c=0;c<16;++c) u[c]=v[c]=0;
        TICK(2) bar_wait(out+b,(k/2)&1); unit_seen(); TICK(3) uint4*const y=Y+((size_t)s*l.HW+(size_t)(i%l.tiles)*128+row)*(C/8);
        UNROLL
        for(int q=0;q<C/8;++q){ float f[8]; tm_read<8>(f,(col+CO+b*C+q*8)|rows); tm_ready(); U4 d[4];
          UNROLL
          for(int c=0;c<4;++c) d[c]=pack<T>(f[2*c],f[2*c+1]);
          y[q]=four(d);
          UNROLL
          for(int c=0;c<8;++c){ const int g=(q*8+c)/(C/16); u[g]+=f[c]; v[g]=__fmaf_rn(f[c],f[c],v[g]); } }
        unit_free(); warp_meet(); if(L==0) bar_arrive(oseen+b); turn(sum,(float*)(shm+OS)+(w-20)*512,u,v,big); if(k+1==mine||(i+1)/l.tiles!=s) hand_in(P+((size_t)s*16+t%16)*3,sum,big,over+s); } } TELL(2) }
  else if(w==24){ int got=0; for(int n=0;n<mine;++n) for(int j=0;j<4;++j){ const int z1=min((j+1)*V::WA,D-1); for(;got<=n*D+z1;++got) bar_wait(flat+got%NB,(got/NB)&1); TICK(0) if(n) bar_wait(seen+j,(n-1)&1); unit_seen(); TICK(1) if(elect()){                       // ---- start the depth convolution
        deep_mid<T,D,C>(col+j*48,[&](int z){ return shm+(n*D+z)%NB*LB; },shm+OW,shm+OZ,j); bar_after(deep+j); } } TELL(3) }
  else if(w==25){ for(int r=0;r<mine*4;++r){ const int n=r/4,j=r%4,sl=r%SL; bar_wait(bent+sl,(r/SL)&1); TICK(0) if(j==0&&n) bar_wait(hseen,(n-1)&1); unit_seen(); TICK(1) if(elect()){                    // ---- start the heads: two layers share 8 columns, each adds zeros to the other's four
        UNROLL
        for(int q=0;q<V::WA;++q)
          UNROLL
          for(int k=0;k<KH;++k) unit(col+CH0+(j*V::WA+q)/2*8,matrix(shm+OA+sl*12288+q*6144+k*4096,V::M%16&&k==KH-1?0:2048,128),matrix(shm+OH+k*384+(j*V::WA+q)%2*64,192,128),order<T>(8),k>0||(j*V::WA+q)%2);
        bar_after(afree+sl); if(j==3) bar_after(head); } } TELL(4) }
  else if(w==26) bring_layers<D,C,NB,MB>(l,X,shm,i0,mine,here,gone);
  else for(int n=0;n<mine;++n){ const int b=n&1; for(int k=0;k<V::KC;++k){ const int r=n*V::KC+k,sl=r%MS; bar_wait(mixd+sl,(r/MS)&1); if(k==0&&n>1) bar_wait(oseen+b,(n/2-1)&1); unit_seen(); if(elect()){                               // ---- start the 1x1 convolution: 16 weighted sums and 16 largest values at a time
        UNROLL
        for(int q=0;q<2;++q) unit(col+CO+b*C,matrix(shm+OM+sl*8192+q*4096,2048,128),matrix(shm+OQ+(q*V::KC+k)*C*32,C*16,128),order<T>(C),q||k);
        bar_after(mfree+sl); if(k==V::KC-1) bar_after(out+b); } } }
  __syncthreads(); if(w==24) tm_give(col,512); }
// softmax over layers that come two at a time, with the depth's mean and spread. State (all relative to the largest head so far): a0 = sum e, a1 = sum e k, a2 = sum e k^2, where k is how many layers a layer lies before the next group; q = sum over pairs e e' (distance)^2, so the spread^2 of the layer number is q/a0^2.
// Every sum has only positive terms, nothing cancels, and nothing is divided on the way
struct Soft{ float t0,t1; Duo a0,a1,a2,q; };                                    // of two heads side by side
DEV void clear(Soft&s){ s.t0=s.t1=-1e30f; s.a0=s.a1=s.a2=s.q=twice(0.f); }
// weights of the next two layers (x, y: their heads) relative to the largest head now; gives by how much everything from before shrinks
DEV Duo weigh(float&t0,float&t1,Duo&x,Duo&y){ const Duo k2=twice(-KS),was=duo(t0,t1); t0=fmaxf(t0,fmaxf(at0(x),at0(y))); t1=fmaxf(t1,fmaxf(at1(x),at1(y))); const Duo s2=duo(t0*KS,t1*KS); x=two(mad(x,k2,s2)); y=two(mad(y,k2,s2)); return two(mad(was,k2,s2)); }
DEV void moments(Soft&s,Duo g0,Duo g1,Duo by){ const Duo a0=mul(s.a0,by),a1=mul(s.a1,by),a2=mul(s.a2,by),b0=add(g0,g1),t=twice(2.f),f=twice(4.f);
  s.q=add(mad(a2,b0,mul(g0,g1)),mad(mad(t,a1,a0),g1,mul(mul(s.q,by),by))); s.a2=add(mad(f,a1,a2),mad(f,a0,mad(f,g0,g1))); s.a1=add(mad(t,a0,a1),mad(t,g0,g1)); s.a0=add(a0,b0); }
// mean and spread of the depth, which runs from -1 to 1 over D layers
DEV void depth(const Soft&s,int D,Duo&m,Duo&v){ const Duo r=duo(over1(at0(s.a0)),over1(at1(s.a0))); const float st=2.f/(D-1); const Duo t=twice(st),rt=mul(r,t); m=less(twice(st*D-1.f),mul(rt,s.a1)); v=mul(mul(s.q,rt),rt); }
// the same for 8 layers of 48 channels, flowing: the layers go into the weighted sums and the largest values window by window (2 layers), as soon as their heads are there, so a layer's buffer is free again after about three windows and not only when the whole tile is through.
// 8 warps bend (each a layer of the window), 12 mix (4 for every 16 channels), 4 add up the depth's mean and spread and take the 1x1 convolution's answers; mixers and takers turn the layers round on the way, each team every fourth one
#ifndef LEAD_
#define LEAD_ 6
#endif
static const int LEAD=LEAD_;                                                   // before window g is mixed, layers up to 2g+LEAD are turned round. A layer comes when the one 12 before it is mixed, so more than 9 would wait for itself
template<class T> __global__ void __launch_bounds__(PTH,1) pick2(Mid l,Norm on,const char*__restrict__ X,const char*__restrict__ W,Shift zb,const I8*__restrict__ Pn,const char*__restrict__ H,const char*__restrict__ Q,I8*__restrict__ P,uint4*__restrict__ Y,float*__restrict__ Fo,int*over){ SHM; static const int D=8,C=48,M=24; typedef Lev<D,C> V;
  static const int NB=12,MB=24,KH=2,LB=V::LB,OW=NB*LB,OZ=OW+V::NW,OQ=OZ+344*16,OH=OQ+2*V::KC*C*32,OA=OH+KH*384,OM=OA+12288,OB=OM+3*8192,OS=OB+8*384,ON=OS+4*2048,CH0=192,CO=CH0+32;
  const int t=threadIdx.x,w=t/32,L=t%32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x)*2,i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)*2,mine=i1-i0,row=w%4*32+L;
  U8*const here=(U8*)(shm+ON),*const flat=here+MB,*const gone=flat+NB,*const deep=gone+NB,*const seen=deep+4,*const head=seen+4,*const hseen=head+4,*const mixd=hseen+4,*const mfree=mixd+3,*const out=mfree+3,*const oseen=out+2,*const bent=oseen+2,*const afree=bent+1; U4*const tmp=(U4*)(afree+1);
  if(w==24){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<MB;++k) bar_new(here+k); for(int k=0;k<NB;++k) bar_new(flat+k,4),bar_new(gone+k,12); for(int k=0;k<4;++k) bar_new(deep+k),bar_new(seen+k,8),bar_new(head+k),bar_new(hseen+k,16); for(int k=0;k<3;++k) bar_new(mixd+k,4),bar_new(mfree+k); for(int k=0;k<2;++k) bar_new(out+k),bar_new(oseen+k,4); bar_new(bent,8); bar_new(afree); } }
  for(int k=t;k<V::NW/16;k+=PTH) ((uint4*)(shm+OW))[k]=((const uint4*)W)[k]; for(int k=t;k<2*V::KC*C*2;k+=PTH) ((uint4*)(shm+OQ))[k]=((const uint4*)Q)[k]; if(t<KH*24) ((uint4*)(shm+OH))[t]=((const uint4*)H)[t]; shift_table<T>(shm+OZ,zb); to_unit(); __syncthreads();
  const U4 col=*tmp,rows=(U4)(w%4*32)<<16; CLOCK(12) int next=0; auto flatten=[&](int g,int team){ for(const int upto=min(2*g+LEAD,mine*D-1);next<=upto;++next) if(next%4==team){ const int b=next%NB; bar_wait(here+next%MB,(next/MB)&1); turn_round<D,C,NB>(shm+b*LB,row,1+team); if(L==0) bar_arrive(flat+b); } };
  if(w<8){ const int q=w/4; int sq=-1; char*const own=shm+OB+w*384; const U4 ab=fixed_at(own),at=(col+q*M)|rows,to=fixed_at(shm+OA)+q*6144+row*16;                                   // ---- bend; own: the square's norm lines, 24 factors and 24 shifts
    int s=i0/l.tiles,left=(s+1)*l.tiles-i0; for(int n=0;n<mine;++n){ if(n==left) ++s,left+=l.tiles; if(s!=sq) lines<M>(own,Pn,on,s,M/on.G),sq=s;
      for(int j=0;j<4;++j){ TICK(0) bar_wait(deep+j,n&1); unit_seen(); TICK(1) float f[24]; tm_read<24>(f,at+j*48); tm_ready(); unit_free(); warp_meet(); if(L==0) bar_arrive(seen+j); uint4 o[3];
        UNROLL
        for(int p=0;p<3;++p){ U4 d[4]; Duo y[4];
          UNROLL
          for(int e=0;e<2;++e){ const uint4 a4=sh_get(ab,(p*8+e*4)*4),e4=sh_get(ab,(M+p*8+e*4)*4); const float*const x=f+p*8+e*4; y[2*e]=mad(asduo(a4.x,a4.y),duo(x[0],x[1]),asduo(e4.x,e4.y)); y[2*e+1]=mad(asduo(a4.z,a4.w),duo(x[2],x[3]),asduo(e4.z,e4.w)); }
          silus<4,1>(y);
          UNROLL
          for(int e=0;e<4;++e) d[e]=pack<T>(y[e]);
          o[p]=four(d); }
        TICK(2) if(n||j) bar_wait(afree,(j+1)&1); TICK(3)
        UNROLL
        for(int p=0;p<3;++p) sh_put(to,p*2048,o[p]);
        to_unit(); warp_meet(); if(L==0) bar_arrive(bent); } } TELL(0) }
  else if(w<20){ const int m=(w-8)/4,cut=3-m; const U4 from=fixed_at(shm)+2*m*2048+row*16,to=fixed_at(shm+OM)+m*8192+row*16;                                                              // ---- mix: a lane has one place and 16 channels, which belong to heads m (the first 12-4m of them) and m+1
    for(int n=0;n<mine;++n){ Duo x[8],all=twice(0.f); float t0=-1e30f,t1=-1e30f; U4 y[8];
      UNROLL
      for(int k=0;k<8;++k) x[k]=twice(0.f),y[k]=least<T>();
      for(int j=0;j<4;++j){ TICK(3) flatten(n*4+j,m); TICK(0) bar_wait(head+j,n&1); unit_seen(); TICK(1) float f[8]; tm_read<8>(f,(col+CH0+j*8)|rows); tm_ready(); unit_free(); warp_meet(); if(L==0) bar_arrive(hseen+j);
        auto mine2=[&](int i){ return duo(m==0?f[i]:m==1?f[i+1]:f[i+2],m==0?f[i+1]:m==1?f[i+2]:f[i+3]); }; Duo g0=mine2(0),g1=mine2(4); const Duo by=weigh(t0,t1,g0,g1); all=mad(all,by,add(g0,g1));                    // this team's two heads side by side
        const U4 l0=from+(n*D+2*j)%NB*LB,l1=from+(n*D+2*j+1)%NB*LB;
        UNROLL
        for(int p=0;p<2;++p){ const uint4 r0=sh_get(l0,p*2048),r1=sh_get(l1,p*2048); const U4 u[4]={r0.x,r0.y,r0.z,r0.w},v[4]={r1.x,r1.y,r1.z,r1.w};
          UNROLL
          for(int e=0;e<2;++e){ const bool h=p*2+e>=cut; const Duo le=twice(h?at1(by):at0(by)),w0=twice(h?at1(g0):at0(g0)),w1=twice(h?at1(g1):at0(g1));
            UNROLL
            for(int c=0;c<2;++c){ const int i=e*2+c,k=p*4+i; x[k]=mad(duo(lo<T>(v[i]),hi<T>(v[i])),w1,mad(duo(lo<T>(u[i]),hi<T>(u[i])),w0,mul(x[k],le))); y[k]=max2<T>(y[k],max2<T>(u[i],v[i])); } } }
        warp_meet(); if(L==0) for(int z=max(2*j-1,0);z<D&&(z<=2*j||j==3);++z) bar_arrive(gone+(n*D+z)%NB); TICK(2) }                    // the depth convolution of the next window still needs layer 2j+1
      const float r0=over1(at0(all)),r1=over1(at1(all)); if(n) bar_wait(mfree+m,(n-1)&1);
      UNROLL
      for(int p=0;p<2;++p){ U4 d[4];
        UNROLL
        for(int c=0;c<4;++c) d[c]=pack<T>(mul(x[p*4+c],twice(p*2+c/2>=cut?r1:r0)));
        sh_put(to,p*2048,four(d)); sh_put(to,4096+p*2048,four(y+p*4)); }
      to_unit(); warp_meet(); if(L==0) bar_arrive(mixd+m); TICK(4) } TELL(1) }
  else if(w<24){ Tot sum; clear(sum); bool big=false; for(int n=0;n<=mine;++n){ if(n){ const int k=n-1,b=k&1,i=i0+k,s=i/l.tiles; TICK(3) bar_wait(out+b,(k/2)&1); unit_seen(); TICK(4) uint4*const y=Y+((size_t)s*l.HW+(size_t)(i%l.tiles)*128+row)*(C/8); float u[16],v[16];                    // ---- the answers of the tile before
        UNROLL
        for(int c=0;c<16;++c) u[c]=v[c]=0;
        UNROLL
        for(int e=0;e<3;++e){ float f[16]; tm_read<16>(f,(col+CO+b*C+e*16)|rows); tm_ready(); U4 d[8];
          UNROLL
          for(int c=0;c<8;++c) d[c]=pack<T>(f[2*c],f[2*c+1]);
          y[2*e]=four(d); y[2*e+1]=four(d+4);
          UNROLL
          for(int c=0;c<16;++c) u[(e*16+c)/3]+=f[c],v[(e*16+c)/3]=mad(f[c],f[c],v[(e*16+c)/3]); }
        unit_free(); warp_meet(); if(L==0) bar_arrive(oseen+b); turn(sum,(float*)(shm+OS)+(w-20)*512,u,v,big); if(k+1==mine||(i+1)/l.tiles!=s) hand_in(P+((size_t)s*16+t%16)*3,sum,big,over+s); }
      if(n<mine){ Soft q4[2];                    // ---- the depth's mean and spread
        clear(q4[0]); clear(q4[1]);
        for(int j=0;j<4;++j){ TICK(0) flatten(n*4+j,3); TICK(1) bar_wait(head+j,n&1); unit_seen(); TICK(2) float f[8]; tm_read<8>(f,(col+CH0+j*8)|rows); tm_ready(); unit_free(); warp_meet(); if(L==0) bar_arrive(hseen+j);
          UNROLL
          for(int h=0;h<2;++h){ Duo g0=duo(f[2*h],f[2*h+1]),g1=duo(f[4+2*h],f[5+2*h]); const Duo by=weigh(q4[h].t0,q4[h].t1,g0,g1); moments(q4[h],g0,g1,by); } }
        const int i=i0+n; float*const fo=Fo+((size_t)(i/l.tiles)*l.HW+(size_t)(i%l.tiles)*128+row)*8;
        UNROLL
        for(int h=0;h<2;++h){ Duo mm,vv; depth(q4[h],D,mm,vv); *(float2*)(fo+2*h)=make_float2(at0(mm),at1(mm)); *(float2*)(fo+4+2*h)=make_float2(at0(vv),at1(vv)); } } } TELL(2) }
  else if(w==24){ int got=0; for(int n=0;n<mine;++n) for(int j=0;j<4;++j){ const int z1=min((j+1)*V::WA,D-1); for(;got<=n*D+z1;++got) bar_wait(flat+got%NB,(got/NB)&1); TICK(0) if(n) bar_wait(seen+j,(n-1)&1); unit_seen(); TICK(1) if(elect()){                       // ---- start the depth convolution
        deep_mid<T,D,C>(col+j*48,[&](int z){ return shm+(n*D+z)%NB*LB; },shm+OW,shm+OZ,j); bar_after(deep+j); } } TELL(3) }
  else if(w==25){ for(int r=0;r<mine*4;++r){ const int n=r/4,j=r%4; bar_wait(bent,r&1); TICK(0) if(n) bar_wait(hseen+j,(n-1)&1); unit_seen(); TICK(1) if(elect()){                    // ---- start the heads: a window's two layers share 8 columns, each adds zeros to the other's four
        UNROLL
        for(int q=0;q<2;++q)
          UNROLL
          for(int k=0;k<KH;++k) unit(col+CH0+j*8,matrix(shm+OA+q*6144+k*4096,k?0:2048,128),matrix(shm+OH+k*384+q*64,192,128),order<T>(8),k>0||q);
        bar_after(afree); bar_after(head+j); } } TELL(4) }
  else if(w==26) bring_layers<D,C,NB,MB>(l,X,shm,i0,mine,here,gone);
  else for(int n=0;n<mine;++n){ const int b=n&1; for(int k=0;k<3;++k){ bar_wait(mixd+k,n&1); if(k==0&&n>1) bar_wait(oseen+b,(n/2-1)&1); unit_seen(); if(elect()){                               // ---- start the 1x1 convolution: 16 weighted sums and 16 largest values at a time
        UNROLL
        for(int q=0;q<2;++q) unit(col+CO+b*C,matrix(shm+OM+k*8192+q*4096,2048,128),matrix(shm+OQ+(q*3+k)*C*32,C*16,128),order<T>(C),q||k);
        bar_after(mfree+k); if(k==2) bar_after(out+b); } } }
  __syncthreads(); if(w==24) tm_give(col,512); }
static Shift shift_n(const float*zb,int n){ Shift z; for(int k=0;k<256;++k) z.z[k]=k<n?zb[k]:0.f; return z; }
static const int MID_MAX=232448;
template<class T> static int lookm_(ST q,int kind,Mid l,const void*X,const void*W,const Shift&zb,I8*P,int*over){ return kind==1?launch(lookm<T,8,48>,min(units(),l.items),MTH,MID_MAX,q,l,(const char*)X,(const char*)W,zb,P,over):launch(lookm<T,4,96>,min(units(),l.items),MTH,MID_MAX,q,l,(const char*)X,(const char*)W,zb,P,over); }
template<class T> static int pickm_(ST q,int kind,Mid l,const Norm&on,const void*X,const void*W,const Shift&zb,const I8*Pn,const void*H,const void*Q,I8*P,void*Y,float*Fo,int*over){ return kind==1?launch(pick2<T>,min(units(),l.items),PTH,MID_MAX,q,l,on,(const char*)X,(const char*)W,zb,Pn,(const char*)H,(const char*)Q,P,(uint4*)Y,Fo,over):launch(pickm<T,4,96>,min(units(),l.items),PTH,MID_MAX,q,l,on,(const char*)X,(const char*)W,zb,Pn,(const char*)H,(const char*)Q,P,(uint4*)Y,Fo,over); }
// kind 1: 8 layers of 48 channels, kind 2: 4 of 96. X: (squares * layers, HW, channels), used as it is; Wd: deepm(); zb: (layers, M) what the positions add, in the processor's memory -> P: averages of the depth convolution (12 or 16 groups)
extern "C" int lookmid(ST q,int half,int kind,int B,int HW,const void*X,const void*Wd,const float*zb,I8*P,int*over){ if((kind!=1&&kind!=2)||HW%256) return -1; Mid l={B,HW,HW/128,B*HW/256}; return TWO(lookm_)(q,kind,l,X,Wd,shift_n(zb,192),P,over); }
// Pn: those averages; gn, bn: the norm's scale and shift; H: headm() of the 4 heads; Q: pieces() of the 1x1 convolution (weighted sums before largest values) -> P: averages of its answers (16 groups), Y: (squares, HW, C), Fo: (squares, HW, 8)
extern "C" int choosemid(ST q,int half,int kind,int B,int HW,float eps,const void*X,const void*Wd,const float*zb,const I8*Pn,const float*gn,const float*bn,const void*Hd,const void*Q,I8*P,void*Y,float*Fo,int*over){ if((kind!=1&&kind!=2)||HW%256) return -1; Mid l={B,HW,HW/128,B*HW/256}; const int D=kind==1?8:4,M=kind==1?24:48; return TWO(pickm_)(q,kind,l,norm((I8)HW*D,M,kind==1?12:16,eps,gn,bn,0),X,Wd,shift_n(zb,192),Pn,Hd,Q,P,Y,Fo,over); }
