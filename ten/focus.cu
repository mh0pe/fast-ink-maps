// The end of a focus net (24x24 places, 21 layers of 64 channels), for Blackwell cards: from the last convolution to "how far every place's sheet lies from the middle", in two launches instead of some forty steps. Two nets can go through together.
//   score: normalise, add what is still to be added, bend; how likely each of 13 layers is (64 -> 1 over 3x3x3 places), softmax, the layers' weighted sums. One block for 8x8 places of a square
//   shift: 65 -> 32 -> 1 over 3x3 places with averages between, tanh, sixteen times as large (bicubic). One block a square, so the averages never leave it
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static inline long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; return (long long)rint((double)x); }
#define SHM char*const shm=emu_shm
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(bytes&&cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
#define SHM extern __shared__ __align__(128) char shm[]
#endif
DEV float4 load4(const float*p){ return *(const float4*)p; }
DEV void put8(float*v,float4 a,float4 b){ v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w; }
template<class T> DEV void open8(float*v,uint4 a){ v[0]=lo<T>(a.x); v[1]=hi<T>(a.x); v[2]=lo<T>(a.y); v[3]=hi<T>(a.y); v[4]=lo<T>(a.z); v[5]=hi<T>(a.z); v[6]=lo<T>(a.w); v[7]=hi<T>(a.w); }
template<class T> DEV uint4 shut8(const float*v){ return make_uint4(pack<T>(v[0],v[1]),pack<T>(v[2],v[3]),pack<T>(v[4],v[5]),pack<T>(v[6],v[7])); }
static const int FS=24,FP=FS*FS,FD=21,FC=64,FN=13,FZ=4;                       // side, places, layers, channels; the FN layers from FZ on are looked at
// y: the last convolution's answer, r: what is added before the bend (both squares x layers x places x channels, 16-bit); P: averages of y (8 groups); g, b, eps: their scale and shift. dl, dlb, sg: 64 -> 1 over 3x3x3, its shift, width of the prior;
// w1, g1, b1, eps1: 65 -> 32 over 3x3 and its averages (4 groups); w2, b2: 32 -> 1; m: the farthest shift. How weights lie: tails() in focus.py
struct Net{ const void*y,*r; const I8*P; const float*g,*b; const void*dl,*w1; const float*g1,*b1,*w2; float eps,eps1,dlb,sg,b2,m; };
static const int KN=FN*8*1600,KT=4*100*112,KU=FN*3*64*4,KW=4096,KP=(FN+1)*64*4,KALL=KN+KT+KU+KW+KP+8*8+16;
template<class T> __global__ void __launch_bounds__(512,1) score(Net na,Net nb,int B,float cv,float cm,uint4*__restrict__ F,float*__restrict__ O){
  SHM; const int t=threadIdx.x,w=t/32,i=blockIdx.x,sq=i/9,s=sq%B,c8=t%8,ty=i%9/3*8,tx=i%3*8; const Net&n=sq<B?na:nb; char*const N=shm; float*const tt=(float*)(shm+KN),*const uu=(float*)(shm+KN+KT); char*const W=shm+KN+KT+KU; float*const pp=(float*)(W+KW); float2*const sh=(float2*)(pp+(FN+1)*64); U8*const bell=(U8*)(sh+8); U4*const tmp=(U4*)(bell+1);
  if(w==0){ tm_take(tmp,512); tm_permit(); if(elect()) bar_new(bell); }
  if(t<8){ float r,m; finish(n.P+((size_t)s*8+t)*3,(I8)8*FD*FP,cv,cm,n.eps,r,m); sh[t]=make_float2(r,m); }
  if(t>=256) ((uint4*)W)[t-256]=((const uint4*)n.dl)[t-256]; __syncthreads(); const U4 col=*tmp;
  float a[8],e[8]; { const float2 rm=sh[c8]; put8(a,load4(n.g+c8*8),load4(n.g+c8*8+4)); put8(e,load4(n.b+c8*8),load4(n.b+c8*8+4));
    UNROLL
    for(int k=0;k<8;++k) a[k]*=rm.x,e[k]=__fmaf_rn(-a[k],rm.y,e[k]); }
  // 1. 13 layers of 10x10 places (one more on every side; nothing outside the square), normalised, added, bent, rounded once: 8 channels a piece, all places of a layer side by side
  for(int j0=0;j0<21;j0+=7){ uint4 y[7],r[7]; bool in[7];
    UNROLL
    for(int j=0;j<7;++j){ const int k=t/8+(j0+j)*64,q=k%100,Y=ty-1+q/10,X=tx-1+q%10; in[j]=k<FN*100&&Y>=0&&Y<FS&&X>=0&&X<FS; if(in[j]){ const size_t at=((size_t)(s*FD+FZ+k/100)*FP+Y*FS+X)*8+c8; y[j]=((const uint4*)n.y)[at]; r[j]=((const uint4*)n.r)[at]; } }
    UNROLL
    for(int j=0;j<7;++j){ const int k=t/8+(j0+j)*64; uint4 o=make_uint4(0,0,0,0); if(in[j]){ float u[8],v[8]; open8<T>(u,y[j]); open8<T>(v,r[j]);
        UNROLL
        for(int h=0;h<8;++h) u[h]=silu(__fmaf_rn(a[h],u[h],e[h])+v[h]);
        o=shut8<T>(u); } if(k<FN*100) *(uint4*)(N+((k/100*8+c8)*100+k%100)*16)=o; } }
  to_unit(); __syncthreads();
  // 2. at every place 64 -> 27: what it gives to each of its 27 neighbours' sums. Rows 100..127 of an instruction read into the next piece; nobody looks at them
  if(w==0&&elect()){ for(int r=0;r<4;++r) for(int z=0;z<FN;++z) unit(col+z*32,matrix(N+(z*8+2*r)*1600,1600,128),matrix(W+r*1024,512,128),order<T>(32),r>0); bar_after(bell); }
  bar_wait(bell,0); unit_seen();
  for(int b=0;b<4;++b){ const int z=b*4+w/4,q=w%4*32+t%32; if(z<FN){ float f[32]; tm_read<32>(f,(col+z*32)|((U4)(w%4*32)<<16)); tm_ready(); if(q<100)
        UNROLL
        for(int k=0;k<7;++k) ((float4*)tt)[(w/4*100+q)*7+k]=make_float4(f[4*k],f[4*k+1],f[4*k+2],f[4*k+3]); }
    __syncthreads(); for(int k=t;k<768;k+=512){ const int zs=k/192,d=k%192/64,p=k%64; if(b*4+zs<FN){ float u=0;
          UNROLL
          for(int h=0;h<9;++h) u+=tt[(zs*100+(p/8+h/3)*10+p%8+h%3)*28+d*9+h];
          uu[((b*4+zs)*3+d)*64+p]=u; } }
    __syncthreads(); }
  if(w==0){ unit_free(); tm_give(col,512); }
  // 3. how likely each layer is, and the layers' sums weighted with it
  if(t<64){ float l[FN],m=-1e30f,u=0,o=0;
    UNROLL
    for(int z=0;z<FN;++z){ float v=uu[(z*3+1)*64+t]; if(z>0) v+=uu[((z-1)*3)*64+t]; if(z<FN-1) v+=uu[((z+1)*3+2)*64+t]; const float d=(float)(z-FN/2)/n.sg; l[z]=v+n.dlb-.5f*d*d; m=fmaxf(m,l[z]); }
    UNROLL
    for(int z=0;z<FN;++z) l[z]=two((l[z]-m)*1.44269504f),u+=l[z];
    const float c=1.f/u;
    UNROLL
    for(int z=0;z<FN;++z){ l[z]*=c; pp[z*64+t]=l[z]; o=__fmaf_rn(l[z],(float)(z-FN/2),o); }
    pp[FN*64+t]=o; const size_t at=(size_t)sq*FP+(ty+t/8)*FS+tx+t%8; O[at]=o; const float v[8]={o,0,0,0,0,0,0,0}; F[at*9+8]=shut8<T>(v); }
  __syncthreads(); const int p=t/8,q=(p/8+1)*10+p%8+1; float v[8]={0,0,0,0,0,0,0,0};
  UNROLL
  for(int z=0;z<FN;++z){ float u[8]; open8<T>(u,*(const uint4*)(N+((z*8+c8)*100+q)*16)); const float c=pp[z*64+p];
    UNROLL
    for(int h=0;h<8;++h) v[h]=__fmaf_rn(u[h],c,v[h]); }
  F[((size_t)sq*FP+(ty+p/8)*FS+tx+p%8)*9+c8]=shut8<T>(v); }
// ---- one block a square: 576 threads, one a place
static const int QP=26*26*16,QN=10*QP,QW=45*1024,QV=576*9*4,QL=576*4,QH=24*384*4,QALL=QN+QW+QV+QL+QH+32;
// what the cubic through 4 points gives at a fraction t (a = -3/4, as torch does it; t is a whole number of 32nds, so all this is exact)
DEV void cubic(float*k,float t){ const float A=-.75f,u=1.f-t,x=t+1.f,y=u+1.f; k[0]=((A*x-5.f*A)*x+8.f*A)*x-4.f*A; k[1]=((A+2.f)*t-(A+3.f))*t*t+1.f; k[2]=((A+2.f)*u-(A+3.f))*u*u+1.f; k[3]=((A*y-5.f*A)*y+8.f*A)*y-4.f*A; }
template<class T> __global__ void __launch_bounds__(576,1) shift(Net na,Net nb,int B,float cv,float cm,const uint4*__restrict__ F,const float*__restrict__ O,float*__restrict__ D,int*over){
  SHM; const int t=threadIdx.x,w=t/32,sq=blockIdx.x,s=sq%B; const Net&n=sq<B?na:nb; char*const A=shm,*const W=A+QN; float*const vv=(float*)(W+QW),*const L=vv+576*9,*const H=L+576; U8*const bell=(U8*)(H+24*384); U4*const tmp=(U4*)(bell+1); I8*const sc=(I8*)A,*const sd=sc+576*12,*const tot=sd+24*12; float2*const rm=(float2*)(tot+12);
  if(w==0){ tm_take(tmp,256); tm_permit(); if(elect()) bar_new(bell); }
  for(int k=t;k<6760;k+=576){ const int c=k%10,q=k/10,Y=q/26-1,X=q%26-1; uint4 v=make_uint4(0,0,0,0); if(c<9&&Y>=0&&Y<FS&&X>=0&&X<FS) v=F[((size_t)sq*FP+Y*FS+X)*9+c]; *(uint4*)(A+c*QP+q*16)=v; }
  UNROLL
  for(int j=0;j<5;++j) ((uint4*)W)[t+j*576]=((const uint4*)n.w1)[t+j*576];
  to_unit(); __syncthreads(); const U4 col=*tmp;
  if(w==0&&elect()){ for(int r=0;r<5;++r) for(int h=0;h<9;++h) for(int k=0;k<6;++k) unit(col+k*32,matrix(A+2*r*QP+((k/3*8+h/3)*26+k%3*8+h%3)*16,QP,26*16),matrix(W+(h*5+r)*1024,512,128),order<T>(32),r+h>0); bar_after(bell); }   // 6 tiles of 16 rows x 8 places; the lower three begin at row 8
  bar_wait(bell,0); unit_seen(); const int qr=w%4,u=w/4,tx=qr<2?u%3:u<3?u:2,ty=qr<2?u/3:u<3?1:0,y=ty*8+qr*4+t%32/8,x=tx*8+t%8,pl=y*FS+x; float f[32]; tm_read<32>(f,(col+(ty*3+tx)*32)|((U4)(qr*32)<<16)); tm_ready();                // a warp sees 32 rows of an instruction only: so shared out, 18 warps see every place once
  bool bad=false; __syncthreads(); if(w==0){ unit_free(); tm_give(col,256); }
  UNROLL
  for(int g=0;g<4;++g){ float p=0,q=0;
    UNROLL
    for(int k=0;k<8;++k) p+=f[g*8+k],q=__fmaf_rn(f[g*8+k],f[g*8+k],q);
    bad|=!(q<1073741824.f); const U8 z=(U8)__float2ll_rn(q*4294967296.f); I8*const o=sc+(t*4+g)*3; o[0]=__float2ll_rn(p*UP); o[1]=(U4)z; o[2]=(I8)(z>>32); }
  if(bad) atomicAdd(over+s,1); __syncthreads(); I8 z=0; if(t<288){ for(int k=0;k<24;++k) z+=sc[(t/12*24+k)*12+t%12]; sd[t]=z; } __syncthreads(); z=0; if(t<12){ for(int k=0;k<24;++k) z+=sd[k*12+t]; tot[t]=z; } __syncthreads();
  if(t<4){ float r,m; finish(tot+t*3,(I8)8*FP,cv,cm,n.eps1,r,m); rm[t]=make_float2(r,m); } __syncthreads(); float2 v4[4];
  UNROLL
  for(int g=0;g<4;++g) v4[g]=rm[g];
  __syncthreads();
  UNROLL
  for(int k=0;k<32;k+=4){ const float4 g=load4(n.g1+k),b=load4(n.b1+k); const float2 v=v4[k/8]; f[k]=silu(__fmaf_rn(v.x*g.x,f[k]-v.y,b.x)); f[k+1]=silu(__fmaf_rn(v.x*g.y,f[k+1]-v.y,b.y)); f[k+2]=silu(__fmaf_rn(v.x*g.z,f[k+2]-v.y,b.z)); f[k+3]=silu(__fmaf_rn(v.x*g.w,f[k+3]-v.y,b.w)); }
  UNROLL
  for(int h=0;h<9;++h){ float p=0;                                              // what this place gives to each of its 9 neighbours
    UNROLL
    for(int k=0;k<32;k+=4){ const float4 c=load4(n.w2+h*32+k); p=__fmaf_rn(c.x,f[k],p); p=__fmaf_rn(c.y,f[k+1],p); p=__fmaf_rn(c.z,f[k+2],p); p=__fmaf_rn(c.w,f[k+3],p); }
    vv[pl*9+h]=p; }
  __syncthreads(); float p=0;
  UNROLL
  for(int h=0;h<9;++h){ const int Y=y+h/3-1,X=x+h%3-1; if(Y>=0&&Y<FS&&X>=0&&X<FS) p+=vv[(Y*FS+X)*9+h]; }
  p=O[(size_t)sq*FP+pl]+2.5f*tanhf(p+n.b2); L[pl]=n.m*tanhf(p/n.m); __syncthreads();
  { const int r=t/24,c=t%24; float k4[4],l[5];                                   // along the rows first: 24 -> 384. In a place's first half the four points begin one further left
    UNROLL
    for(int k=0;k<5;++k) l[k]=L[r*24+min(max(c-2+k,0),23)];
    UNROLL
    for(int k=0;k<16;++k){ cubic(k4,k<8?.5f+(k+.5f)/16:(k+.5f)/16-.5f); const float*const q=l+k/8; H[r*384+c*16+k]=__fmaf_rn(k4[3],q[3],__fmaf_rn(k4[2],q[2],__fmaf_rn(k4[1],q[1],k4[0]*q[0]))); } }
  __syncthreads();
  for(int j=0;j<8;++j){ const int k=t+j*576,c=k%96*4,r8=k/96,r=r8/2-1+r8%2; float4 l[4];                                                     // then along the columns: 8 rows of 4 places from the same 4 rows
    UNROLL
    for(int h=0;h<4;++h) l[h]=load4(H+min(max(r-1+h,0),23)*384+c);
    UNROLL
    for(int e=0;e<8;++e){ float k4[4]; cubic(k4,r8%2?(e+.5f)/16:.5f+(e+.5f)/16); float o[4]; const float a0[4]={l[0].x,l[0].y,l[0].z,l[0].w},a1[4]={l[1].x,l[1].y,l[1].z,l[1].w},a2[4]={l[2].x,l[2].y,l[2].z,l[2].w},a3[4]={l[3].x,l[3].y,l[3].z,l[3].w};
      UNROLL
      for(int h=0;h<4;++h) o[h]=fminf(fmaxf(__fmaf_rn(k4[3],a3[h],__fmaf_rn(k4[2],a2[h],__fmaf_rn(k4[1],a1[h],k4[0]*a0[h]))),-n.m),n.m);
      *(float4*)(D+((size_t)sq*384+r8*8+e)*384+c)=make_float4(o[0],o[1],o[2],o[3]); } } }
// ---- handle. nets: 1 or 2 (na, nb); F: room for nets x squares x 576 x 72 16-bit numbers, O: nets x squares x 576 32-bit; D: the answer, nets x squares x 384 x 384, 32-bit; over: a counter a square. part: 1 only the first step, 2 only the second, 3 both
extern "C" int tailx(ST q,int half,int part,int nets,int B,const Net*na,const Net*nb,void*F,float*O,float*D,int*over){
  const double n=8.*FD*FP,m=8.*FP; const float cv=(float)(1./4294967296./n/n),cm=(float)(1./65536./n),cv1=(float)(1./4294967296./m/m),cm1=(float)(1./65536./m); int e=0; const Net b=nets>1?*nb:*na;
  if(part&1) e=half?launch(score<HF>,nets*B*9,512,KALL,q,*na,b,B,cv,cm,(uint4*)F,O):launch(score<BF>,nets*B*9,512,KALL,q,*na,b,B,cv,cm,(uint4*)F,O); if(e||!(part&2)) return e;
  return half?launch(shift<HF>,nets*B,576,QALL,q,*na,b,B,cv1,cm1,(const uint4*)F,O,D,over):launch(shift<BF>,nets*B,576,QALL,q,*na,b,B,cv1,cm1,(const uint4*)F,O,D,over); }
