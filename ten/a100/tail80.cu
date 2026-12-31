// The end of a focus net (24x24 places, 21 layers of 64 channels), for Ampere cards (A100: sm_80): from the last 3D convolution to "how far every place's sheet lies from the middle", in two launches instead of some forty steps. Same call and same weights as focus.cu (tail() in focus.py).
//   score: normalise, add what is still to be added, bend; how likely each of 13 layers is (64 -> 1 over 3x3x3 places), softmax, the layers' weighted sums. One block for 8x8 places of a square
//   shift: 65 -> 32 -> 1 over 3x3 places with averages between, tanh, sixteen times as large (bicubic). One block a square, so the averages never leave it
#include "ampere_m.h"
#ifdef EMU
template<class T> DEV U4 pair(float a,float b){ return pack<T>(a,b); }
#else
template<class T> DEV U4 pair(float a,float b); template<> DEVX U4 pair<HF>(float a,float b){ U4 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; } template<> DEVX U4 pair<BF>(float a,float b){ U4 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; }
#endif
DEV float4 load4(const float*p){ return *(const float4*)p; }
DEV void put8(float*v,float4 a,float4 b){ v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w; }
template<class T> DEV uint4 shut8(const float*v){ return make_uint4(pair<T>(v[0],v[1]),pair<T>(v[2],v[3]),pair<T>(v[4],v[5]),pair<T>(v[6],v[7])); }
static const int FS=24,FP=FS*FS,FD=21,FC=64,FN=13,FZ=4;                       // side, places, layers, channels; the FN layers from FZ on are looked at
// y: the last convolution's answer, r: what is added before the bend (both squares x layers x places x channels, 16-bit); P: averages of y (8 groups); g, b, eps: their scale and shift. dl, dlb, sg: 64 -> 1 over 3x3x3, its shift, width of the prior;
// w1, g1, b1, eps1: 65 -> 32 over 3x3 and its averages (4 groups); w2, b2: 32 -> 1; m: the farthest shift. How weights lie: tail() in focus.py
struct Net{ const void*y,*r; const I8*P; const float*g,*b; const void*dl,*w1; const float*g1,*b1,*w2; float eps,eps1,dlb,sg,b2,m; };
static const int LA=5,KN=LA*8*1600,KT=LA*100*112,KU=FN*3*64*4,KW=4096,KP=(FN+1)*64*4,KALL=KN+KT+KU+KW+KP+8*8;          // up to LA layers at a time: numbers, what each place gives, sums, weights, likelihoods
DEV int rim(int h){ if(h<20) return h<10?h:80+h; h-=20; return (h/2+1)*10+(h&1)*9; }          // the 36 places around 8x8, in lines of ten
template<class T> __global__ void __launch_bounds__(512,1) score(Net na,Net nb,int B,float cv,float cm,uint4*__restrict__ F,float*__restrict__ O){
  SHM(shm) const int t=threadIdx.x,w=t/32,l32=t%32,i=blockIdx.x,sq=i/9,s=sq%B,c8=t%8,ty=i%9/3*8,tx=i%3*8,pl=t/8,qin=(pl/8+1)*10+pl%8+1; const Net&n=sq<B?na:nb; const U4 N0=where(shm),W0=N0+KN+KT+KU; float*const tt=(float*)(shm+KN),*const uu=(float*)(shm+KN+KT),*const pp=(float*)(shm+KN+KT+KU+KW); float2*const sh=(float2*)(pp+(FN+1)*64);
  if(t<8){ float r,m; finish(n.P+((size_t)s*8+t)*3,(I8)8*FD*FP,cv,cm,n.eps,r,m); sh[t]=make_float2(r,m); }
  if(t>=256) sh_put(W0+(U4)(t-256)*16,((const uint4*)n.dl)[t-256]); __syncthreads();
  static const float A2=-1.44269504f;                                           // -1 / ln 2: with everything multiplied by it e^-y is 2^y', and the bent number y' / (A2 (1 + 2^y'))
  float a[8],e[8]; { const float2 rm=sh[c8]; put8(a,load4(n.g+c8*8),load4(n.g+c8*8+4)); put8(e,load4(n.b+c8*8),load4(n.b+c8*8+4)); UNROLL
    for(int k=0;k<8;++k){ const float u=a[k]*rm.x; a[k]=A2*u; e[k]=A2*__fmaf_rn(-u,rm.y,e[k]); } }
  const size_t base=(size_t)(s*FD+FZ)*FP*8+c8; U4 x[FN][4];
  // a piece: 8 channels of place q (of ten times ten) in layer z, normalised, added, bent, rounded once
  auto bent=[&](int z,int Y,int X,U4*d){ const size_t at=base+(size_t)((z*FP+Y*FS+X)*8); const uint4 y4=((const uint4*)n.y)[at],r4=((const uint4*)n.r)[at]; const U4 y[4]={y4.x,y4.y,y4.z,y4.w},r[4]={r4.x,r4.y,r4.z,r4.w}; float u[8]; UNROLL
    for(int k=0;k<8;++k) u[k]=__fmaf_rn(A2,k&1?hi<T>(r[k/2]):lo<T>(r[k/2]),__fmaf_rn(a[k],k&1?hi<T>(y[k/2]):lo<T>(y[k/2]),e[k])); UNROLL
    for(int k=0;k<8;++k) u[k]*=over1(__fmaf_rn(A2,two(u[k]),A2)); UNROLL
    for(int k=0;k<4;++k) d[k]=pair<T>(u[2*k],u[2*k+1]); };
  auto part=[&](auto z0_,auto nz_){ static const int z0=decltype(z0_)::v,nz=decltype(nz_)::v; UNROLL
    for(int j=0;j<nz;++j){ U4*const d=x[z0+j]; bent(z0+j,ty+pl/8,tx+pl%8,d); sh_put(N0+(U4)((j*8+c8)*100+qin)*16,make_uint4(d[0],d[1],d[2],d[3])); }
    for(int h=t;h<nz*288;h+=512){ const int j=h/288,q=rim(h%288/8),Y=ty-1+q/10,X=tx-1+q%10; U4 d[4]={0,0,0,0}; if((unsigned)Y<(unsigned)FS&&(unsigned)X<(unsigned)FS) bent(z0+j,Y,X,d); sh_put(N0+(U4)((j*8+c8)*100+q)*16,make_uint4(d[0],d[1],d[2],d[3])); }
    __syncthreads();
    // at every place 64 -> 27: what it gives to each of its 27 neighbours' sums. A warp takes 16 places of a layer; lines 100 to 111 are nobody's
    for(int k=w;k<nz*7;k+=16){ const int j=k/7,q0=k%7*16; float c[4][4]; UNROLL
      for(int v=0;v<16;++v) c[v/4][v%4]=0; UNROLL
      for(int r=0;r<4;++r){ U4 A[4],W[2][4]; grid4(A,N0+(U4)((j*8+2*r+(l32>>4))*100+q0+(l32&15))*16); UNROLL
        for(int v=0;v<2;++v) grid4(W[v],W0+(U4)((r*2+(l32>>3&1))*32+v*16+(l32>>4)*8+(l32&7))*16); UNROLL
        for(int v=0;v<4;++v) mma<T>(c[v],A,W[v/2]+(v&1)*2); }
      UNROLL
      for(int f=0;f<2;++f){ const int q=q0+l32/4+f*8; if(q<100) UNROLL
          for(int v=0;v<4;++v) if(v<3||l32%4<2) *(float2*)(tt+(j*100+q)*28+v*8+l32%4*2)=make_float2(c[v][2*f],c[v][2*f+1]); } }
    __syncthreads();
    for(int k=t;k<nz*192;k+=512){ const int j=k/192,d=k%192/64,p=k%64; float u=0; UNROLL
      for(int h=0;h<9;++h) u+=tt[(j*100+(p/8+h/3)*10+p%8+h%3)*28+d*9+h]; uu[((z0+j)*3+d)*64+p]=u; }
    __syncthreads(); };
  part(Int<0>(),Int<5>()); part(Int<5>(),Int<4>()); part(Int<9>(),Int<4>());
  // how likely each layer is, and the layers' sums weighted with it
  if(t<64){ float l[FN],m=-1e30f,u=0,o=0; const float sg=over1(n.sg); UNROLL
    for(int z=0;z<FN;++z){ float v=uu[(z*3+1)*64+t]; if(z>0) v+=uu[((z-1)*3)*64+t]; if(z<FN-1) v+=uu[((z+1)*3+2)*64+t]; const float d=(float)(z-FN/2)*sg; l[z]=v+n.dlb-.5f*d*d; m=fmaxf(m,l[z]); }
    UNROLL
    for(int z=0;z<FN;++z) l[z]=two((l[z]-m)*1.44269504f),u+=l[z];
    const float c=1.f/u; UNROLL
    for(int z=0;z<FN;++z){ l[z]*=c; pp[z*64+t]=l[z]; o=__fmaf_rn(l[z],(float)(z-FN/2),o); }
    pp[FN*64+t]=o; const size_t at=(size_t)sq*FP+(ty+t/8)*FS+tx+t%8; O[at]=o; const float v[8]={o,0,0,0,0,0,0,0}; F[at*9+8]=shut8<T>(v); }
  __syncthreads(); float v[8]={0,0,0,0,0,0,0,0}; UNROLL
  for(int z=0;z<FN;++z){ const float c=pp[z*64+pl]; UNROLL
    for(int h=0;h<8;++h) v[h]=__fmaf_rn(h&1?hi<T>(x[z][h/2]):lo<T>(x[z][h/2]),c,v[h]); }
  F[((size_t)sq*FP+(ty+pl/8)*FS+tx+pl%8)*9+c8]=shut8<T>(v); }
// ---- one block a square: 576 threads, one a place
static const int QP=26*26*16,QN=10*QP,QW=45*1024,QS=65536,QV=576*9*4,QL=576*4,QH=24*384*4,QALL=QN+QW; static_assert(QS+QV+QL+QH<=QALL&&576*12*8+24*12*8+12*8+4*8<=QS,"what comes after the multiplication lies where its numbers lay");
// what the cubic through 4 points gives at a fraction t (a = -3/4, as torch does it; t is a whole number of 32nds, so all this is exact)
DEV void cubic(float*k,float t){ const float A=-.75f,u=1.f-t,x=t+1.f,y=u+1.f; k[0]=((A*x-5.f*A)*x+8.f*A)*x-4.f*A; k[1]=((A+2.f)*t-(A+3.f))*t*t+1.f; k[2]=((A+2.f)*u-(A+3.f))*u*u+1.f; k[3]=((A*y-5.f*A)*y+8.f*A)*y-4.f*A; }
template<class T> __global__ void __launch_bounds__(576,1) shift(Net na,Net nb,int B,float cv,float cm,const uint4*__restrict__ F,const float*__restrict__ O,float*__restrict__ D,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,l32=t%32,sq=blockIdx.x,s=sq%B; const Net&n=sq<B?na:nb; const U4 A0=where(shm),W0=A0+QN; float*const vv=(float*)(shm+QS),*const L=vv+576*9,*const H=L+576; I8*const sc=(I8*)shm,*const sd=sc+576*12,*const tot=sd+24*12; float2*const rm=(float2*)(tot+12);
  for(int k=t;k<6760;k+=576){ const int c=k%10,q=k/10,Y=q/26-1,X=q%26-1; uint4 v=make_uint4(0,0,0,0); if(c<9&&Y>=0&&Y<FS&&X>=0&&X<FS) v=F[((size_t)sq*FP+Y*FS+X)*9+c]; sh_put(A0+(U4)(c*QP+q*16),v); }
  UNROLL
  for(int j=0;j<5;++j) sh_put(W0+(U4)(t+j*576)*16,((const uint4*)n.w1)[t+j*576]); __syncthreads();
  // a warp has two pieces of 2 lines x 8 places and all 32 answers
  float c[2][4][4],f[32]; UNROLL
  for(int v=0;v<32;++v) c[v/16][v/4%4][v%4]=0;
  { const U4 mine=A0+(U4)((l32>>4)*QP+((l32>>3&1)*26+(l32&7))*16),wmine=W0+(U4)((l32>>3&1)*512+((l32>>4)*8+(l32&7))*16); U4 at[2]; UNROLL
    for(int k=0;k<2;++k){ const int e=2*w+k; at[k]=mine+(U4)((e/3*2*26+e%3*8)*16); }
    for(int h=0;h<9;++h){ const U4 o=(U4)((h/3*26+h%3)*16); UNROLL
      for(int r=0;r<5;++r){ U4 a[2][4],b[2][4]; UNROLL
        for(int k=0;k<2;++k){ grid4(a[k],at[k]+o+(U4)(2*r*QP)); grid4(b[k],wmine+(U4)((h*5+r)*1024+k*256)); }
        UNROLL
        for(int k=0;k<2;++k) UNROLL
          for(int v=0;v<4;++v) mma<T>(c[k][v],a[k],b[v/2]+(v&1)*2); } } }
  // four lanes hold four places, a quarter of the answers of each: they swap, then every thread has one place
  const int g4=l32&3,e4=2*w+(g4>>1),y=e4/3*2+(g4&1),x=e4%3*8+(l32>>2),pl=y*FS+x; UNROLL
  for(int v=0;v<4;++v) UNROLL
    for(int j=0;j<2;++j){ U4 d[4]; UNROLL
      for(int k=0;k<4;++k) d[k]=__float_as_uint(c[k>>1][v][(k&1)*2+j]); swap4(d,g4&1,g4&2); UNROLL
      for(int k=0;k<4;++k) f[v*8+2*k+j]=__uint_as_float(d[k]); }
  bool bad=false; __syncthreads(); UNROLL
  for(int g=0;g<4;++g){ float p=0,q=0; UNROLL
    for(int k=0;k<8;++k) p+=f[g*8+k],q=__fmaf_rn(f[g*8+k],f[g*8+k],q);
    bad|=!(q<1073741824.f); const U8 z=(U8)__float2ll_rn(q*4294967296.f); I8*const o=sc+(t*4+g)*3; o[0]=__float2ll_rn(p*UP); o[1]=(U4)z; o[2]=(I8)(z>>32); }
  if(bad) atomicAdd(over+s,1); __syncthreads(); I8 z=0; if(t<288){ for(int k=0;k<24;++k) z+=sc[(t/12*24+k)*12+t%12]; sd[t]=z; } __syncthreads(); z=0; if(t<12){ for(int k=0;k<24;++k) z+=sd[k*12+t]; tot[t]=z; } __syncthreads();
  if(t<4){ float r,m; finish(tot+t*3,(I8)8*FP,cv,cm,n.eps1,r,m); rm[t]=make_float2(r,m); } __syncthreads(); float2 v4[4]; UNROLL
  for(int g=0;g<4;++g) v4[g]=rm[g];
  UNROLL
  for(int k=0;k<32;k+=4){ const float4 g=load4(n.g1+k),b=load4(n.b1+k); const float2 v=v4[k/8]; f[k]=silu(__fmaf_rn(v.x*g.x,f[k]-v.y,b.x)); f[k+1]=silu(__fmaf_rn(v.x*g.y,f[k+1]-v.y,b.y)); f[k+2]=silu(__fmaf_rn(v.x*g.z,f[k+2]-v.y,b.z)); f[k+3]=silu(__fmaf_rn(v.x*g.w,f[k+3]-v.y,b.w)); }
  __syncthreads(); UNROLL                                                       // rm lies where nobody writes any more, but the numbers' place is used again from here on
  for(int h=0;h<9;++h){ float p=0; UNROLL                                       // what this place gives to each of its 9 neighbours
    for(int k=0;k<32;k+=4){ const float4 c=load4(n.w2+h*32+k); p=__fmaf_rn(c.x,f[k],p); p=__fmaf_rn(c.y,f[k+1],p); p=__fmaf_rn(c.z,f[k+2],p); p=__fmaf_rn(c.w,f[k+3],p); }
    vv[pl*9+h]=p; }
  __syncthreads(); float p=0; UNROLL
  for(int h=0;h<9;++h){ const int Y=y+h/3-1,X=x+h%3-1; if(Y>=0&&Y<FS&&X>=0&&X<FS) p+=vv[(Y*FS+X)*9+h]; }
  p=O[(size_t)sq*FP+pl]+2.5f*tanhf(p+n.b2); L[pl]=n.m*tanhf(p/n.m); __syncthreads();
  { const int r=t/24,c=t%24; float k4[4],l[5]; UNROLL                           // along the rows first: 24 -> 384. In a place's first half the four points begin one further left
    for(int k=0;k<5;++k) l[k]=L[r*24+min(max(c-2+k,0),23)];
    UNROLL
    for(int k=0;k<16;++k){ cubic(k4,k<8?.5f+(k+.5f)/16:(k+.5f)/16-.5f); const float*const q=l+k/8; H[r*384+c*16+k]=__fmaf_rn(k4[3],q[3],__fmaf_rn(k4[2],q[2],__fmaf_rn(k4[1],q[1],k4[0]*q[0]))); } }
  __syncthreads();
  for(int j=0;j<8;++j){ const int k=t+j*576,c=k%96*4,r8=k/96,r=r8/2-1+r8%2; float4 l[4]; UNROLL                                               // then along the columns: 8 rows of 4 places from the same 4 rows
    for(int h=0;h<4;++h) l[h]=load4(H+min(max(r-1+h,0),23)*384+c);
    UNROLL
    for(int e=0;e<8;++e){ float k4[4]; cubic(k4,r8%2?(e+.5f)/16:.5f+(e+.5f)/16); float o[4]; const float a0[4]={l[0].x,l[0].y,l[0].z,l[0].w},a1[4]={l[1].x,l[1].y,l[1].z,l[1].w},a2[4]={l[2].x,l[2].y,l[2].z,l[2].w},a3[4]={l[3].x,l[3].y,l[3].z,l[3].w}; UNROLL
      for(int h=0;h<4;++h) o[h]=fminf(fmaxf(__fmaf_rn(k4[3],a3[h],__fmaf_rn(k4[2],a2[h],__fmaf_rn(k4[1],a1[h],k4[0]*a0[h]))),-n.m),n.m);
      *(float4*)(D+((size_t)sq*384+r8*8+e)*384+c)=make_float4(o[0],o[1],o[2],o[3]); } } }
// ---- handle. nets: 1 or 2 (na, nb); F: room for nets x squares x 576 x 72 16-bit numbers, O: nets x squares x 576 32-bit; D: the answer, nets x squares x 384 x 384, 32-bit; over: a counter a square. part: 1 only the first step, 2 only the second, 3 both
extern "C" int tailx(ST q,int half,int part,int nets,int B,const Net*na,const Net*nb,void*F,float*O,float*D,int*over){
  const double n=8.*FD*FP,m=8.*FP; const float cv=(float)(1./4294967296./n/n),cm=(float)(1./65536./n),cv1=(float)(1./4294967296./m/m),cm1=(float)(1./65536./m); int e=0; const Net b=nets>1?*nb:*na;
  if(part&1) e=half?launch(score<HF>,nets*B*9,512,KALL,q,*na,b,B,cv,cm,(uint4*)F,O):launch(score<BF>,nets*B*9,512,KALL,q,*na,b,B,cv,cm,(uint4*)F,O); if(e||!(part&2)) return e;
  return half?launch(shift<HF>,nets*B,576,QALL,q,*na,b,B,cv1,cm1,(const uint4*)F,O,D,over):launch(shift<BF>,nets*B,576,QALL,q,*na,b,B,cv1,cm1,(const uint4*)F,O,D,over); }
