// The start of a focus net's middle, for Ampere cards (A100: sm_80): average and bend (SiLU) the 64 channels of the last step down, then the 1x1x1 convolution 72 -> 64. Its last 8 inputs say how deep a layer lies; they are the same everywhere in a layer, so what they give is worked out once and added.
// A block goes through pieces of 64 places: a thread bends 8 channels of one place, a warp then multiplies 16 places for 16 answers. The weights stay in registers.
#include "ampere_m.h"
#ifdef EMU
template<class T> DEV U4 pair(float a,float b){ return pack<T>(a,b); }
#else
template<class T> DEV U4 pair(float a,float b); template<> DEVX U4 pair<HF>(float a,float b){ U4 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; } template<> DEVX U4 pair<BF>(float a,float b){ U4 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; }
#endif
struct Pos{ int HW,D,B,items; };
template<class T> __global__ void __launch_bounds__(512,1) pos(Pos l,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const U4*__restrict__ V,const float*__restrict__ add,uint4*__restrict__ Y){
  SHM(shm) static const float A2=-1.44269504f; const int t=threadIdx.x,w=t/32,i=t%32,g=i&3,r=i>>2,c8=t&7,pl=t>>3,wm=w&3,wn=w>>2; const U4 S0=where(shm); float2*const ab=(float2*)(shm+8192); const bool u1=i&1,u2=i&2;
  int k=(int)((I8)blockIdx.x*l.items/gridDim.x); const int end=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x),per=l.HW*l.D/64; if(k>=end) return; int sq=-1;
  U4 wt[4][2][2]; UNROLL                                                        // [16 inputs][8 answers]: answer r, inputs 2g, 2g+1 and 8 further
  for(int e=0;e<8;++e){ const U4*const f=V+(size_t)((e>>1)*8+wn*2+(e&1))*64+r*8+g; wt[e>>1][e&1][0]=f[0]; wt[e>>1][e&1][1]=f[4]; }
  float ka[8],kb[8]; uint4 v=X[(size_t)k*512+t];
  while(k<end){ const int s=k/per; if(s!=sq){ sq=s; if(t<64){ float a,m; finish(Px+((size_t)s*o.G+t/(64/o.G))*3,o.N,o.cv,o.cm,o.eps,a,m); const float u=a*o.g[t]; ab[t]=make_float2(A2*u,A2*__fmaf_rn(u,-m,o.b[t])); } __syncthreads(); UNROLL
      for(int e=0;e<8;++e){ const float2 q=ab[c8*8+e]; ka[e]=q.x; kb[e]=q.y; } }
    const U4 x[4]={v.x,v.y,v.z,v.w}; float y[8]; const int at=k; if(++k<end) v=X[(size_t)k*512+t]; UNROLL                                     // the next piece's numbers are on their way meanwhile
    for(int e=0;e<8;++e) y[e]=__fmaf_rn(ka[e],e&1?hi<T>(x[e/2]):lo<T>(x[e/2]),kb[e]); UNROLL
    for(int e=0;e<8;++e) y[e]*=over1(__fmaf_rn(A2,two(y[e]),A2));
    sh_put(S0+(U4)(c8*64+pl)*16,make_uint4(pair<T>(y[0],y[1]),pair<T>(y[2],y[3]),pair<T>(y[4],y[5]),pair<T>(y[6],y[7]))); __syncthreads();
    float c[2][4]; UNROLL
    for(int e=0;e<8;++e) c[e>>2][e&3]=0; UNROLL
    for(int e=0;e<4;++e){ U4 a[4]; grid4(a,S0+(U4)((2*e+(i>>4))*64+wm*16+(i&15))*16); mma<T>(c[0],a,wt[e][0]); mma<T>(c[1],a,wt[e][1]); }
    const float2*const q=(const float2*)(add+(at-s*per)/(l.HW/64)*64+wn*16+2*g),q0=q[0],q1=q[4]; U4 d[4]; UNROLL
    for(int e=0;e<4;++e) d[e]=pair<T>(c[e&1][(e>>1)*2]+(e&1?q1:q0).x,c[e&1][(e>>1)*2+1]+(e&1?q1:q0).y);
    swap4(d,u1,u2); Y[((size_t)at*64+wm*16+r+(g>>1)*8)*8+wn*2+(g&1)]=make_uint4(d[0],d[1],d[2],d[3]);
    __syncthreads(); } }
// X, Y: (B, D, HW places, 64) 16-bit; Px: averages of X (Ga groups); V, add: weights() in pos80.py. HW a multiple of 64. Without stream and X: the number of the weights' layout
extern "C" int posx(ST q,int half,int B,int D,int HW,int Ga,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,const float*add,void*Y){ if(!q&&!X) return 80; if(HW%64||64%Ga) return -1; const Pos l={HW,D,B,B*(HW*D/64)}; const Norm o=norm_(Ga,(I8)D*HW,64,eps,g,b);
  return launch(half?pos<HF>:pos<BF>,min(units(),l.items),512,8192+64*8,q,l,o,(const uint4*)X,Px,(const U4*)V,add,(uint4*)Y); }
