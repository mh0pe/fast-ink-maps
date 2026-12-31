// The bottom's blocks of the volumetric part (24x24 places, 384 channels) on Ampere cards: the library multiplies the two matrices (1x1 convolutions, channels side by side), and everything between lies in three short steps instead of twelve:
//   dwn: 7x7 convolution channel by channel, group averages, scaled | curve: shift and GELU of the 1152 numbers | back: shift, scale, what went in added
#include "base.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
#define SHM char*const shm=emu_shm
static int units(){ return 3; }
static inline long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; return (long long)rint((double)x); }
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(bytes&&cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
#define SHM extern __shared__ __align__(128) char shm[]
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
#endif
DEV float4 load4(const float*p){ return *(const float4*)p; }
DEV void put8(float*v,float4 a,float4 b){ v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w; }
template<class T> DEV void open8(float*v,uint4 a){ v[0]=lo<T>(a.x); v[1]=hi<T>(a.x); v[2]=lo<T>(a.y); v[3]=hi<T>(a.y); v[4]=lo<T>(a.z); v[5]=hi<T>(a.z); v[6]=lo<T>(a.w); v[7]=hi<T>(a.w); }
template<class T> DEV uint4 shut8(const float*v){ return make_uint4(pack<T>(v[0],v[1]),pack<T>(v[2],v[3]),pack<T>(v[4],v[5]),pack<T>(v[6],v[7])); }
// GELU: x>0 ? x*(1-e) : x*e with e = erfc(|x|/sqrt 2)/2 = 2^-Q(|x|). Q: 7th degree, fitted on 0..6 to 3 parts in a million of e; a 16-bit answer needs 1 in 512
DEV float gelu(float x){ const float a=fabsf(x); float q=1.834839736e-6f; q=__fmaf_rn(q,a,-6.159883924e-5f); q=__fmaf_rn(q,a,9.305289131e-4f); q=__fmaf_rn(q,a,-8.507905528e-3f); q=__fmaf_rn(q,a,5.396009609e-2f); q=__fmaf_rn(q,a,.4584643841f); q=__fmaf_rn(q,a,1.151251078f); q=__fmaf_rn(q,a,.9999952912f); return __fmaf_rn(-a,two(-q),fmaxf(x,0.f)); }
static const int WC=384,WM=1152,WS=24,WP=WS*WS,WG=24,WT=432;                    // channels, channels between, side, places, channels a group, threads of the first step: 24 channels x 6 strips of 4 rows x 3 of 8 columns
// ---- 7x7 convolution, each channel by itself (its shift db added), then its group's averages: one block does a whole group of a picture, so nothing has to be handed over. Unrounded until the averaged numbers are written. IN: what comes in is 0: 16-bit, 1: 32-bit numbers, channels side by side
struct Room{ float xs[WG][WS+6][32],ys[WG][WP]; I8 sc[WT][3],sd[24][3],tot[3]; float rm[2]; };
template<class T,bool IN> __global__ void __launch_bounds__(WT,1) dwn(int items,float cv,float cm,float eps,const uint4*__restrict__ X,const float*__restrict__ W,const float*__restrict__ db,const float*__restrict__ g,const float*__restrict__ b,uint4*__restrict__ Z,int*over){
  SHM; Room&R=*(Room*)shm; auto&xs=R.xs; auto&ys=R.ys; auto&sc=R.sc; auto&sd=R.sd; auto&tot=R.tot; auto&rm=R.rm; const int t=threadIdx.x,i0=(int)((I8)blockIdx.x*items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*items/gridDim.x),ch=t/18,y0=t%18/3*4,x0=t%3*8;
  for(int k=t;k<WG*(WS+6)*8;k+=WT) ((float4*)xs)[k]=make_float4(0,0,0,0);                                          // the border stays zero
  for(int it=i0;it<i1;++it){ const int s=it/(WC/WG),gr=it%(WC/WG); const size_t at=(size_t)s*WP; static const int Q=IN?6:3;
    __syncthreads();
    UNROLL
    for(int j=0;j<WP*Q/WT;++j){ const int k=t+j*WT,p=k/Q,q=k%Q,y=p/WS+3,x=p%WS+4; if(IN){ const float4 v=((const float4*)X)[(at+p)*(WC/4)+gr*6+q]; float(*o)[WS+6][32]=xs+q*4; o[0][y][x]=v.x; o[1][y][x]=v.y; o[2][y][x]=v.z; o[3][y][x]=v.w; }
      else{ float v[8]; open8<T>(v,X[(at+p)*(WC/8)+gr*3+q]); float(*o)[WS+6][32]=xs+q*8;
        UNROLL
        for(int e=0;e<8;++e) o[e][y][x]=v[e]; } }
    float w[7][8],a[4][8]; const float sh=db[gr*WG+ch];
    UNROLL
    for(int r=0;r<7;++r){ const float*const p=W+((gr*WG+ch)*7+r)*8; put8(w[r],load4(p),load4(p+4)); }
    UNROLL
    for(int r=0;r<4;++r)
      UNROLL
      for(int o=0;o<8;++o) a[r][o]=sh;
    __syncthreads();
    UNROLL
    for(int r=0;r<10;++r){ const float*const p=&xs[ch][y0+r][x0]; float v[16]; put8(v,load4(p),load4(p+4)); put8(v+8,load4(p+8),load4(p+12));               // row y0+r of what comes in goes to the rows y0..y0+3 it is seen from
      UNROLL
      for(int y=0;y<4;++y) if(r>=y&&r-y<7)
        UNROLL
        for(int n=0;n<7;++n)
          UNROLL
          for(int o=0;o<8;++o) a[y][o]=__fmaf_rn(w[r-y][n],v[o+n+1],a[y][o]); }
    I8 m=0,l=0,h=0; bool bad=false;
    UNROLL
    for(int y=0;y<4;++y){ float4*const o4=(float4*)&ys[ch][(y0+y)*WS+x0]; const float*const c=a[y]; o4[0]=make_float4(c[0],c[1],c[2],c[3]); o4[1]=make_float4(c[4],c[5],c[6],c[7]); float u=0,q=0;                       // a chunk: 8 numbers in a row, added in 32 bits, then whole numbers
      UNROLL
      for(int o=0;o<8;++o) u+=c[o],q=__fmaf_rn(c[o],c[o],q);
      bad|=!(q<1073741824.f); m+=__float2ll_rn(u*UP); const U8 z=(U8)__float2ll_rn(q*4294967296.f); l+=(U4)z; h+=(I8)(z>>32); }
    sc[t][0]=m; sc[t][1]=l; sc[t][2]=h; if(bad) atomicAdd(over+s,1); __syncthreads();
    I8 z=0; if(t<72){ for(int i=t/3;i<WT;i+=24) z+=sc[i][t%3]; sd[t/3][t%3]=z; } __syncthreads(); z=0; if(t<3){ for(int i=0;i<24;++i) z+=sd[i][t]; tot[t]=z; }                     // (barriers stand where all threads of a warp come by)
    __syncthreads(); if(t==0){ float r,mean; finish(tot,(I8)WG*WP,cv,cm,eps,r,mean); rm[0]=r; rm[1]=mean; } __syncthreads(); const float r=rm[0],mean=rm[1];
    UNROLL
    for(int j=0;j<WP*3/WT;++j){ const int k=t+j*WT,p=k%WP,c=k/WP*8; float g8[8],b8[8],v[8]; put8(g8,load4(g+gr*WG+c),load4(g+gr*WG+c+4)); put8(b8,load4(b+gr*WG+c),load4(b+gr*WG+c+4));
      UNROLL
      for(int e=0;e<8;++e) v[e]=__fmaf_rn(r*g8[e],ys[c+e][p]-mean,b8[e]);
      Z[(at+p)*(WC/8)+gr*3+c/8]=shut8<T>(v); } } }
// ---- the 1152 numbers of a place: shift, GELU, back in the same place. A thread takes pieces of eight
template<class T> __global__ void __launch_bounds__(256,1) curve(I8 n,const float*__restrict__ b,uint4*__restrict__ X){ const I8 k=(I8)blockIdx.x*256+threadIdx.x; if(k>=n) return; const int c=(int)(k%(WM/8))*8; float v[8],s[8]; open8<T>(v,X[k]); put8(s,load4(b+c),load4(b+c+4));
  UNROLL
  for(int e=0;e<8;++e) v[e]=gelu(v[e]+s[e]);
  X[k]=shut8<T>(v); }
// ---- the answer: what went in (IN: 32-bit) + scale * (numbers + shift); OUT: written in 32 bits
template<class T,bool IN,bool OUT> __global__ void __launch_bounds__(256,1) back(I8 n,const float*__restrict__ b,const float*__restrict__ gam,const uint4*__restrict__ U,const void*__restrict__ X,void*__restrict__ Y){ const I8 k=(I8)blockIdx.x*256+threadIdx.x; if(k>=n) return; const int c=(int)(k%(WC/8))*8; float v[8],s[8],g[8],x[8]; open8<T>(v,U[k]); put8(s,load4(b+c),load4(b+c+4)); put8(g,load4(gam+c),load4(gam+c+4));
  if(IN) put8(x,((const float4*)X)[2*k],((const float4*)X)[2*k+1]); else open8<T>(x,((const uint4*)X)[k]);
  UNROLL
  for(int e=0;e<8;++e) x[e]=__fmaf_rn(g[e],v[e]+s[e],x[e]);
  if(OUT){ ((float4*)Y)[2*k]=make_float4(x[0],x[1],x[2],x[3]); ((float4*)Y)[2*k+1]=make_float4(x[4],x[5],x[6],x[7]); } else ((uint4*)Y)[k]=shut8<T>(x); }
static int parts(I8 n,int k){ return (int)((n+k-1)/k); }
// ---- handles. B pictures of 24x24 places, channels side by side. X, Y of the first and the last block 16-bit, otherwise 32-bit
extern "C" int dwnx(ST q,int half,int B,int first,float eps,const void*X,const float*W,const float*db,const float*g,const float*b,void*Z,int*over){ const double n=(double)WG*WP; const float cv=(float)(1./4294967296./n/n),cm=(float)(1./65536./n); const int items=B*(WC/WG);
#define DWN(T,I) launch(dwn<T,I>,units()<items?units():items,WT,sizeof(Room),q,items,cv,cm,eps,(const uint4*)X,W,db,g,b,(uint4*)Z,over)
  return half?(first?DWN(HF,false):DWN(HF,true)):(first?DWN(BF,false):DWN(BF,true)); }
extern "C" int curvex(ST q,int half,int B,const float*b,void*X){ const I8 n=(I8)B*WP*(WM/8); return half?launch(curve<HF>,parts(n,256),256,0,q,n,b,(uint4*)X):launch(curve<BF>,parts(n,256),256,0,q,n,b,(uint4*)X); }
extern "C" int backx(ST q,int half,int B,int first,int last,const float*b,const float*gam,const void*U,const void*X,void*Y){ const I8 n=(I8)B*WP*(WC/8);
#define BACK(T,I,O) launch(back<T,I,O>,parts(n,256),256,0,q,n,b,gam,(const uint4*)U,X,Y)
  return half?(first?(last?BACK(HF,false,false):BACK(HF,false,true)):(last?BACK(HF,true,false):BACK(HF,true,true))):(first?(last?BACK(BF,false,false):BACK(BF,false,true)):(last?BACK(BF,true,false):BACK(BF,true,true))); }
