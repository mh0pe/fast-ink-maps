// Small grids (24x24 places and less), for Blackwell cards: many short steps joined into few, so that hardly anything is started, written out and read again for so little work.
//   dwn, mlp: one block of the volumetric part's bottom: 7x7 convolution channel by channel, group averages | 384 -> 1152, GELU, 1152 -> 384, scaled and added to what went in.
#include "base.h"
#include "unit.h"
#include "again.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static int units(){ return 3; }
static inline long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; return (long long)rint((double)x); }
#define SHM char*const shm=emu_shm
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(bytes&&cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
#define SHM extern __shared__ __align__(128) char shm[]
#endif
// for measuring (compiled with -DTELL): when the blocks of a launch begin and end
#ifdef TELL
__device__ unsigned long long marks[64][4]; static int slot_=0; extern "C" void marksx(unsigned long long*o){ cudaMemcpyFromSymbol(o,marks,sizeof marks); static const unsigned long long z[64][4]={}; cudaMemcpyToSymbol(marks,z,sizeof marks); slot_=0; }
DEV U8 now_(){ U8 v; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v)); return v; }
#define BEGIN_ const U8 in_=threadIdx.x==0?now_():0;
#define END_ if(threadIdx.x==0){ const U8 o_=now_(); atomicMax(&marks[slot][0],~in_); atomicMax(&marks[slot][1],o_); atomicAdd(&marks[slot][2],o_-in_); atomicAdd(&marks[slot][3],1ull); }
#define SLOT (slot_++&63)
#else
#define BEGIN_
#define END_
#define SLOT 0
#endif
DEV float4 load4(const float*p){ return *(const float4*)p; }
DEV void put8(float*v,float4 a,float4 b){ v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w; }
template<class T> DEV void open8(float*v,uint4 a){ v[0]=lo<T>(a.x); v[1]=hi<T>(a.x); v[2]=lo<T>(a.y); v[3]=hi<T>(a.y); v[4]=lo<T>(a.z); v[5]=hi<T>(a.z); v[6]=lo<T>(a.w); v[7]=hi<T>(a.w); }
template<class T> DEV uint4 shut8(const float*v){ return make_uint4(pack<T>(v[0],v[1]),pack<T>(v[2],v[3]),pack<T>(v[4],v[5]),pack<T>(v[6],v[7])); }
// GELU: x>0 ? x*(1-e) : x*e with e = erfc(|x|/sqrt 2)/2 = 2^-Q(|x|). Q: 7th degree, fitted on 0..6 to 3 parts in a million of e; a 16-bit answer needs 1 in 512
DEV float gelu(float x){ const float a=fabsf(x); float q=1.834839736e-6f; q=__fmaf_rn(q,a,-6.159883924e-5f); q=__fmaf_rn(q,a,9.305289131e-4f); q=__fmaf_rn(q,a,-8.507905528e-3f); q=__fmaf_rn(q,a,5.396009609e-2f); q=__fmaf_rn(q,a,.4584643841f); q=__fmaf_rn(q,a,1.151251078f); q=__fmaf_rn(q,a,.9999952912f); return __fmaf_rn(-a,two(-q),fmaxf(x,0.f)); }
static const int WC=384,WM=1152,WS=24,WP=WS*WS,WG=24,WT=432;                    // channels, channels between, side, places, channels a group, threads of the first step: 24 channels x 6 strips of 4 rows x 3 of 8 columns
// ---- 7x7 convolution, each channel by itself (its shift db added), then its group's averages: one block does a whole group of a picture, so nothing has to be handed over. Unrounded until the averaged numbers are written,
// as the matrix unit wants them next: tiles of 128 places in a row through all pictures, 8 channels a piece of 16 bytes. IN: what comes in is 0: 16-bit, 1: 32-bit numbers, channels side by side
template<class T,bool IN> __global__ void __launch_bounds__(WT,1) dwn(int slot,int items,float cv,float cm,float eps,const uint4*__restrict__ X,const float*__restrict__ W,const float*__restrict__ db,const float*__restrict__ g,const float*__restrict__ b,uint4*__restrict__ Z,int*over){
  BEGIN_ __shared__ __align__(16) float xs[WG][WS+6][32],ys[WG][WP]; __shared__ I8 sc[WT][3],sd[24][3],tot[3]; __shared__ float rm[2]; const int t=threadIdx.x,i0=(int)((I8)blockIdx.x*items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*items/gridDim.x),ch=t/18,y0=t%18/3*4,x0=t%3*8;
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
      const size_t P=at+p; Z[(P/128*(WC/8)+gr*3+c/8)*128+P%128]=shut8<T>(v); } } END_ }
// ---- the rest, tile by tile (128 places): 1152 numbers a place don't fit into the unit's memory beside the 384 answers, so they pass through in nine runs of 128; while the unit multiplies one run on, the warps bend the next.
// All matrices are 128 outputs x 16 inputs, and an answer always goes to the same 128 columns (only then does the unit keep the order of adding). The weights run past in a ring, three matrices a bell, laid down in the order they are used (mlps() in small.py)
// SKIP (only for measuring, compiled with -DTELL): 1 no weights are brought, 2 nothing is multiplied, 4 nothing is bent, 8 no answers are read or written, 16 the tile isn't brought; 32, 64: weights in copies of 4 or 1 KB
#ifdef TELL
#define SKIPS(b) (FL&(b))
#else
#define SKIPS(b) 0
#endif
static const int XT=18*32,XZ=WC/8*2048,XA=16*2048,XB=3*4096,XR=8,XALL=XZ+XA+XR*XB+30*8;
template<class T,bool IN,bool OUT> __global__ void __launch_bounds__(XT,1) mlp(int slot,int tiles,int all,int FL,const uint4*__restrict__ X,const char*__restrict__ Z,const char*__restrict__ V,const float*__restrict__ b1,const float*__restrict__ b2,const float*__restrict__ gam,uint4*__restrict__ Y){
  SHM; BEGIN_ const int t=threadIdx.x,w=t/32,i0=(int)((I8)blockIdx.x*tiles/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*tiles/gridDim.x),R=WM/128; char*const A=shm+XZ,*const ring=A+XA; U8*const bar=(U8*)(ring+XR*XB),*const zfull=bar,*const zfree=bar+1,*const ready=bar+2,*const tmfree=bar+3,*const hid=bar+4,*const afree=bar+5,*const done=bar+6,*const seen=bar+7,*const got=bar+8,*const used=got+XR; U4*const tmp=(U4*)(used+XR);
  if(w==16){ tm_take(tmp,512); tm_permit(); if(elect()){ bar_new(zfull); bar_new(zfree); bar_new(ready); bar_new(tmfree,16); bar_new(hid,16); bar_new(afree); bar_new(done); bar_new(seen,16); for(int k=0;k<XR;++k) bar_new(got+k),bar_new(used+k); } }
  __syncthreads(); const U4 col=*tmp;
  if(w<16){ const int i=w/4,row=w%4*32+t%32; const U4 up=(U4)(w%4*32)<<16,to=where(A)+i*8192+row*16; int n=0;
    for(int it=i0;it<i1;++it){ const int P=it*128+row; const bool in=P<all;
      for(int j=0;j<R;++j,++n){ float f[32]; bar_wait(ready,n&1); unit_seen(); tm_read<32>(f,(col+384+i*32)|up); tm_ready(); unit_free(); warp_meet(); if(t%32==0) bar_arrive(tmfree); uint4 d[4];
        UNROLL
        for(int e=0;e<4;++e){ float s[8],v[8]; put8(s,load4(b1+j*128+i*32+8*e),load4(b1+j*128+i*32+8*e+4));
          UNROLL
          for(int k=0;k<8;++k) v[k]=SKIPS(4)?f[8*e+k]+s[k]:gelu(f[8*e+k]+s[k]);
          d[e]=shut8<T>(v); }
        if(n>0) bar_wait(afree,(n-1)&1);
        UNROLL
        for(int e=0;e<4;++e) sh_put(to,e*2048,d[e]);
        to_unit(); warp_meet(); if(t%32==0) bar_arrive(hid); }
      bar_wait(done,(it-i0)&1); unit_seen();
      UNROLL
      for(int e=0;e<3;++e){ const int c=i*96+e*32; float f[32]; tm_read<32>(f,(col+c)|up); tm_ready(); if(e==2){ unit_free(); warp_meet(); if(t%32==0) bar_arrive(seen); } if(in&&!SKIPS(8))          // read: the unit can go on, whatever is still to be written
          UNROLL
          for(int k=0;k<2;++k){ float x[16],s[16],q[16]; U4 v[8]; const int ch=c+16*k; put8(s,load4(b2+ch),load4(b2+ch+4)); put8(s+8,load4(b2+ch+8),load4(b2+ch+12)); put8(q,load4(gam+ch),load4(gam+ch+4)); put8(q+8,load4(gam+ch+8),load4(gam+ch+12));
            if(IN){ const uint4*p=(const uint4*)((const float*)X+(size_t)P*WC+ch); U4 z[8]; get32(v,p); get32(z,p+2);
              UNROLL
              for(int h=0;h<8;++h) x[h]=__uint_as_float(v[h]),x[8+h]=__uint_as_float(z[h]); }
            else{ get32(v,(const uint4*)X+(size_t)P*(WC/8)+ch/8);
              UNROLL
              for(int h=0;h<8;++h) x[2*h]=lo<T>(v[h]),x[2*h+1]=hi<T>(v[h]); }
            UNROLL
            for(int h=0;h<16;++h) x[h]=__fmaf_rn(q[h],f[16*k+h]+s[h],x[h]);
            if(OUT){ uint4*o=(uint4*)((float*)Y+(size_t)P*WC+ch); U4 z[8];
              UNROLL
              for(int h=0;h<8;++h) v[h]=__float_as_uint(x[h]),z[h]=__float_as_uint(x[8+h]);
              put32(o,v); put32(o+2,z); }
            else{
              UNROLL
              for(int h=0;h<8;++h) v[h]=pack<T>(x[2*h],x[2*h+1]);
              put32((uint4*)Y+(size_t)P*(WC/8)+ch/8,v); } } } } END_ }
  else{ static const int U=2*(WM/128)*8; const int total=(i1-i0)*U;                          // two warps for the matrix unit. The second brings the weights, as soon as there is room
    auto weigh=[&](int k){ if(elect()){ const int s=k%XR; bring_expect(got+s,XB); bring(ring+s*XB,V+(size_t)(k%U)*XB,XB,got+s); } };
    if(w==17){ for(int k=0,n=min(XR,total);k<n;++k) weigh(k); for(int k=XR;k<total;++k){ const int m=k-XR; bar_wait(used+m%XR,(m/XR)&1); weigh(k); } }
    else{ const U8 Z0=matrix(shm,2048,128),A0=matrix(A,2048,128),W0=matrix(ring,2048,128); const U4 id=order<T>(128); int sl=0,sp=0;       // the first starts the instructions and does nothing else: the unit's queue is short, and it stands idle whenever this warp is late. A matrix moves by adding its bytes / 16
      for(int it=i0;it<i1;++it){ const int n=it-i0; if(n>0) bar_wait(zfree,(n-1)&1); if(elect()){ bring_expect(zfull,XZ); for(int k=0;k<XZ/4096;++k) bring(shm+k*4096,Z+(size_t)it*XZ+k*4096,4096,zfull); } bar_wait(zfull,n&1);
        for(int u=0;u<2*R;++u){ const bool up=u==0||(u%2==1&&u<2*R-1); const int j=up?(u+1)/2:u==2*R-1?R-1:u/2-1,J=n*R+j;
          if(up){ if(J>0){ bar_wait(tmfree,(J-1)&1); unit_seen(); }                                                                     // eight groups of three runs of 16 inputs
            UNROLL
            for(int k=0;k<8;++k){ bar_wait(got+sl,sp); if(elect()){ const U8 w0=W0+(U4)sl*(XB/16);
                UNROLL
                for(int m=0;m<3;++m) unit(col+384,Z0+(3*k+m)*256,w0+m*256,id,k+m>0);
                bar_after(used+sl); if(k==7){ bar_after(ready); if(j==R-1) bar_after(zfree); } } if(++sl==XR) sl=0,sp^=1; } }
          else{ bar_wait(hid,J&1); if(j==0&&n>0){ bar_wait(seen,(n-1)&1); unit_seen(); }                                  // eight runs of 16 inputs, each for three parts of the answers
            UNROLL
            for(int k=0;k<8;++k){ bar_wait(got+sl,sp); if(elect()){ const U8 w0=W0+(U4)sl*(XB/16);
                UNROLL
                for(int m=0;m<3;++m) if(m==0) unit_first(col,A0+k*256,w0,id,j+k>0); else unit_again(col+m*128,A0+k*256,w0+m*256,id,j+k>0);
                bar_after(used+sl); if(k==7){ bar_after(afree); if(j==R-1) bar_after(done); } } if(++sl==XR) sl=0,sp^=1; } } } }
      if(i1>i0) bar_wait(seen,(i1-i0-1)&1); tm_give(col,512); } } }
// ---- handle: one block of the bottom. X, Y: (pictures, 24x24 places, 384) side by side, 32-bit (or 16-bit: X if first, Y if last); W: 7x7 weights, 8 numbers a line of 7, 32-bit; db, g, b, b1, b2, gam: one number a channel; V: mlps() in small.py; Z: room for tiles of 128 places x 384 16-bit numbers
// part: 1 only the first step, 2 only the second, 3 both
extern "C" int widex(ST q,int half,int part,int B,int first,int last,int fl,float eps,const void*X,const float*W,const float*db,const float*g,const float*b,const void*V,const float*b1,const float*b2,const float*gam,void*Z,void*Y,int*over){
  const double n=(double)WG*WP; const float cv=(float)(1./4294967296./n/n),cm=(float)(1./65536./n); const int items=B*(WC/WG),tiles=(B*WP+127)/128; int e=0;
#define DWN(T,I) launch(dwn<T,I>,min(units(),items),WT,0,q,SLOT,items,cv,cm,eps,(const uint4*)X,W,db,g,b,(uint4*)Z,over)
#define MLP(T,I,O) launch(mlp<T,I,O>,min(units(),tiles),XT,XALL,q,SLOT,tiles,B*WP,fl,(const uint4*)X,(const char*)Z,(const char*)V,b1,b2,gam,(uint4*)Y)
  if(part&1) e=half?(first?DWN(HF,false):DWN(HF,true)):(first?DWN(BF,false):DWN(BF,true)); if(e||!(part&2)) return e;
  return half?(first?(last?MLP(HF,false,false):MLP(HF,false,true)):(last?MLP(HF,true,false):MLP(HF,true,true))):(first?(last?MLP(BF,false,false):MLP(BF,false,true)):(last?MLP(BF,true,false):MLP(BF,true,true))); }
#ifdef TELL
__global__ void nil(int slot,char*x){ BEGIN_ SHM; if(threadIdx.x==0&&x) x[0]=shm[5]; END_ }
extern "C" int nilx(ST q,int nb,int th,int bytes,int carve){ if(cudaFuncSetAttribute(nil,cudaFuncAttributePreferredSharedMemoryCarveout,carve)!=cudaSuccess) return -1; return launch(nil,nb,th,bytes,q,SLOT,(char*)0); }
#endif
