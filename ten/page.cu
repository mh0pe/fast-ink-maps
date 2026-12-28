// The planar nets' layers of 320 channels (24x24 and 12x12 places), for Blackwell cards: ONE launch for a whole layer: 3x3 convolution, every channel's average and spread, normalise, add what goes past, bend (LeakyReLU .01), write.
// The 128 rows of an instruction are weights: 40 channels of answers x the 3 neighbours along a line (30 of every 32 rows are used); its 144 columns are places: 6 lines of 24, or a whole picture of 12x12. The neighbours above and below come from moving the picture by a line.
// The three sums a number consists of are added up by the threads, in 32 bits, so nothing is rounded to 16 bits before it's averaged and bent: one rounding a layer instead of two.
// One block works out 40 channels of a square (of two squares, if that fills the card better): 8 blocks a square, 128 for 16 squares, about one a unit. Weights and inputs run past in a ring.
// How a picture lies between layers ("pieces"): square x groups of 8 channels x (side+2) lines x side places x 8 channels, 16-bit; the first and the last line are zeros
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static inline long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; return (long long)rint((double)x); }
#define SHM char*const shm=emu_shm
static float emu_give[1024];
DEV float lane(float v,int from){ const int t=threadIdx.x; emu_give[t]=v; emu::yield(2); const float r=emu_give[t/32*32+from]; emu::yield(2); return r; }
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(bytes&&cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
#define SHM extern __shared__ __align__(128) char shm[]
DEV float lane(float v,int from){ return __shfl_sync(0xffffffffu,v,from); }                          // the number lane `from` of this warp hands over
#endif
template<class T> DEV void open8(float*v,uint4 a){ v[0]=lo<T>(a.x); v[1]=hi<T>(a.x); v[2]=lo<T>(a.y); v[3]=hi<T>(a.y); v[4]=lo<T>(a.z); v[5]=hi<T>(a.z); v[6]=lo<T>(a.w); v[7]=hi<T>(a.w); }
// is one of two 16-bit numbers none or endless? (all bits of the exponent set)
template<class T> DEV U4 none16(U4 r); template<> DEVX U4 none16<HF>(U4 r){ return ((r&0x7C007C00u)+0x04000400u)&0x80008000u; } template<> DEVX U4 none16<BF>(U4 r){ return ((r&0x7F807F80u)+0x00800080u)&0x80008000u; }
template<class T> DEV uint4 shut8(const float*v){ return make_uint4(pack<T>(v[0],v[1]),pack<T>(v[2],v[3]),pack<T>(v[4],v[5]),pack<T>(v[6],v[7])); }
static const int WB=12288,RW=12,TH=(RW+2)*32;                                   // bytes of weights for 16 inputs; warps that read answers; threads
template<int FS,int SQ> struct Page{ static const int HW=FS*FS,LN=FS+2,GB=LN*FS*16,                 // places, lines with the two of zeros, bytes of 8 channels
  RD=FS==24?2:1,TR=FS==24?2:SQ,                                                 // rounds, tiles of 144 places in a round: two halves of a picture's half, or a picture of each square
  CB=14*FS*16,XC=FS==24?1:SQ,HB=CB*XC,SL=WB+2*HB,TO=FS==24?6*FS*16:CB,          // a copy of 14 lines, copies, bytes for 8 channels, a place in the ring, from tile to tile
  NS=FS==24||SQ==2?6:5,COLS=FS==24||SQ==2?512:256; static const size_t ROOM=(size_t)NS*SL+(size_t)HW*SQ*160+256; };
// X: the inputs in pieces; V: weights (table() in page.py); R: what is added before the bend; Y: the answers; g, b, eps: scale and shift of every channel. how: 1 R lies in pieces, 2 Y is written so; otherwise channels last
struct Page3{ const void*X,*V,*R; void*Y; const float*g,*b; float eps; int how; };
template<class T,int FS,int SQ,int GI,bool RES> __global__ void __launch_bounds__(TH,FS==24||SQ==2?1:2) page(Page3 n,int B,float cv,float cm,int*over){
  typedef Page<FS,SQ> G; static const int NS=G::NS,HW=G::HW,TK=G::RD*GI,JN=(SQ*5*G::LN*FS+TH-1)/TH;
  SHM; const int t=threadIdx.x,w=t/32,an=blockIdx.x%8,s0=blockIdx.x/8*SQ; float*const S=(float*)(shm+NS*G::SL); U8*const got=(U8*)(S+HW*SQ*40),*const used=got+NS,*const done=used+NS,*const seen=done+1; U4*const tmp=(U4*)(seen+1);
  if(w==RW){ tm_take(tmp,G::COLS); tm_permit(); if(elect()){ for(int k=0;k<NS;++k) bar_new(got+k),bar_new(used+k); bar_new(done); bar_new(seen,RW); } }
  __syncthreads(); const U4 col=*tmp; I8 sm[SQ],sl[SQ],sh[SQ]; bool bad[SQ];
  UNROLL
  for(int k=0;k<SQ;++k) sm[k]=sl[k]=sh[k]=0,bad[k]=false;
  if(w<RW){ const int l=t%32,p=l%3,an40=w%4*10+l/3; const bool on=l<30; const U4 up=(U4)(w%4*32)<<16; const int f1=on?l-p+(p+1)%3:l,f2=on?l-p+(p+2)%3:l;       // ---- readers: a lane has the sums of one neighbour and one channel. Three lanes share a channel's numbers and hand each other what the others need
    for(int q=0;q<G::RD;++q){ bar_wait(done,q&1); unit_seen();
      UNROLL
      for(int k=0;k<2*G::TR;++k){ const int tl=k/2,v=k%2*3+w/4; float f[24],o[8]; tm_read<24>(f,(col+(FS==24?(2*q+tl)%3:tl)*144+v*24)|up); tm_ready(); if((G::RD==2&&q==0&&k==1)||(q==G::RD-1&&k==2*G::TR-1)){ unit_free(); warp_meet(); if(l==0) bar_arrive(seen); }
        auto val=[&](int a,int x){ return (a==0&&x%FS==0)||(a==2&&x%FS==FS-1)?0.f:f[x+a-1]; };                                   // beyond the picture's edge there is nothing
        auto give=[&](int st,int h){ const float a=val(0,8*((3-st)%3)+h),b=val(1,8*((4-st)%3)+h),c=val(2,8*((5-st)%3)+h); return p==0?a:p==1?b:c; };
        UNROLL
        for(int h=0;h<8;++h) o[h]=give(0,h);
        UNROLL
        for(int h=0;h<8;++h) o[h]+=lane(give(1,h),f1);
        UNROLL
        for(int h=0;h<8;++h) o[h]+=lane(give(2,h),f2);
        if(on){ const int e=FS==24?0:tl; float u=0,z=0;
          UNROLL
          for(int h=0;h<8;++h) u+=o[h],z=__fmaf_rn(o[h],o[h],z);
          bad[e]|=!(z<1073741824.f); sm[e]+=__float2ll_rn(u*UP); const U8 y=(U8)__float2ll_rn(z*4294967296.f); sl[e]+=(U4)y; sh[e]+=(I8)(y>>32); float*const D=S+((FS==24?q*288:0)+tl*144+v*24+8*p)*40+an40;
          UNROLL
          for(int h=0;h<8;++h) D[h*40]=o[h]; } } } }
  else if(w==RW){ U8 aw[NS],xw[NS]; const U4 id=order<T>(144); int sl_=0,sp=0;                                                   // ---- starts the instructions and does nothing else: the unit's queue is short
    UNROLL
    for(int k=0;k<NS;++k) aw[k]=matrix(shm+k*G::SL,2048,128),xw[k]=matrix(shm+k*G::SL+WB,G::HB,128);
    for(int q=0;q<G::RD;++q){ const U4 c0=col+(FS==24?2*q*144:0),c1=col+(q==1?0:144);
      for(int g=0;g<GI;++g){ bar_wait(got+sl_,sp);
        UNROLL
        for(int tl=0;tl<G::TR;++tl){ if(FS==24&&tl==1&&q==1&&g==0){ bar_wait(seen,0); unit_seen(); }                               // the first round's first tile has been read, its columns can be used again
          if(elect()){ const U8 A=aw[sl_],X=xw[sl_]+tl*(G::TO/16);
            UNROLL
            for(int y=0;y<3;++y) unit(tl?c1:c0,A+y*256,X+y*FS,id,g+y>0);
            if(tl==G::TR-1){ bar_after(used+sl_); if(g==GI-1) bar_after(done); } } }
        if(++sl_==NS) sl_=0,sp^=1; } }
    bar_wait(seen,G::RD-1); tm_give(col,G::COLS); }
  else{ const char*const V=(const char*)n.V+(size_t)an*GI*WB,*const X=(const char*)n.X+(size_t)s0*(2*GI)*G::GB;                                           // ---- brings weights and inputs, always as soon as there is room
    auto fetch=[&](int k){ if(elect()){ const int z=k%NS,q=k/GI,g=k%GI; char*const d=shm+z*G::SL; bring_expect(got+z,G::SL); bring(d,V+(size_t)g*WB,WB,got+z);
        UNROLL
        for(int h=0;h<2;++h)
          UNROLL
          for(int c=0;c<G::XC;++c) bring(d+WB+h*G::HB+c*G::CB,X+((size_t)c*2*GI+2*g+h)*G::GB+(FS==24?q*12*FS*16:0),G::CB,got+z); } };
    for(int k=0;k<NS;++k) fetch(k); for(int k=NS;k<TK;++k){ const int m=k-NS; bar_wait(used+m%NS,(m/NS)&1); fetch(k); } }
  __syncthreads(); I8*const sc=(I8*)shm; if(w<RW)
    UNROLL
    for(int k=0;k<SQ;++k){ I8*const o=sc+(k*RW*32+t)*3; o[0]=sm[k]; o[1]=sl[k]; o[2]=sh[k]; if(bad[k]) atomicAdd(over+s0+k,1); }
  // ---- every thread takes some places of a group of 8 channels; what is added is asked for first, meanwhile the averages are finished
  const bool yl=n.how&2,rl=n.how&1; const int NP=yl?G::LN*FS:HW; int sq[JN],gr[JN],pl[JN]; bool in[JN]; uint4 r[RES?JN:1];
  UNROLL
  for(int j=0;j<JN;++j){ const int k=j*TH+t,m=k%(5*NP); sq[j]=k/(5*NP); gr[j]=yl?m/NP:m%5; pl[j]=yl?m%NP-FS:m/5; in[j]=sq[j]<SQ&&pl[j]>=0&&pl[j]<HW; if(RES){ r[RES?j:0]=make_uint4(0,0,0,0); if(in[j]){ const int c8=an*5+gr[j]; const size_t s=s0+sq[j]; r[RES?j:0]=((const uint4*)n.R)[rl?(s*40+c8)*(G::LN*FS)+FS+pl[j]:(s*HW+pl[j])*40+c8]; } } }
  __syncthreads(); float2*const ab=(float2*)(shm+SQ*RW*32*24);
  if(t<40*SQ){ const int k=t/40,a=t%40,c=an*40+a; I8 v[3]={0,0,0}; for(int e=0;e<9;++e){ const I8*o=sc+(k*RW*32+(e/3*4+a/10)*32+a%10*3+e%3)*3; v[0]+=o[0]; v[1]+=o[1]; v[2]+=o[2]; } float x,m; finish(v,(I8)HW,cv,cm,n.eps,x,m); x*=n.g[c]; ab[t]=make_float2(x,__fmaf_rn(-x,m,n.b[c])); }
  __syncthreads();
  UNROLL
  for(int j=0;j<JN;++j) if(sq[j]<SQ){ uint4 o=make_uint4(0,0,0,0); const int c8=an*5+gr[j]; const size_t s=s0+sq[j]; if(in[j]){ const float4*const f=(const float4*)(S+(sq[j]*HW+pl[j])*40+gr[j]*8),*const a=(const float4*)(ab+sq[j]*40+gr[j]*8); const float4 f0=f[0],f1=f[1],a0=a[0],a1=a[1],a2=a[2],a3=a[3]; float u[8]={__fmaf_rn(a0.x,f0.x,a0.y),__fmaf_rn(a0.z,f0.y,a0.w),__fmaf_rn(a1.x,f0.z,a1.y),__fmaf_rn(a1.z,f0.w,a1.w),__fmaf_rn(a2.x,f1.x,a2.y),__fmaf_rn(a2.z,f1.y,a2.w),__fmaf_rn(a3.x,f1.z,a3.y),__fmaf_rn(a3.z,f1.w,a3.w)},v[8]; if(RES) open8<T>(v,r[RES?j:0]);
      UNROLL
      for(int h=0;h<8;++h){ if(RES) u[h]+=v[h]; u[h]=bend<2>(u[h]); }
      o=shut8<T>(u); if(RES&&(none16<T>(o.x)|none16<T>(o.y)|none16<T>(o.z)|none16<T>(o.w))) atomicAdd(over+s,1); }          // what R brings has no averages of its own: a number that is none or endless shows here first
    ((uint4*)n.Y)[yl?(s*40+c8)*(G::LN*FS)+FS+pl[j]:(s*HW+pl[j])*40+c8]=o; } }
// channels last -> in pieces. A block: two lines of a square; a thread: two places, 16 channels
template<int FS,int GI> __global__ void pieces(const uint4*X,uint4*Y){ static const int LN=FS+2; const int t=threadIdx.x,g=t%GI,pp=t/GI,ln=blockIdx.x%(LN/2)*2+pp/(FS/2)-1,x=pp%(FS/2)*2; const size_t s=blockIdx.x/(LN/2); U4 a[8]={0,0,0,0,0,0,0,0},b[8]={0,0,0,0,0,0,0,0};
  if(ln>=0&&ln<FS){ const uint4*const p=X+(s*FS*FS+ln*FS+x)*(2*GI)+2*g; get32(a,p); get32(b,p+2*GI); } uint4*const D=Y+((s*(2*GI)+2*g)*LN+ln+1)*FS+x; const U4 c[8]={a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3]},d[8]={a[4],a[5],a[6],a[7],b[4],b[5],b[6],b[7]}; put32(D,c); put32(D+LN*FS,d); }
extern "C" int piecesx(ST q,int fs,int B,int ci,const void*X,void*Y){ const uint4*x=(const uint4*)X; uint4*y=(uint4*)Y; if((fs!=12&&fs!=24)||(ci!=320&&ci!=640)) return -1; const int nb=B*(fs+2)/2,th=fs*ci/16; return fs==24?ci==320?launch(pieces<24,20>,nb,th,0,q,x,y):launch(pieces<24,40>,nb,th,0,q,x,y):ci==320?launch(pieces<12,20>,nb,th,0,q,x,y):launch(pieces<12,40>,nb,th,0,q,x,y); }
extern "C" int pagex(ST q,int half,int fs,int B,int ci,int two,const Page3*a,int*over){ const double n=(double)fs*fs; const float cv=(float)(1./4294967296./n/n),cm=(float)(1./65536./n); const bool r=a->R!=nullptr; if((fs!=12&&fs!=24)||(ci!=320&&ci!=640)||(two&&(fs!=12||B%2))) return -1;
#define PG(T,F,S,I) (r?launch(page<T,F,S,I,true>,B/S*8,TH,Page<F,S>::ROOM,q,*a,B,cv,cm,over):launch(page<T,F,S,I,false>,B/S*8,TH,Page<F,S>::ROOM,q,*a,B,cv,cm,over))
#define PT(T) (fs==24?ci==320?PG(T,24,1,20):PG(T,24,1,40):two?ci==320?PG(T,12,2,20):PG(T,12,2,40):ci==320?PG(T,12,1,20):PG(T,12,1,40))
  return half?PT(HF):PT(BF); }
