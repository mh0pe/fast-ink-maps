// The planar nets' middle levels of the way up (48x48 with 256 channels, 96x96 with 128), for Blackwell cards, two launches a level instead of five:
//   lift:  the level below: average, bend (LeakyReLU .01), its 1x1 convolution to four places each, + the shift, written as a picture twice as wide. One rounding fewer than before
//   cross: the 3x3 convolution over what lift wrote and what comes across, raw answers with their averages. The other way round than usual: the 128 rows of an instruction are weights, its columns places, so four strips of
//          8 x 16 places take the same weights one after the other, and the unit reads those only once
// All pictures channels last, 16-bit; one group a channel in all averages
#include "base.h"
#include "unit.h"
#include "again.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static inline long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; return (long long)rint((double)x); }
#define SHM char*const shm=emu_shm
static U4 emu_give[1024];
DEV U4 swap_with(U4 v,int s){ const int t=threadIdx.x; emu_give[t]=v; emu::yield(2); const U4 r=emu_give[t^s]; emu::yield(2); return r; }
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(bytes&&cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
#define SHM extern __shared__ __align__(128) char shm[]
DEV U4 swap_with(U4 v,int s){ return __shfl_xor_sync(0xffffffffu,v,s); }
#endif
#ifndef SKIP
#define SKIP 0                                                                 // for measuring only: one job of cross left out: 1 bringing places, 2 bringing weights, 3 writing answers, 4 three quarters of the multiplying
#endif
DEV float4 load4(const float*p){ return *(const float4*)p; }
DEV void put8(float*v,float4 a,float4 b){ v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w; }
template<class T> DEV void open8(float*v,uint4 a){ v[0]=lo<T>(a.x); v[1]=hi<T>(a.x); v[2]=lo<T>(a.y); v[3]=hi<T>(a.y); v[4]=lo<T>(a.z); v[5]=hi<T>(a.z); v[6]=lo<T>(a.w); v[7]=hi<T>(a.w); }
template<class T> DEV uint4 shut8(const float*v){ return make_uint4(pack<T>(v[0],v[1]),pack<T>(v[2],v[3]),pack<T>(v[4],v[5]),pack<T>(v[6],v[7])); }
// a warp's 32 lanes x 32 numbers in 16-bit pairs, rows and columns exchanged
DEV U4 low2(U4 a,U4 b){ return (a&0xffffu)|(b<<16); } DEV U4 high2(U4 a,U4 b){ return (a>>16)|(b&0xffff0000u); }
DEV void turn(U4*v){ const int t=threadIdx.x;
#define SWAPS(S) \
  UNROLL \
  for(int k=0;k<16;++k) if(!(k&(S/2))){ const bool up=t&S; const U4 got=swap_with(up?v[k]:v[k|(S/2)],S); if(up) v[k]=got; else v[k|(S/2)]=got; }
  SWAPS(16) SWAPS(8) SWAPS(4) SWAPS(2) const bool odd=t&1;
  UNROLL
  for(int k=0;k<16;k+=2){ const U4 got=swap_with(odd?low2(v[k],v[k+1]):high2(v[k],v[k+1]),1); if(odd){ v[k]=low2(got,v[k]>>16); v[k+1]=low2(got>>16,v[k+1]>>16); } else{ v[k]=low2(v[k],got); v[k+1]=low2(v[k+1],got>>16); } } }
// four neighbouring lanes with four pieces of 32 bytes each: afterwards lane i has piece i of all four, so that whole lines of memory are written at once
DEV void change(U4*lower,U4*upper,int X){ const bool up=threadIdx.x&X;                      // the lower lane gives `lower` and gets what the upper lane had as `upper`
  UNROLL
  for(int k=0;k<8;++k){ const U4 got=swap_with(up?upper[k]:lower[k],X); if(up) upper[k]=got; else lower[k]=got; } }
DEV void turn4(U4 (*p)[8]){ change(p[2],p[0],2); change(p[3],p[1],2); change(p[1],p[0],1); change(p[3],p[2],1); }
// ---- lift. X: the level below, B x h x h places x CI channels, raw (NRM, with its averages P and g, b, eps) or already bent; V: weights (lifts() in rise.py); sh: shift of every answer channel; U: B x 2h x 2h places x C channels.
// A block: 128 places one after the other, 512 numbers for each: two of the four new places of 256 channels, or all four of 128
struct Lift3{ const void*X; const I8*P; const float*g,*b,*sh; const void*V; void*U; float eps; };
template<class T,int CI,int C,bool NRM> __global__ void __launch_bounds__(576,1) lift(Lift3 n,int B,int h,float cv,float cm){
  static const int KI=CI/8,GI=CI/16,PARTS=C/128,WG=6,XB=CI*256,GB=16384,JN=KI/4,HN=512/C; SHM; const int t=threadIdx.x,w=t/32,part=blockIdx.x%PARTS,all=B*h*h,p0=blockIdx.x/PARTS*128,hw=h*h,s0=p0/hw,s1=min((p0+127)/hw,B-1);
  char*const ring=shm+XB; float*const ab=(float*)(ring+WG*GB),*const sb=ab+4*CI; U8*const got=(U8*)(sb+C),*const used=got+WG,*const full=used+WG,*const done=full+1,*const seen=done+1; U4*const tmp=(U4*)(seen+1);
  if(w==16){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<WG;++k) bar_new(got+k),bar_new(used+k); bar_new(full,16); bar_new(done); bar_new(seen,16); } }
  if(t<C) sb[t]=n.sh[t]; if(NRM) for(int k=t;k<(s1-s0+1)*CI;k+=512) if(t<512){ const int c=k%CI,s=s0+k/CI; float r,m; finish(n.P+((size_t)s*CI+c)*3,(I8)hw,cv,cm,n.eps,r,m); r*=n.g[c]; ab[(k/CI*2)*CI+c]=r; ab[(k/CI*2+1)*CI+c]=__fmaf_rn(-r,m,n.b[c]); }
  __syncthreads(); const U4 col=*tmp;
  if(w<16){ const int pl=w*8+t%8,p=p0+pl,k0=t%32/8; const bool in=p<all; const float*const aa=ab+(p/hw-s0)*2*CI; uint4 x[JN];              // ---- a lane: 8 channels of a place, 4 pieces of 8 neighbouring places a warp
    UNROLL
    for(int j=0;j<JN;++j){ x[j]=make_uint4(0,0,0,0); if(in) x[j]=((const uint4*)n.X)[(size_t)p*KI+j*4+k0]; }
    UNROLL
    for(int j=0;j<JN;++j){ const int c8=j*4+k0; uint4 o=x[j]; if(NRM&&in){ float v[8],a[8],e[8]; open8<T>(v,o); put8(a,load4(aa+c8*8),load4(aa+c8*8+4)); put8(e,load4(aa+CI+c8*8),load4(aa+CI+c8*8+4));
        UNROLL
        for(int q=0;q<8;++q) v[q]=bend<2>(__fmaf_rn(a[q],v[q],e[q]));
        o=shut8<T>(v); } *(uint4*)(shm+c8*2048+pl*16)=o; }
    to_unit(); warp_meet(); if(t%32==0) bar_arrive(full);
    const int row=w%4*32+t%32,v=w/4,me=row&3,q=p0+(row&~3),np=C==256?part*2+v/2:v,c0=C==256?v%2*128:0,y=q%hw/h*2+np/2,xx=q%hw%h*2+np%2; const U4 up=(U4)(w%4*32)<<16; uint4*const to=(uint4*)n.U+((size_t)(q/hw)*4*hw+y*2*h+xx)*(C/8)+c0/8+me*2;       // ---- a lane: one place below, 128 channels of one of its four places above
    bar_wait(done,0); unit_seen();
    UNROLL
    for(int r=0;r<2;++r){ U4 o[4][8];
      UNROLL
      for(int u=0;u<2;++u){ float f[32]; const int c=r*64+u*32; tm_read<32>(f,(col+v*128+c)|up); tm_ready(); if(r+u==2){ unit_free(); warp_meet(); if(t%32==0) bar_arrive(seen); }
        UNROLL
        for(int k=0;k<8;++k){ const float4 b4=load4(sb+c0+c+4*k); o[u*2+k/4][k%4*2]=pack<T>(f[4*k]+b4.x,f[4*k+1]+b4.y); o[u*2+k/4][k%4*2+1]=pack<T>(f[4*k+2]+b4.z,f[4*k+3]+b4.w); } }
      turn4(o);
      UNROLL
      for(int m=0;m<4;++m) if(q<all) put32(to+m*2*(C/8)+r*8,o[m]); } }
  else if(w==16){ int sl=0,sp=0; const U8 A0=matrix(shm,2048,128); const U4 id=order<T>(256); U8 bw[WG];
    UNROLL
    for(int k=0;k<WG;++k) bw[k]=matrix(ring+k*GB,4096,128);
    bar_wait(full,0); for(int g=0;g<GI;++g){ bar_wait(got+sl,sp); if(elect()){ const U8 A=A0+g*256,W=bw[sl]; unit_first(col,A,W,id,g>0); unit_again(col+256,A,W+512,id,g>0); bar_after(used+sl); if(g==GI-1) bar_after(done); } if(++sl==WG) sl=0,sp^=1; }
    bar_wait(seen,0); tm_give(col,512); }
  else{ const char*const V=(const char*)n.V+(size_t)part*GI*GB; auto fetch=[&](int k){ if(elect()){ bring_expect(got+k%WG,GB); bring(ring+k%WG*GB,V+(size_t)k*GB,GB,got+k%WG); } }; for(int k=0;k<WG;++k) fetch(k); for(int k=WG;k<GI;++k){ const int m=k-WG; bar_wait(used+m%WG,(m/WG)&1); fetch(k); } } }
// ---- cross. X0, X1: two pictures of C channels each; V: weights (crosses() in rise.py); S: raw answers, CO channels; P: their averages, added to what is there. A block: 128 channels of answers for two tiles of 16x16 places
struct Cross3{ const void*X0,*X1,*V; void*S; I8*P; };
template<class T,int FS,int C,int CO> __global__ void __launch_bounds__(640,1) cross(Cross3 n,int B,int*over){
  static const int BX=18,NP=BX*BX,HB=NP*16,TB=2*HB,XB=2*TB,NX=4,WG=6,GB=3*4096,GI=2*C/16,TX=FS/16,TQ=TX*TX,AG=CO/128,TK=GI*3,JN=21; SHM; const int t=threadIdx.x,w=t/32,ag=blockIdx.x%AG,t0=blockIdx.x/AG*2; const bool two=t0+1<B*TQ;
  char*const ring=shm+NX*XB; U8*const got=(U8*)(ring+WG*GB),*const used=got+WG,*const xgot=used+WG,*const xfree=xgot+NX,*const done=xfree+NX,*const seen=done+1; U4*const tmp=(U4*)(seen+1); I8*const sc=(I8*)shm;
  if(w==16){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<WG;++k) bar_new(got+k),bar_new(used+k); for(int k=0;k<NX;++k) bar_new(xgot+k,2),bar_new(xfree+k); bar_new(done); bar_new(seen,16); } }
  __syncthreads(); const U4 col=*tmp; I8 sm=0,sl=0,sh=0; bool bad=false;
  if(w<16){ const int v=w/4,j=w%4,tl=t0+v/2,s=tl/TQ,ty=tl%TQ/TX,tx=tl%TQ%TX; const U4 up=(U4)(j*32)<<16; const bool odd=t&1,on=v<2||two; bar_wait(done,0); unit_seen();      // ---- readers: a lane has 32 places of one channel; adds them up; then the warp exchanges rows and columns, and two lanes write 64 bytes in a row
    UNROLL
    for(int r=0;r<4;++r){ float f[32],u=0,z=0; tm_read<32>(f,(col+v*128+r*32)|up); tm_ready(); if(r==3){ unit_free(); warp_meet(); if(t%32==0) bar_arrive(seen); }
      if(on){
        UNROLL
        for(int h=0;h<32;++h) u+=f[h],z=__fmaf_rn(f[h],f[h],z);
        bad|=!(z<1073741824.f); sm+=__float2ll_rn(u*UP); const U8 y=(U8)__float2ll_rn(z*4294967296.f); sl+=(U4)y; sh+=(I8)(y>>32); if(SKIP==3) continue; U4 o[16];
        UNROLL
        for(int h=0;h<16;++h) o[h]=pack<T>(f[2*h],f[2*h+1]);
        turn(o); const int p=t%32&~1; uint4*const S=(uint4*)n.S+(((size_t)s*FS+ty*16+r*4+p/8)*FS+tx*16+v%2*8+p%8)*(CO/8)+ag*16+j*4+(odd?2:0);
        UNROLL
        for(int h=0;h<8;++h){ const U4 g=swap_with(odd?o[h]:o[8+h],1); if(odd) o[h]=g; else o[8+h]=g; }
        put32(S,o); put32(S+CO/8,o+8); } } }
  else if(w==16){ U8 aw[WG],xw[NX]; const U4 id=order<T>(128); int sl_=0,sp=0;                                               // ---- starts the instructions and does nothing else
    UNROLL
    for(int k=0;k<WG;++k) aw[k]=matrix(ring+k*GB,2048,128);
    UNROLL
    for(int k=0;k<NX;++k) xw[k]=matrix(shm+k*XB,HB,BX*16);
    for(int g=0;g<GI;++g){ const int xs=g%NX; bar_wait(xgot+xs,(g/NX)&1); for(int y=0;y<3;++y){ bar_wait(got+sl_,sp); if(elect()){ const U8 A=aw[sl_],X=xw[xs]+y*BX;
          UNROLL
          for(int x=0;x<3;++x){ const U8 a=A+x*256,b=X+x; const bool k=g+y+x>0; unit_first(col,a,b,id,k); if(SKIP==4) continue; unit_again(col+128,a,b+8,id,k); if(two){ unit_again(col+256,a,b+TB/16,id,k); unit_again(col+384,a,b+(TB/16+8),id,k); } }
          bar_after(used+sl_); if(y==2){ bar_after(xfree+xs); if(g==GI-1) bar_after(done); } } if(++sl_==WG) sl_=0,sp^=1; } }
    bar_wait(seen,0); tm_give(col,512); }
  else if(w==17){ const char*const V=(const char*)n.V+(size_t)ag*TK*GB; auto fetch=[&](int k){ if(elect()){ if(SKIP==2&&k>=WG) bar_arrive(got+k%WG); else{ bring_expect(got+k%WG,GB); bring(ring+k%WG*GB,V+(size_t)k*GB,GB,got+k%WG); } } }; for(int k=0;k<WG;++k) fetch(k); for(int k=WG;k<TK;++k){ const int m=k-WG; bar_wait(used+m%WG,(m/WG)&1); fetch(k); } }
  else{ const int l=t-576; U4 at[JN],to[JN]; bool in[JN]; const U4 base=where(shm);                                               // ---- bring the two tiles with a border of one place, 16 channels at a time. Places outside the picture are zeros once and for all
    UNROLL
    for(int j=0;j<JN;++j){ const int u=l+64*j,tn=u/(2*NP),m=u%(2*NP),pl=m/2,tl=t0+tn,s=tl/TQ,y=tl%TQ/TX*16+pl/BX-1,x=tl%TQ%TX*16+pl%BX-1; in[j]=u<4*NP&&(tn==0||two)&&y>=0&&x>=0&&y<FS&&x<FS; at[j]=(U4)((s*FS+y)*FS+x); to[j]=base+tn*TB+m%2*HB+pl*16; if(u<4*NP&&!in[j]) for(int k=0;k<NX;++k) *(uint4*)(shm+k*XB+(to[j]-base))=make_uint4(0,0,0,0); }
    auto ask=[&](int g){ const uint4*const X=(const uint4*)(g<C/16?n.X0:n.X1)+g%(C/16)*2+l%2; const U4 o=g%NX*XB;
      UNROLL
      for(int j=0;j<JN;++j) if(in[j]&&!(SKIP==1&&g>=NX)) ask16(to[j]+o,X+(size_t)at[j]*(C/8));
      asked(); };
    auto tell=[&](int g){ to_unit(); warp_meet(); if(t%32==0) bar_arrive(xgot+g%NX); };
    ask(0); for(int g=1;g<GI;++g){ if(g>=NX) bar_wait(xfree+g%NX,((g-NX)/NX)&1); ask(g); here<1>(); tell(g-1); } here<0>(); tell(GI-1); }
  __syncthreads(); if(w<16){ sc[t*3]=sm; sc[t*3+1]=sl; sc[t*3+2]=sh; if(bad) atomicAdd(over+(t0+w/8)/TQ,1); } __syncthreads();
  if(t<256){ const int tn=t/128,c=t%128,s=(t0+tn)/TQ; if(tn==0||two)
      UNROLL
      for(int k=0;k<3;++k) atomicAdd((U8*)(n.P+((size_t)s*CO+ag*128+c)*3+k),(U8)(sc[(tn*256+c)*3+k]+sc[(tn*256+128+c)*3+k])); } }
extern "C" int liftx(ST q,int half,int nrm,int B,int h,int CI,int C,const Lift3*n){ const double m=(double)h*h; const float cv=(float)(1./4294967296./m/m),cm=(float)(1./65536./m); const int nb=(B*h*h+127)/128*(C/128); const size_t by=(size_t)CI*256+6*16384+CI*16+C*4+256; if(!((CI==320&&C==256&&h==24)||(CI==256&&C==128&&h==48))) return -1;
#define LF(T) (CI==320?nrm?launch(lift<T,320,256,true>,nb,576,by,q,*n,B,h,cv,cm):launch(lift<T,320,256,false>,nb,576,by,q,*n,B,h,cv,cm):nrm?launch(lift<T,256,128,true>,nb,576,by,q,*n,B,h,cv,cm):launch(lift<T,256,128,false>,nb,576,by,q,*n,B,h,cv,cm))
  return half?LF(HF):LF(BF); }
extern "C" int crossx(ST q,int half,int B,int fs,int C,int CO,const Cross3*n,int*over){ const int tq=(fs/16)*(fs/16),nb=(B*tq+1)/2*(CO/128); const size_t by=4*41472/2+6*12288+256; if(!((fs==48&&C==256&&CO==256)||(fs==96&&C==128&&CO==128))) return -1;
#define CR(T) (fs==48?launch(cross<T,48,256,256>,nb,640,by,q,*n,B,over):launch(cross<T,96,128,128>,nb,640,by,q,*n,B,over))
  return half?CR(HF):CR(BF); }
