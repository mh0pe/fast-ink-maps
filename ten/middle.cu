// The middle of a focus net (24x24 places, 21 layers of 64 channels), for Blackwell cards: convolutions 64 -> 64 over KD (5 or 3) layers and 3x3 places, two launches each. Two nets can go through together.
//   lay:  (normalise, add what is still to be added, bend) and lay down as the next step wants it: a third of a square with DIL places more on every side, 8 channels a piece
//   deep: the convolution. The other way round than usual: the 128 rows of an instruction are weights (two neighbouring layers of answers x 64 channels), its 192 columns are the 8 x 24 places of a third of a square, so 24x24 comes out even.
//         One block works out 8 layers of answers for a third of a square: 144 blocks for 16 squares, about one a unit. Weights and layers run past in rings. Its averages go into the square's table once, at the end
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
DEV float4 load4(const float*p){ return *(const float4*)p; }
DEV void put8(float*v,float4 a,float4 b){ v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w; }
template<class T> DEV void open8(float*v,uint4 a){ v[0]=lo<T>(a.x); v[1]=hi<T>(a.x); v[2]=lo<T>(a.y); v[3]=hi<T>(a.y); v[4]=lo<T>(a.z); v[5]=hi<T>(a.z); v[6]=lo<T>(a.w); v[7]=hi<T>(a.w); }
template<class T> DEV uint4 shut8(const float*v){ return make_uint4(pack<T>(v[0],v[1]),pack<T>(v[2],v[3]),pack<T>(v[4],v[5]),pack<T>(v[6],v[7])); }
static const int FS=24,FP=FS*FS,FD=21;                                          // side, places, layers
template<int DIL> struct Lie3{ static const int BW=8+2*DIL,BH=FS+2*DIL,C8=BW*BH*16,XL=8*C8; };    // a third of a square: 8 channels, a layer (bytes)
// y, r, U: squares x layers x places x 64 channels, 16-bit; P: averages of y (8 groups), g, b, eps their scale and shift; X: squares x thirds x layers x 8 pieces of channels x places with their border x 8 channels; U: the bent numbers once more, as y lies, if wanted
struct Lay3{ const void*y,*r; const I8*P; const float*g,*b; void*X,*U; float eps; };
template<class T,bool NRM,bool RES,int DIL> __global__ void __launch_bounds__(256,2) lay(Lay3 na,Lay3 nb,int B,float cv,float cm){
  typedef Lie3<DIL> G; static const int NP=G::BW*G::BH,JN=((NP+7)/8+3)/4; __shared__ float2 sh[8]; const int t=threadIdx.x,w=t/32,i=blockIdx.x,st=i%3,z=i/3%FD,sq=i/(3*FD),s=sq%B,c8=w%2*4+t%32/8; const Lay3&n=sq<B?na:nb; float a[8],e[8];
  if(NRM){ if(t<8){ float r,m; finish(n.P+((size_t)s*8+t)*3,(I8)8*FD*FP,cv,cm,n.eps,r,m); sh[t]=make_float2(r,m); } __syncthreads(); const float2 rm=sh[c8]; put8(a,load4(n.g+c8*8),load4(n.g+c8*8+4)); put8(e,load4(n.b+c8*8),load4(n.b+c8*8+4));
    UNROLL
    for(int k=0;k<8;++k) a[k]*=rm.x,e[k]=__fmaf_rn(-a[k],rm.y,e[k]); }
  uint4 y[JN],r[RES?JN:1]; bool in[JN]; const size_t own=((size_t)s*FD+z)*FP; uint4*const X=(uint4*)((char*)n.X+(((size_t)s*3+st)*FD+z)*G::XL+c8*G::C8);
  UNROLL
  for(int j=0;j<JN;++j){ const int k=(j*4+w/2)*8+t%8,Y=k/G::BW-DIL,x=st*8+k%G::BW-DIL; in[j]=k<NP&&Y>=0&&Y<FS&&x>=0&&x<FS; y[j]=make_uint4(0,0,0,0); if(RES) r[RES?j:0]=y[j]; if(in[j]){ const size_t at=(own+Y*FS+x)*8+c8; y[j]=((const uint4*)n.y)[at]; if(RES) r[RES?j:0]=((const uint4*)n.r)[at]; } }
  UNROLL
  for(int j=0;j<JN;++j){ const int k=(j*4+w/2)*8+t%8; uint4 o=y[j]; if(NRM&&in[j]){ float u[8],v[8]; open8<T>(u,y[j]); if(RES) open8<T>(v,r[RES?j:0]);
      UNROLL
      for(int h=0;h<8;++h){ u[h]=__fmaf_rn(a[h],u[h],e[h]); if(RES) u[h]+=v[h]; u[h]=silu(u[h]); }
      o=shut8<T>(u); }
    if(k<NP) X[k]=o; if(n.U&&in[j]&&k%G::BW>=DIL&&k%G::BW<DIL+8) ((uint4*)n.U)[(own+(k/G::BW-DIL)*FS+st*8+k%G::BW-DIL)*8+c8]=o; } }
// a warp's 32 lanes x 32 numbers, rows and columns exchanged. They are 16-bit pairs already, so 40 exchanges do; the last one swaps halves of words between neighbouring lanes
DEV U4 low2(U4 a,U4 b){ return (a&0xffffu)|(b<<16); } DEV U4 high2(U4 a,U4 b){ return (a>>16)|(b&0xffff0000u); }
DEV void turn(U4*v){ const int t=threadIdx.x;
#define SWAPS(S) \
  UNROLL \
  for(int k=0;k<16;++k) if(!(k&(S/2))){ const bool up=t&S; const U4 got=swap_with(up?v[k]:v[k|(S/2)],S); if(up) v[k]=got; else v[k|(S/2)]=got; }
  SWAPS(16) SWAPS(8) SWAPS(4) SWAPS(2) const bool odd=t&1;
  UNROLL
  for(int k=0;k<16;k+=2){ const U4 got=swap_with(odd?low2(v[k],v[k+1]):high2(v[k],v[k+1]),1); if(odd){ v[k]=low2(got,v[k]>>16); v[k+1]=low2(got>>16,v[k+1]>>16); } else{ v[k]=low2(v[k],got); v[k+1]=low2(v[k+1],got>>16); } } }
// X: as lay() leaves it; V: weights (deeps() in deep.py); Y: the answer, squares x layers x places x 64 channels, 16-bit; P: its averages (8 groups), added to what is there
struct Deep3{ const void*X,*V; void*Y; I8*P; };
template<class T,int KD,int DIL> __global__ void __launch_bounds__(576,1) deep(Deep3 na,Deep3 nb,int B,int*over){
  typedef Lie3<DIL> G; static const int HD=KD/2,C8=G::C8,XL=G::XL,GP=3,WG=DIL==1?6:4,GB=GP*4096,SG=(KD+1)*36/GP,Q2=2,TG=Q2*SG,LT=4*Q2+KD-1;                      // GP matrices of weights a bell, WG bells; SG groups for four layers of answers; LT layers come in
  SHM; const int t=threadIdx.x,w=t/32,i=blockIdx.x,gr=i%3,st=i/3%3,sq=i/9,s=sq%B,o0=8*gr; const Deep3&n=sq<B?na:nb; char*const ring=shm+4*XL; U8*const bar=(U8*)(ring+WG*GB),*const got=bar,*const used=bar+WG,*const xgot=used+WG,*const xfree=xgot+4,*const done=xfree+4,*const seen=done+1; U4*const tmp=(U4*)(seen+1);
  if(w==16){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<WG;++k) bar_new(got+k),bar_new(used+k); for(int k=0;k<4;++k) bar_new(xgot+k),bar_new(xfree+k); bar_new(done); bar_new(seen,16); } }
  __syncthreads(); const U4 col=*tmp; I8 sm=0,sl=0,sh=0; bool bad=false;
  if(w<16){ const int half=w%4/2,ch=w%2; const U4 up=(U4)(w%4*32)<<16;                // ---- readers: a lane gets 32 places of one channel; adds them up; then the warp exchanges rows and columns and every lane has 32 channels of one place
    for(int q=0;q<Q2;++q){ bar_wait(done,q&1); unit_seen();
      for(int rd=0;rd<3;++rd){ const int cg=rd*4+w/4,k=cg/6,cc=cg%6,z=o0+4*q+2*k+half; float f[32]; tm_read<32>(f,(col+k*192+cc*32)|up); tm_ready(); if(rd==2){ unit_free(); warp_meet(); if(t%32==0) bar_arrive(seen); }
        if(z<FD){ float u=0,v=0;
          UNROLL
          for(int h=0;h<32;++h) u+=f[h],v=__fmaf_rn(f[h],f[h],v);
          bad|=!(v<1073741824.f); sm+=__float2ll_rn(u*UP); const U8 y=(U8)__float2ll_rn(v*4294967296.f); sl+=(U4)y; sh+=(I8)(y>>32); U4 o[16];
          UNROLL
          for(int h=0;h<16;++h) o[h]=pack<T>(f[2*h],f[2*h+1]);
          turn(o); const bool odd=t&1; const int p=cc*32+(t%32&~1); uint4*const Y=(uint4*)n.Y+((((size_t)s*FD+z)*FP+p/8*FS+st*8+p%8)*8+ch*4+(odd?2:0));                 // two lanes with neighbouring places swap halves, so that 64 bytes in a row are written at once
          UNROLL
          for(int h=0;h<8;++h){ const U4 g=swap_with(odd?o[h]:o[8+h],1); if(odd) o[h]=g; else o[8+h]=g; }
          put32(Y,o); put32(Y+8,o+8); } } } }
  else if(w==16){ U8 aw[WG]; const U8 X0=matrix(shm,C8,G::BW*16); const U4 id=order<T>(192); int sl=0,sp=0;       // ---- starts the instructions and does nothing else: the unit's queue is short, and it stands idle whenever this warp is late. A matrix moves by adding its bytes / 16
    UNROLL
    for(int k=0;k<WG;++k) aw[k]=matrix(ring+k*GB,2048,128);
    for(int q=0;q<Q2;++q){ if(q>0){ bar_wait(seen,(q-1)&1); unit_seen(); }
      for(int e=0;e<=KD;++e){ const int J=4*q+e,L=o0-HD+J; const bool a0=L>=0&&L<FD&&o0+4*q<FD,a1=L+2>=0&&L+2<FD&&o0+4*q+2<FD; const U8 x0=X0+(U8)(J%4*(XL/16)),x1=X0+(U8)((J+2)%4*(XL/16)); const bool f0=e==0||L==0,f1=e==0||L+2==0;    // layer 4q+e goes to the first two layers of answers, the one two further on to the other two, both with the same weights
        bar_wait(xgot+e%4,((4*q+e)/4)&1); bar_wait(xgot+(e+2)%4,((4*q+e+2)/4)&1);
        for(int r=0;r<4;++r)
          UNROLL
          for(int y=0;y<3;++y){ bar_wait(got+sl,sp); if(elect()){ const U8 A=aw[sl]; const U4 o=(U4)(2*r*(C8/16)+y*DIL*G::BW); const bool k0=!(f0&&r+y==0),k1=!(f1&&r+y==0);
              UNROLL
              for(int x=0;x<3;++x) if(a0&&a1){ unit_first(col,A+x*256,x0+(o+x*DIL),id,k0||x>0); unit_again(col+192,A+x*256,x1+(o+x*DIL),id,k1||x>0); } else if(a0) unit_plain(col,A+x*256,x0+(o+x*DIL),id,k0||x>0); else if(a1) unit_plain(col+192,A+x*256,x1+(o+x*DIL),id,k1||x>0);
              bar_after(used+sl); if(r==3&&y==2){ if(e<4) bar_after(xfree+e); if(e==KD) bar_after(done); } }
            if(++sl==WG) sl=0,sp^=1; } } }
    bar_wait(seen,(Q2-1)&1); tm_give(col,512); }
  else{ const char*const X=(const char*)n.X+((size_t)s*3+st)*FD*XL,*const V=(const char*)n.V;                                     // ---- brings layers and weights, always as soon as there is room
    auto load=[&](int J){ const int L=o0-HD+J; if(elect()){ if(J<LT&&L>=0&&L<FD){ bring_expect(xgot+J%4,XL); bring(shm+J%4*XL,X+(size_t)L*XL,XL,xgot+J%4); } else bar_arrive(xgot+J%4); } };
    auto weigh=[&](int k){ if(elect()){ bring_expect(got+k%WG,GB); bring(ring+k%WG*GB,V+(size_t)(k%SG)*GB,GB,got+k%WG); } };
    for(int J=0;J<4;++J) load(J); for(int k=0;k<WG;++k) weigh(k);
    for(int k=WG;k<TG;++k){ const int m=k-WG,e=m%SG/(36/GP),q=m/SG; bar_wait(used+m%WG,(m/WG)&1); weigh(k); if(m%(36/GP)==36/GP-1&&e<4&&4*q+e+4<LT){ bar_wait(xfree+e,q&1); load(4*q+e+4); } } }                    // a layer that is no longer needed makes room for one four further on
  __syncthreads(); I8*const sc=(I8*)shm; if(w<16){ sc[t*3]=sm; sc[t*3+1]=sl; sc[t*3+2]=sh; if(bad) atomicAdd(over+s,1); } __syncthreads();
  if(t<24){ const int g=t/3; I8 v=0; for(int k=0;k<64;++k) v+=sc[((k/8*2+g/4)*32+g%4*8+k%8)*3+t%3]; atomicAdd((U8*)(n.P+((size_t)s*8+g)*3+t%3),(U8)v); } }
// ---- handles. nets: 1 or 2
extern "C" int layx(ST q,int half,int nets,int B,int norm,int res,int dil,const Lay3*na,const Lay3*nb){ const double n=8.*FD*FP; const float cv=(float)(1./4294967296./n/n),cm=(float)(1./65536./n); const Lay3 b=nets>1?*nb:*na;
#define LAY(T) (!norm?(dil==1?launch(lay<T,false,false,1>,nets*B*63,256,0,q,*na,b,B,cv,cm):launch(lay<T,false,false,2>,nets*B*63,256,0,q,*na,b,B,cv,cm)):!res?(dil==1?launch(lay<T,true,false,1>,nets*B*63,256,0,q,*na,b,B,cv,cm):launch(lay<T,true,false,2>,nets*B*63,256,0,q,*na,b,B,cv,cm)):(dil==1?launch(lay<T,true,true,1>,nets*B*63,256,0,q,*na,b,B,cv,cm):launch(lay<T,true,true,2>,nets*B*63,256,0,q,*na,b,B,cv,cm)))
  return half?LAY(HF):LAY(BF); }
static size_t room(int dil){ return 4*(size_t)(dil==1?Lie3<1>::XL:Lie3<2>::XL)+(dil==1?6:4)*12288+256; }
extern "C" int deepx(ST q,int half,int nets,int B,int kd,int dil,const Deep3*na,const Deep3*nb,int*over){ const Deep3 b=nets>1?*nb:*na;
#define DEEP(T) (kd==5?(dil==1?launch(deep<T,5,1>,nets*B*9,576,room(1),q,*na,b,B,over):launch(deep<T,5,2>,nets*B*9,576,room(2),q,*na,b,B,over)):launch(deep<T,3,1>,nets*B*9,576,room(1),q,*na,b,B,over))
  if(!((kd==5&&(dil==1||dil==2))||(kd==3&&dil==1))) return -1; return half?DEEP(HF):DEEP(BF); }
