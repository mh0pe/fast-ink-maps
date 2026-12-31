// A level of the planar nets' way up in one step, for Ampere cards (sm_80), float16: from the raw answers of the level below straight to the raw answers of this one.
// The 1x1 convolution (four places each, a shift) and the part of the 3x3 convolution over its answers are one set of weights: an answer takes 2 x 2 places below (which weights depends on whether its line and its place in the line are even: four classes) and 3 x 3 places of what comes across. The same sums, a fifth to a third fewer products, no picture in between.
// 16-bit numbers in and out, every sum and bend in 32 bits; averages as whole numbers over chunks that depend on the place in the square only.
#include "ampere_l.h"
#ifdef EMU
DEV uint2 sh_get2(U4 at){ uint2 v; memcpy(&v,emu_at(at,8),8); return v; } DEV void sh_put2(U4 at,uint2 v){ memcpy(emu_at(at,8),&v,8); }
#else
DEV uint2 sh_get2(U4 at){ uint2 v; asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(at)); return v; } DEV void sh_put2(U4 at,uint2 v){ asm volatile("st.shared.v2.b32 [%0], {%1,%2};"::"r"(at),"r"(v.x),"r"(v.y):"memory"); }
#endif
// where 16 bytes (channels 8c..8c+7 of place q of square s, C channels in all) lie; way 0 channels last, 3 in sixteens: (B, H, W/16, C/8, even places and odd ones, 8 places, 8 channels), as all steps here write
template<int C,int WAY> DEV U4 lies(U4 s,U4 HW,U4 q,U4 c){ return WAY==3?(s*HW+(q&~15u))*(C/8)+c*16+(q&1)*8+(q&15)/2:(s*HW+q)*(C/8)+c; }
// A cell: 8 x 8 places below, 16 x 16 above. A block has TM teams of four warps, each its own cell, all the same NO answers; a warp: the 64 places of one class. Three buffers: one in use, one whose numbers are being bent, one that is being filled; each holds the weights for 16 inputs and those inputs of all teams' cells:
// inputs from below: weights (class, 16 answers, dx, dy), places 10 x 10 for each 8 channels. Inputs from across: weights (column, line: above, below, middle, 16 answers), places 18 x 18, in a line first every second one
template<int CI_,int C_,int h_,int NO_,int TM_> struct Plan{ static const int CI=CI_,C=C_,h=h_,NO=NO_,TM=TM_,KG=NO/16,OG=C/NO,NX=CI/16,NK=C/16,R=NX+NK,TH=TM*128,XW=16*KG*512,KW=9*KG*512,XC=200*16,KC=648*16,XB=XW+TM*XC,KB=KW+TM*KC,BUF=XB>KB?XB:KB,AB=3*BUF,SH=AB+TM*CI*8,TB=SH+9*NO*4,TO=TB+128*32,ALL=TO+TM*4*KG*512,OW=(NX*XW+NK*KW)/16; };
template<class T,class G,int WX> __global__ void __launch_bounds__(G::TH,1) climb(int B,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ Sh,const uint4*__restrict__ K,U4*__restrict__ Y,I8*__restrict__ P,int*over){
  static const int CI=G::CI,C=G::C,h=G::h,H=2*h,NO=G::NO,KG=G::KG,NX=G::NX,R=G::R,TH=G::TH,TM=G::TM,RX=h/8,PER=RX*RX,XW=G::XW,KW=G::KW; static_assert(G::NK>=2&&NX>=4,"an item's runs");
  SHM(shm) const int t=threadIdx.x,i=t%32,team=t/128,tt=t%128,a_=t>>6&1,b_=t>>5&1,g=i%4; const U4 S=where(shm); T0_
  const int NT=B*PER,all=NT*G::OG,i0=(int)((I8)blockIdx.x*all/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*all/gridDim.x); if(i1<=i0) return;
  struct Item{ int og,q,n; };                                                   // answers, first cell, how many cells side by side (0: no more items)
  auto width=[&](Item&a){ a.n=min(min(TM,i1-(a.og*NT+a.q)),NT-a.q); }; auto after=[&](const Item&a){ Item z={a.og,a.q+a.n,0}; if(z.q==NT){ z.q=0; ++z.og; } width(z); return z; }; Item it={i0/NT,i0%NT,0}; width(it);
  // a thread's six places of what comes across: how far from the cell's first place, and at which edges of the box they lie
  if(t<128){ U4 v[8],f=0; for(int m=0;m<6;++m){ const int e=tt/2+64*m,by=e/18,p=e%18,bx=p<9?2*p:2*p-17; v[m]=(U4)((by-1)*H+bx-1); f|=((U4)(by==0)|(U4)(by==17)<<1|(U4)(bx==0)<<2|(U4)(bx==17)<<3|(U4)(e>=324)<<4)<<(5*m); } sh_put(S+G::TB+tt*32,make_uint4(v[0],v[1],v[2],v[3])); sh_put(S+G::TB+tt*32+16,make_uint4(v[4],v[5],f,0)); }
  // ---- asking for 16 inputs, in steps. src: where this thread's two places below lie for the first 16; ina: which of them lie in the picture; kb, kf: the cell's first place across, and which of the six places lie outside
  static const int WPX=(XW/16+TH-1)/TH,WPK=(KW/16+TH-1)/TH; U4 src[2]={0,0},ina=0,kb=0,kf=0; int sq=-1;
  auto enter=[&](const Item&a){ ina=0; if(team>=a.n) return; const int q=a.q+team,s=q/PER,cy=q%PER/RX,cx=q%RX;
    UNROLL
    for(int m=0;m<2;++m){ const int p=(int)fresh(tt/2)+64*m,y=cy*8+p/10-1,x=cx*8+p%10-1; ina|=(U4)(p<100&&y>=0&&x>=0&&y<h&&x<h)<<m; src[m]=lies<CI,WX>(s,h*h,(U4)y*h+x,tt&1); } };
  auto scale=[&](const Item&a){ if(team>=a.n) return; const int s=(a.q+team)/PER; if(s!=sq){ sq=s;                  // a new square: its averages
#pragma unroll 1
      for(int c=tt;c<CI;c+=128){ float r_,m_; finish(Px+((size_t)s*o.G+c/(CI/o.G))*3,o.N,o.cv,o.cm,o.eps,r_,m_); const float q_=r_*o.g[c]; ((float2*)(shm+G::AB))[team*CI+c]=make_float2(q_,__fmaf_rn(q_,-m_,o.b[c])); } } };
  auto shifts=[&](int og){
#pragma unroll 1
    for(int e=t;e<9*NO/4;e+=TH) ask16(S+G::SH+e*16,Sh+og*(9*NO/4)+e); };
  auto askx=[&](int c,U4 to,int og,int run){ if(c<WPX){ const int z=t+c*TH; if((c+1)*TH<=XW/16||z<XW/16) ask16(to+z*16,V+((size_t)og*G::OW+(U4)run*(XW/16)+z)); }
    else if(c<WPX+2){ const int m=c-WPX; if(ina>>m&1) ask16(to+XW+team*G::XC+(tt&1)*1600+(tt/2)*16+m*1024,X+(src[m]+(U4)run*(WX==3?32:2))); } };
  auto askk=[&](int c,U4 to,int og,int run,bool mine,U4*rel){ if(c<WPK){ const int z=t+c*TH; if((c+1)*TH<=KW/16||z<KW/16) ask16(to+z*16,V+((size_t)og*G::OW+NX*(XW/16)+(U4)run*(KW/16)+z)); }
    else if(mine&&c<WPK+6){ const int m=c-WPK,e=m<2?m+4:m-2; if(m==0){ const uint2 f=sh_get2(S+G::TB+tt*32+16); rel[0]=f.x; rel[1]=f.y; } if(m==2){ const uint4 f=sh_get(S+G::TB+tt*32); rel[0]=f.x; rel[1]=f.y; rel[2]=f.z; rel[3]=f.w; }
      const U4 d=to+KW+team*G::KC+(tt&1)*5184+(tt/2)*16+e*1024,out=kf>>(5*e)&31; if(!out) ask16(d,K+((kb+rel[m<2?m:m-2])*(C/8)+(U4)run*2+(tt&1))); else if(!(out&16)) sh_put(d,make_uint4(0,0,0,0)); } };
  // ---- bending this thread's own two places of the inputs that come next: four pieces of eight bytes; stage 0 fetches, 1 works out, 2 puts back
  struct Bend{ float co[4][2]; uint2 v[4]; };
  auto bent=[&](int piece,int stage,U4 at,int run,Bend&e_){ const int u=piece>>1,m=piece&1; const U4 pc=at+XW+team*G::XC+(tt&1)*1600+(tt/2)*16+m*1024+u*8; uint2&v=e_.v[piece];
    if(stage==0){ if(m==0){ const U4 q=S+G::AB+(U4)(team*CI+run*16+(tt&1)*8+u*4)*8; const uint4 c0=sh_get(q),c1=sh_get(q+16); float (&co)[4][2]=e_.co; co[0][0]=__uint_as_float(c0.x); co[0][1]=__uint_as_float(c0.y); co[1][0]=__uint_as_float(c0.z); co[1][1]=__uint_as_float(c0.w); co[2][0]=__uint_as_float(c1.x); co[2][1]=__uint_as_float(c1.y); co[3][0]=__uint_as_float(c1.z); co[3][1]=__uint_as_float(c1.w); } v=sh_get2(pc); }
    if(stage==1){ const U4 x=v.x,y=v.y; const bool in=ina>>m&1; auto f=[&](float x,int k){ return bend<2>(__fmaf_rn(e_.co[k][0],x,e_.co[k][1])); }; v.x=pack<T>(f(lo<T>(x),0),f(hi<T>(x),1)); v.y=pack<T>(f(lo<T>(y),2),f(hi<T>(y),3)); if(!in) v.x=v.y=0; }
    if(stage==2&&(m==0||tt/2<36)) sh_put2(pc,v); };
  // ---- the running answers: two lines of eight places (a line and the fourth one after it), eight answers, a lane's four; an item's leave just before the first products of the next one take their place
  // wq, wog: cell and answers of the item whose sums still lie here (wq < 0: none); find() works out where they go
  float D[4][2*KG][4]; int wq=-1,wog=0; struct Gone{ float m[8],z[3][4]; U4 y,sb[3]; int s,c; }; static const U4 LS=2*(H/16)*(C/8)*16;          // y: where this lane's answers begin, counted in four bytes; LS: from line to line of its class, counted in 16 bytes
  auto find=[&](Gone&v){ const int q=wq,s=q/PER,cy=q%PER/RX,cx=q%RX,sx=b_==0&&cx==0&&i/4==0?0:b_&&cx==RX-1&&i/4==7?2:1; v.s=s; v.c=wog*NO; v.y=(((((U4)s*H+cy*16+a_)*(H/16)+cx)*(C/8)+v.c/8)*16+b_*8+i/4)*4+g; const U4 q_=S+G::SH+(U4)(sx*NO*4+g*16); v.sb[0]=q_+(cy==0&&!a_?0:3)*NO*4; v.sb[1]=q_+3*NO*4; v.sb[2]=q_+(cy==RX-1&&a_?6:3)*NO*4; };
  auto let=[&](int k,int p,Gone&v){ auto get=[&](int e){ const uint4 a=sh_get(v.sb[e]+(U4)k*64); v.z[e][0]=__uint_as_float(a.x); v.z[e][1]=__uint_as_float(a.y); v.z[e][2]=__uint_as_float(a.z); v.z[e][3]=__uint_as_float(a.w); }; if(p==0){ get(0); get(1); } if(p==3) get(2); U4 w[4];
    UNROLL
    for(int f=0;f<2;++f){ const float*const d=D[p][2*k+f],*const s0=v.z[p==0?0:1]+2*f,*const s1=v.z[p==3?2:1]+2*f; const float y[4]={d[0]+s0[0],d[1]+s0[1],d[2]+s1[0],d[3]+s1[1]};
      UNROLL
      for(int e=0;e<4;++e){ const int c=2*f+(e&1); const bool new_=p==0&&e<2; v.m[c]=new_?y[e]:v.m[c]+y[e]; v.m[4+c]=new_?y[e]*y[e]:__fmaf_rn(y[e],y[e],v.m[4+c]); }
      w[2*f]=pack<T>(y[0],y[1]); w[2*f+1]=pack<T>(y[2],y[3]); }
    UNROLL
    for(int e=0;e<4;++e) Y[v.y+((U4)k*32+(p+(e&1)*4)*LS+(e>>1)*16)*4]=w[e]; };
  auto sums=[&](int k,Gone&v){ float*const m=v.m;                               // every lane ends with one of the eight sums, over its column's eight rows
    UNROLL
    for(int n=4;n>0;n>>=1){ const bool up=i&(4*n);
      UNROLL
      for(int e=0;e<n;++e){ const float give=up?m[e]:m[n+e],mine=up?m[n+e]:m[e]; m[e]=mine+__shfl_xor_sync(0xffffffffu,give,4*n); } }
    const U4 z=S+G::TO+(U4)((t>>5)*KG+k)*512+i*16; const uint4 a=sh_get(z); if(i<16){ const U8 q=(((U8)a.y<<32)|a.x)+(U8)fix16(m[0]); sh_put(z,make_uint4((U4)q,(U4)(q>>32),0,0)); } else{ U4 a0=a.x,a1=a.y,a2=a.z; add96(a0,a1,a2,fix32(m[0])); sh_put(z,make_uint4(a0,a1,a2,0)); if(!(m[0]<1073741824.f)) atomicAdd(over+v.s,1); } };
  // these sums into the table of square ts, answers from tc on (ts < 0: there are none); every lane has one number, and leaves nothing
  int ts=-1,tc=0; auto hand=[&](){ if(ts<0) return; for(int k=0;k<KG;++k){ const U4 z=S+G::TO+(U4)((t>>5)*KG+k)*512+i*16; const uint4 a=sh_get(z); I8*const d=P+((U4)ts*C+tc+k*16+(i>>3&1)*8+2*g+(i>>2&1))*3; const U8 q=((U8)a.y<<32)|a.x; if(i<16) atomicAdd((U8*)d,q); else{ atomicAdd((U8*)d+1,(U8)a.x); atomicAdd((U8*)d+2,((U8)a.z<<32)|a.y); } sh_put(z,make_uint4(0,0,0,0)); } };
  for(int k=0;k<KG;++k) sh_put(S+G::TO+(U4)((t>>5)*KG+k)*512+i*16,make_uint4(0,0,0,0));
  // ---- a turn: the products of 16 inputs, and everything else in slices between the matrix instructions: asking for the inputs after the next ones, bending the next ones
  // KIND: 0 no cell of its own, 1 inputs from below, 2 from across. FIRST: the answers begin; OLD: those of the item before leave. ASK: 1 inputs from below, 2 from across, run `ar` of answers og; BEND: run br. next: they belong to the next item, if there is one
  U4 at0=S; auto then_=[&](U4 a){ return a==S+2*G::BUF?S:a+G::BUF; }; static const int QX=4*KG,QA=QX-4; const int lj=i>>3,lr=i&7;
  auto turn=[&](auto kind_,auto first_,auto old_,auto ask_,auto bend_,int og,int ar,int br,bool next){ static const int KIND=decltype(kind_)::v,ASK=decltype(ask_)::v; static const bool FIRST=decltype(first_)::v,OLD=decltype(old_)::v,BEND=decltype(bend_)::v;
    T_(0) __syncthreads(); T_(1) const U4 at1=then_(at0),at2=then_(at1); U4 rel[4]; Bend e_; Gone v; if(OLD){ find(v); if(v.s!=ts||v.c!=tc){ hand(); ts=v.s; tc=v.c; } }
    auto slice=[&](int q){ static const int NA=ASK==1?WPX+2:WPK+6; if(ASK&&q<QA){ if(next){
          UNROLL
          for(int s=0;s<NA;++s) if(s*QA/NA==q){ if(ASK==1) askx(s,at2,og,ar); else askk(s,at2,og,ar,KIND>0,rel); } } }
      if(q==QA-1) asked(); if(q==QA) here<1>(); if(BEND&&next&&q>=QA&&q<QX)
        UNROLL
        for(int w=0;w<3;++w) bent(q-QA,w,at1,br,e_); };
    if(KIND==0){ if(OLD)
        UNROLL
        for(int k=0;k<KG;++k){
          UNROLL
          for(int p=0;p<4;++p) let(k,p,v);
          sums(k,v); }
      UNROLL
      for(int q=0;q<QX;++q) slice(q); }
    if(KIND==1){ U4 a[2][5][4],b[2][4]; const U4 pa=at0+(U4)(XW+team*G::XC+(lj>>1)*1600+((lj&1)*40+lr+a_*10+b_)*16),wb=at0+(U4)((tt>>5)*(KG*4*512)+i*16); auto quad=[&](int d,int n){ grid4(a[d][n],pa+(U4)(n*10+d)*16); }; auto weights=[&](int e){ grid4(b[e&1],wb+(U4)e*512); };
      // 2 x 2 places below. A grid of lines (n, n+4) serves both lines of answers that need it
      UNROLL
      for(int n=0;n<4;++n){ quad(0,n); if(n==0) weights(0); }
      UNROLL
      for(int e=0;e<4*KG;++e){ const int k=e>>2,d=e>>1&1,dy=e&1; slice(e); if(e+1<4*KG) weights(e+1); if(e==0){ quad(0,4); quad(1,0); quad(1,1); } if(e==1){ quad(1,2); quad(1,3); quad(1,4); }
        UNROLL
        for(int p=0;p<4;++p)
          UNROLL
          for(int f=0;f<2;++f){ if(FIRST&&(e&3)==0){ if(OLD&&f==0) let(k,p,v); mma0<T>(D[p][2*k+f],a[d][p+dy],b[e&1]+2*f); } else mma<T>(D[p][2*k+f],a[d][p+dy],b[e&1]+2*f); }
        if(OLD&&(e&3)==1) sums(k,v); } }
    if(KIND==2){ U4 a[5][4],c[4][4],b[2][4]; const U4 pa=at0+(U4)(KW+team*G::KC+(lj>>1)*5184+((lj&1)*144+lr+a_*18)*16),wb=at0+(U4)i*16; auto col=[&](int l){ const int q=b_+l; return (U4)((q&1?9:0)+q/2)*16; }; auto weights=[&](int e){ grid4(b[e&1],wb+(U4)e*512); }; U4 pl=pa+col(0);
      // 3 x 3 places across, columns outside; the lines above and below the answers' own are the same ones, those between come last
      UNROLL
      for(int n=0;n<4;++n){ grid4(a[n],pl+(U4)n*576); if(n==0) weights(0); }
      UNROLL
      for(int e=0;e<9*KG;++e){ const int l=e/(3*KG),j=e/KG%3,k=e%KG; slice(e); if(e+1<9*KG) weights(e+1); if(e==3*KG*l){ if(l) pl=pa+col(l); grid4(a[4],pl+4*576); }
        if(j<2){ const int q=j*KG+k-1;
          UNROLL
          for(int n=0;n<4;++n) if(n*(2*KG-1)/4==q) grid4(c[n],pl+(U4)(n*576+288)); }
        else if(l<2){
          UNROLL
          for(int n=0;n<4;++n) if(n*KG/4==k) grid4(a[n],pa+col(l+1)+(U4)n*576); }
        UNROLL
        for(int p=0;p<4;++p)
          UNROLL
          for(int f=0;f<2;++f) mma<T>(D[p][2*k+f],j==2?c[p]:a[p+j],b[e&1]+2*f); } }
    at0=at1; };
  // ---- the start: shifts, the first two runs' inputs, averages of the first square; then item by item
  shifts(it.og); enter(it); scale(it); {
    UNROLL
    for(int s=0;s<WPX+2;++s) askx(s,S,it.og,0); asked();
    UNROLL
    for(int s=0;s<WPX+2;++s) askx(s,S+G::BUF,it.og,1); asked(); here<1>(); __syncthreads(); Bend e_;
    UNROLL
    for(int s=0;s<4;++s)
      UNROLL
      for(int n=0;n<3;++n) bent(s,n,S,0,e_); }
  auto item=[&](auto kind_,const Item&nx){ static const bool M=decltype(kind_)::v; const int og=it.og; const bool more=nx.n>0; typedef Int<0> N0; typedef Int<1> N1; typedef Int<2> N2; const Int<M?1:0> below; const Int<M?2:0> across;
    if(wq>=0) turn(below,N1(),N1(),N1(),N1(),og,2,1,true); else turn(below,N1(),N0(),N1(),N1(),og,2,1,true);
#pragma unroll 1
    for(int r=1;r<NX-2;++r) turn(below,N0(),N0(),N1(),N1(),og,r+2,r+1,true);
    if(M){ const int q=it.q+team,s=q/PER,cy=q%PER/RX,cx=q%RX; kb=(U4)((s*H+cy*16)*H+cx*16); kf=sh_4(S+G::TB+tt*32+24)&((U4)((cy==0)|(cy==RX-1)<<1|(cx==0)<<2|(cx==RX-1)<<3|16)*0x02108421u); } shifts(og);          // the answers before have left: the shifts for these
    turn(below,N0(),N0(),N2(),N1(),og,0,NX-1,true); turn(below,N0(),N0(),N2(),N0(),og,1,0,true);
#pragma unroll 1
    for(int r=2;r<G::NK;++r) turn(across,N0(),N0(),N2(),N0(),og,r,0,true);
    if(more) enter(nx); turn(across,N0(),N0(),N1(),N0(),nx.og,0,0,more); if(more) scale(nx); turn(across,N0(),N0(),N1(),N1(),nx.og,1,0,more); wq=M?it.q+team:-1; wog=og; };
  for(;;){ const Item nx=after(it); if(team<it.n) item(Int<1>(),nx); else item(Int<0>(),nx); if(nx.n<=0) break; it=nx; }
  if(wq>=0){ Gone v; find(v); if(v.s!=ts||v.c!=tc){ hand(); ts=v.s; tc=v.c; }
    UNROLL
    for(int k=0;k<KG;++k){
      UNROLL
      for(int p=0;p<4;++p) let(k,p,v);
      sums(k,v); } }
  hand(); T_(2) }
extern "C" int climbx(ST q,int half,int B,int h,int CI,int C,int G,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,const void*Sh,const void*K,void*S,I8*P,int*over){ if(!q&&!X) return 81; if(!(half&1)||(half&6)||CI%G) return -1; const Norm o=norm_(G,(I8)h*h,CI,eps,g,b); const bool six=half&8;
#define CLIMB(I,O,L,N,M,W) { typedef Plan<I,O,L,N,M> R; static_assert(R::ALL<=163840,"shared memory"); return launch(climb<HF,R,W>,min(units(),B*(L/8)*(L/8)*R::OG),R::TH,R::ALL,q,B,o,(const uint4*)X,Px,(const uint4*)V,(const uint4*)Sh,(const uint4*)K,(U4*)S,P,over); }
#define LEVEL(I,O,L,N,M) if(CI==I&&C==O&&h==L){ if(!six) CLIMB(I,O,L,N,M,0) if(L%16==0) CLIMB(I,O,L,N,M,(L%16==0?3:0)) }
#ifdef EMU
  LEVEL(320,256,24,64,2) LEVEL(256,128,16,64,2) LEVEL(128,64,16,64,2) LEVEL(128,64,48,64,2) LEVEL(64,32,16,32,2) LEVEL(64,32,24,32,2)
#else
  LEVEL(320,256,24,64,2) LEVEL(256,128,48,64,2) LEVEL(128,64,96,64,2) LEVEL(64,32,192,32,2)
#endif
  return -1; }
