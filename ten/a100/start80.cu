// The start of the planar net for Ampere cards (A100: sm_80). The first convolution (one number a place and layer in, 16 out) is cheap on the matrix units, so it is worked out wherever it is needed and never written to the card's memory:
//   alone: only its averages.   two: once more, averaged and bent in 32-bit floats, rounded once, and at once through the second convolution (16 -> 16, 3 layers deep), whose answers are written and averaged.
// On these cards a matrix instruction works on registers: every warp keeps the running answers of its places in registers and does everything itself.
// Averages: 32-bit float sums over a small chunk that depends on the place in the square only, then whole numbers, so a square gives the same whatever stands beside it.
#include "ampere.h"
// ---- the first convolution on the matrix units: for 16 places and one layer of answers z the 27 numbers it needs lie in two matrices of 16 x 16. The picture's numbers lie in shared memory as words of two layers (word j: numbers 2j and 2j+1, number 0 is a zero, number z+1 is layer z), one plane a word, one word a place,
// XS words a line (21, 42: then the 32 words a warp reads at a time come from 32 different banks). Of a neighbour's three numbers z, z+1, z+2 two lie in one word, the third is half a word: nine whole words and five words put together of two halves are 14 of the 16 pairs a row holds.
static const int NX=10;
struct Pick{ U4 p[6],a,b; };                                                    // six addresses, to which a place's own is added; how the halves are put together
struct Near{ U4 o[6]; int g; };
DEV Near nears(int g,int XS){ Near n; n.g=g; auto at=[&](int q){ return (U4)((q/3)*XS+q%3)*4; }; n.o[0]=at(g); n.o[1]=at(g+4); n.o[2]=at(g?2*(g-1):8); n.o[3]=at(g?2*(g-1)+1:8); n.o[4]=at(g?8:6); n.o[5]=at(g?8:7); return n; }
DEV Pick picks(const Near&n,U4 xb,U4 plane,int z){ Pick k; const int odd=z&1; const U4 full=xb+(U4)((z>>1)+odd)*plane,half=xb+(U4)((z>>1)+1-odd)*plane,third=n.g?half:full; k.p[0]=full+n.o[0]; k.p[1]=full+n.o[1]; k.p[2]=third+n.o[2]; k.p[3]=third+n.o[3]; k.p[4]=half+n.o[4]; k.p[5]=half+n.o[5]; k.b=odd?0x7632u:0x5410u; k.a=n.g?k.b:0x3210u; return k; }
// the lane's share of both matrices for the places r (h=0) and r+8 (h=1), whose own addresses are x0 and x1
DEV void rows27(U4 a[2][4],const Pick&k,U4 x0,U4 x1){
  UNROLL
  for(int h=0;h<2;++h){ const U4 x=h?x1:x0; a[0][h]=sh_4(k.p[0]+x); a[0][h+2]=sh_4(k.p[1]+x); const U4 u=sh_4(k.p[2]+x),v=sh_4(k.p[3]+x),s=sh_4(k.p[4]+x),t=sh_4(k.p[5]+x); a[1][h]=pick_(u,v,k.a); a[1][h+2]=pick_(s,t,k.b); } }
// ---- the averages of the first convolution alone. A block: four warps, a region of 16 lines x 32 places, a warp has four lines of it; the next region's numbers come in while this one is worked on
static const int AY=16,AX=32,AS=42,AP=(AY+2)*AS*4,AB=NX*AP,AW=4*512,AALL=2*AB+AW,ATH=128;
template<class T> __global__ void __launch_bounds__(ATH,2) alone(Begin l,int G,const U4*__restrict__ X,const uint4*__restrict__ V,I8*__restrict__ P,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),NR=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)-i0; const U4 S=where(shm),W=S+2*AB; if(NR<=0) return; Spot at=spot(l,i0,AY,AX),nx=at;
  auto ask=[&](U4 to){ for(int c=t;c<(AY+2)*(AX+2);c+=ATH){ const int y=c/(AX+2),x=c%(AX+2),yy=nx.y+y-1,xx=nx.x+x-1; const bool in=yy>=0&&xx>=0&&yy<l.H&&xx<l.W; const U4*const from=X+((size_t)((U4)nx.s*l.H+yy)*l.W+xx)*12; const U4 d=to+(U4)(y*AS+x)*4;
      UNROLL
      for(int j=0;j<NX;++j) if(in) ask4(d+j*AP,from+j); else put_4(d+j*AP,0); } on(l,nx,AY,AX); };
  for(int c=t;c<AW/16;c+=ATH) ask16(W+c*16,V+c); ask(S); asked(); const Near n=nears(g,AS);
  for(int j=0;j<NR;++j){ here<0>(); __syncthreads(); if(j+1<NR){ ask(S+(~j&1)*AB); asked(); } const U4 xb=S+(j&1)*AB+(U4)(w*4*AS+r)*4; float m[4]={0,0,0,0},q[4]={0,0,0,0};
    for(int z=0;z<l.D;++z){ const Pick k=picks(n,xb,AP,z); U4 b[2][4]; grid4(b[0],W+(z&1)*1024+i*16); grid4(b[1],W+(z&1)*1024+512+i*16);
      UNROLL
      for(int half=0;half<2;++half){ float c[4][2][4]; U4 a[4][2][4];
        UNROLL
        for(int u=0;u<4;++u){ const U4 x=(U4)(u*AS+half*16)*4; rows27(a[u],k,x,x+32); }
        UNROLL
        for(int e=0;e<2;++e)
          UNROLL
          for(int u=0;u<4;++u)
            UNROLL
            for(int h=0;h<2;++h) if(e==0) mma0<T>(c[u][h],a[u][0],b[0]+2*h); else mma<T>(c[u][h],a[u][1],b[1]+2*h);
        UNROLL
        for(int u=0;u<4;++u)
          UNROLL
          for(int h=0;h<2;++h)
            UNROLL
            for(int v=0;v<4;++v){ const float f=c[u][h][v]; const int e=2*h+(v&1); m[e]+=f; q[e]=__fmaf_rn(f,f,q[e]); } } }
    UNROLL
    for(int e=0;e<4;++e){
      UNROLL
      for(int k=4;k<32;k*=2){ m[e]+=__shfl_xor_sync(0xffffffffu,m[e],k); q[e]+=__shfl_xor_sync(0xffffffffu,q[e],k); } if(i<4) hand_sum(P+(size_t)at.s*G*3,G,16,8*(e>>1)+2*g+(e&1),m[e],q[e],over+at.s); }
    on(l,at,AY,AX); } }
// ---- both convolutions, 17 layers. One block a unit, twelve warps. Two teams of four warps multiply for the second convolution, each its own region of 16 lines x 16 places; four warps (one in every quarter of the unit) work out the first convolution for both teams in turn.
// The first convolution is wanted on one place more on every side: a box of 18 x 18 entries. Its layers, averaged, bent and rounded, go into a ring of three a team; the second convolution takes them one after the other: a layer of input goes to three layers of answers, whose running sums a warp keeps in registers (4 x 16 places, 16 outputs).
// The two warps of a quarter that multiply need the matrix unit at different moments: while one adds up and writes a layer of answers, the other has it for itself.
// Y: a layer after the other, places in eights, (B*17, H, W/8, 2, 8 places, 8 channels): what a warp has of 8 places and 8 channels is one line of 128 bytes, so nothing has to be swapped; and places side by side still lie side by side for the depth mix
static const int ZL=17,RY=16,RX=16,BS=18,EN=BS*BS,HP=EN*16,LB=2*HP,XS=21,XL=20,XP=XL*XS*4,TW2=9*3*512,TW1=4*512,TTH=384,NRING=3,TEAM=NRING*LB+2*NX*XP,TX_=TW2+TW1,TALL=TX_+2*TEAM+2*128;
template<class T,int ACT> __global__ void __launch_bounds__(TTH,1) two(Begin l,Norm o,int G1,const U4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4,HW=l.H*l.W; const U4 S=where(shm); T0_
  auto from_=[&](int team){ return (int)((I8)(blockIdx.x*2+team)*l.items/(gridDim.x*2)); };
  // bells: layer n of a team is there (n%3), layer n has been used
  auto there=[](int team,int k){ return 1+team*6+k; }; auto used=[](int team,int k){ return 4+team*6+k; };
  for(int c=t;c<(TW2+TW1)/16;c+=TTH) ask16(S+c*16,V+c); asked(); here<0>(); __syncthreads();
  if(w<8){ const int team=w/4,me=w%4,i0=from_(team),NR=from_(team+1)-i0; if(NR<=0) return; Spot at=spot(l,i0,RY,RX); const U4 Q=S+TX_+team*TEAM;
    // a layer of input (z%3 = R) through the second convolution, into the layers of answers z-1, z, z+1 (K = 0, 1, 2), which lie in the places z%3 of the running sums
    float C[3][4][2][4],m[4]={0,0,0,0},q[4]={0,0,0,0}; const U4 pl=(U4)((i>>3&1)*8+i%8)*16+(U4)(i>>4)*HP+(U4)(me*4*BS*16);
    auto second=[&](auto r_,auto k0_,auto k1_,U4 from){ static const int R=decltype(r_)::v,K0=decltype(k0_)::v,K1=decltype(k1_)::v,NK=K1-K0; U4 a[2][4][4],b[2][4]; const U4 p=from+pl,v=S+i*16;
      auto places=[&](int d){
        UNROLL
        for(int u=0;u<4;++u) grid4(a[d&1][u],p+(U4)((u+d/3)*BS+d%3)*16); };
      auto weights=[&](int e){ grid4(b[e&1],v+(U4)(e/NK*3+K0+e%NK)*512); };         // e: the e-th of the 9 x NK pieces
      places(0); weights(0);
      UNROLL
      for(int d=0;d<9;++d)
        UNROLL
        for(int k=K0;k<K1;++k){ const int e=d*NK+k-K0; const bool first_=d==0&&(k==2||K0==1); if(e+1<9*NK) weights(e+1); if(k==K1-1&&d<8) places(d+1);
          UNROLL
          for(int h=0;h<2;++h)
            UNROLL
            for(int u=0;u<4;++u) if(first_) mma0<T>(C[(R+2+k)%3][u][h],a[d&1][u],b[e&1]+2*h); else mma<T>(C[(R+2+k)%3][u][h],a[d&1][u],b[e&1]+2*h); } };
    // a finished layer of answers: added up, rounded once, written
    U4*yp=nullptr; const size_t yl=(size_t)l.W*8,yz=(size_t)HW*8;
    auto leave=[&](auto r_){ static const int R=decltype(r_)::v; U4*y=yp;
      UNROLL
      for(int u=0;u<4;++u){
        UNROLL
        for(int h=0;h<2;++h)
          UNROLL
          for(int e=0;e<2;++e){ const float f=C[R][u][h][2*e],f1=C[R][u][h][2*e+1]; m[2*h]+=f; m[2*h+1]+=f1; q[2*h]=__fmaf_rn(f,f,q[2*h]); q[2*h+1]=__fmaf_rn(f1,f1,q[2*h+1]); y[h*32+e*64]=pack<T>(f,f1); }
        y+=yl; } yp+=yz; };
    auto place=[&](){ yp=(U4*)Y+(size_t)(at.s*ZL)*HW*8+(size_t)((at.y+4*me)*l.W+at.x)*8+r*4+g; }; place();
    U4 now=Q; int k3=0; const int N=NR*ZL;
    for(int j=0,n=0;j<NR;++j){
      auto turn=[&](auto r_,int z){ static const int R=decltype(r_)::v; T_(0) bell_wait(there(team,k3),256); T_(1)
        if(R==0&&z==0) second(r_,Int<1>(),Int<3>(),now); else if(R==(ZL-1)%3&&z==ZL-1) second(r_,Int<0>(),Int<2>(),now); else second(r_,Int<0>(),Int<3>(),now); T_(2)
        if(n+NRING<N) bell_ring(used(team,k3),256); if(z>0) leave(Int<(R+2)%3>()); if(R==(ZL-1)%3&&z==ZL-1) leave(r_); T_(3) ++n; now+=LB; if(++k3==NRING) k3=0,now=Q; };
      for(int z=0;z<ZL;++z){ const int k=z%3; if(k==0) turn(Int<0>(),z); else if(k==1) turn(Int<1>(),z); else turn(Int<2>(),z); }
      UNROLL
      for(int e=0;e<4;++e){
        UNROLL
        for(int k=4;k<32;k*=2){ m[e]+=__shfl_xor_sync(0xffffffffu,m[e],k); q[e]+=__shfl_xor_sync(0xffffffffu,q[e],k); } if(i<4) hand_sum(P+(size_t)at.s*G1*3,G1,16,8*(e>>1)+2*g+(e&1),m[e],q[e],over+at.s); m[e]=q[e]=0; }
      on(l,at,RY,RX); place(); } }
  else{ const int me=w-8,tp=t-256; struct Side{ int N; Spot ax,nx; U4 ring,xb; int sq; U4 mask; bool edge; float a[4],b[4],c[4]; } d_[2];
    // the entries of the box a lane works on: 16 a turn, five turns a warp and one more (the last four entries) for the first warp
    const Near n=nears(g,XS); U4 xa[6][2]; const U4 ea=(U4)(256*me+16*r+4*g);
    UNROLL
    for(int k=0;k<6;++k)
      UNROLL
      for(int h=0;h<2;++h){ int e=16*(me+4*k)+r+8*h; if(e>=EN) e=0; xa[k][h]=(U4)(e/BS*XS+e%BS)*4; }
    // a region's numbers of the picture, with two places more on every side
    auto ask=[&](Side&d,U4 to){ for(int c=tp;c<XL*XL;c+=128){ const int y=c/XL,x=c%XL,yy=d.ax.y+y-2,xx=d.ax.x+x-2; const bool in=yy>=0&&xx>=0&&yy<l.H&&xx<l.W; const U4*const from=X+((size_t)((U4)d.ax.s*l.H+yy)*l.W+xx)*12; const U4 e=to+(U4)(y*XS+x)*4;
        UNROLL
        for(int j=0;j<NX;++j) if(in) ask4(e+j*XP,from+j); else put_4(e+j*XP,0); } on(l,d.ax,RY,RX); asked(); };
    // a new region: which entries lie in the picture; in a new square the averages' coefficients
    auto enter=[&](Side&d,int team){ here<0>(); bell_wait(13,128); if(d.nx.s!=d.sq){ float2*const sh=(float2*)(shm+TX_+2*TEAM)+team*16; for(int g_=tp;g_<o.G;g_+=128){ float u,v; finish(Px+((size_t)d.nx.s*o.G+g_)*3,o.N,o.cv,o.cm,o.eps,u,v); sh[g_]=make_float2(u,v); } bell_wait(13,128);
        UNROLL
        for(int e=0;e<4;++e){ float a,b; line(sh,o,16/o.G,8*(e>>1)+2*g+(e&1),a,b); d.a[e]=a; d.b[e]=b; } bell_wait(13,128); d.sq=d.nx.s; }
      d.edge=d.nx.y==0||d.nx.x==0||d.nx.y+RY==l.H||d.nx.x+RX==l.W; d.mask=0; if(d.edge)
        for(int k=0;k<6;++k) for(int h=0;h<2;++h){ const int e=16*(me+4*k)+r+8*h,y=d.nx.y-1+e/BS,x=d.nx.x-1+e%BS; if(y>=0&&x>=0&&y<l.H&&x<l.W) d.mask|=1u<<(2*k+h); } on(l,d.nx,RY,RX); };
    // a layer of the first convolution, averaged and bent, into a place of the ring
    auto first=[&](const Side&d,int z,U4 XB,U4 to){ const Pick k=picks(n,XB,XP,z); U4 b[2][4]; grid4(b[0],S+TW2+(z&1)*1024+i*16); grid4(b[1],S+TW2+(z&1)*1024+512+i*16);
      auto turns=[&](auto k0_,auto k1_){ static const int K0=decltype(k0_)::v,K1=decltype(k1_)::v,N=K1-K0; U4 a[N][2][4]; float c[N][2][4];
        UNROLL
        for(int u=0;u<N;++u) rows27(a[u],k,xa[K0+u][0],xa[K0+u][1]);
        UNROLL
        for(int e=0;e<2;++e)
          UNROLL
          for(int u=0;u<N;++u)
            UNROLL
            for(int h=0;h<2;++h) if(e==0) mma0<T>(c[u][h],a[u][0],b[0]+2*h); else mma<T>(c[u][h],a[u][1],b[1]+2*h);
        UNROLL
        for(int u=0;u<N;++u)
          UNROLL
          for(int h=0;h<2;++h)                                                  // h: place r or r+8
            UNROLL
            for(int s=0;s<2;++s){ const float p=__fmaf_rn(d.a[2*s],c[u][s][2*h],d.b[2*s]),q=__fmaf_rn(d.a[2*s+1],c[u][s][2*h+1],d.b[2*s+1]); U4 f=pack<T>(bend<ACT>(p),bend<ACT>(q)); if(d.edge) f=d.mask>>(2*(K0+u)+h)&1?f:0;
              const U4 d_=to+ea+(K0+u)*1024+h*128+s*HP; if(K0+u<5||(h==0&&r<4)) put_4(d_,f); } };
      turns(Int<0>(),Int<3>()); turns(Int<3>(),Int<5>()); if(me==0) turns(Int<5>(),Int<6>()); };
    int most=0;
    UNROLL
    for(int team=0;team<2;++team){ Side&d=d_[team]; const int i0=from_(team),NR=from_(team+1)-i0; d.N=NR*ZL; d.ax=d.nx=spot(l,i0,RY,RX); d.ring=S+TX_+team*TEAM; d.xb=d.ring+NRING*LB; d.sq=-1; if(NR>0) ask(d,d.xb); most=max(most,d.N); }
    for(int n_=0,j=0,z=0,k3=0;n_<most;++n_){
      UNROLL
      for(int team=0;team<2;++team){ Side&d=d_[team]; if(n_>=d.N) continue; T_(8) if(z==0) enter(d,team); if(n_>=NRING) bell_wait(used(team,k3),256); T_(9)
        if(z==NRING&&(j+1)*ZL<d.N) ask(d,d.xb+(~j&1)*NX*XP);                      // by now all are through with the region before this one
        first(d,z,d.xb+(j&1)*NX*XP,d.ring+k3*LB); settled(); bell_ring(there(team,k3),256); T_(10) }
      if(++z==ZL) z=0,++j; if(++k3==NRING) k3=0; } } }
// ---- the depth of the planar net: 17 layers of 16 channels, averaged and bent (LeakyReLU); one weighted sum of the channels says how much a layer counts (softmax over the layers); out: the weighted mean and the largest value of every channel.
// Two threads a place, 8 channels each, layer after layer, so nothing has to be kept but the sums. Weights of layers are taken against layer 0; if one is more than e^60 times larger, the places of that warp are done once more against the largest
// The numbers come straight into shared memory, three groups of about six layers ahead, so memory is always busy whatever the threads do
DEV float with_partner(float g){ return g+__shfl_xor_sync(0xffffffffu,g,1); }
#ifndef MW
#define MW 8
#endif
#ifndef MR
#define MR 4
#endif
static const int MT=MW*32,MRING=MR*6*MT*16,MALL=MRING+128+128;
template<class T> __global__ void __launch_bounds__(MT,1) mix(int HW,int items,const uint4*__restrict__ X,const I8*__restrict__ P,Norm o,const float*__restrict__ w,float wb,uint4*__restrict__ Y){
  SHM(shm) float2*const sh=(float2*)(shm+MRING); float*const ab=(float*)(sh+16); static const int DD=17,MP=MT/2; const int t=threadIdx.x,c0=t%2*8,per=HW/MP,i0=(int)((I8)blockIdx.x*items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*items/gridDim.x); const size_t st=(size_t)HW*2; float A[8],E[8],V[8]; int sq=-1; if(i0>=i1) return;
  UNROLL
  for(int k=0;k<8;++k) V[k]=w[c0+k];
  int s=i0/per,p=i0%per*MP,sa=s,pa=p,ia=i0,ga=0,q=0; const int mine=t/16*16+t%2*8+t/2%8; const uint4*const X0=X+mine; const U4 ring=where(shm)+mine*16;      // a line of memory lands as a line in shared memory (other orders cost a quarter more time)
  auto ask=[&](){ if(ia<i1){ const uint4*const x=X0+((size_t)sa*DD*HW+pa)*2+(size_t)(6*ga)*st; const U4 to=ring+(q%MR)*(6*MT*16);
      UNROLL
      for(int k=0;k<6;++k) if(k<5||ga<2) ask16(to+k*(MT*16),x+k*st);
      if(++ga==3){ ga=0; ++ia; pa+=MP; if(pa==HW) pa=0,++sa; } } asked(); ++q; };
  float S[8],M[8],Z,ref=0,top;
  auto clear=[&](){ Z=0; top=-1e30f;
    UNROLL
    for(int k=0;k<8;++k) S[k]=0,M[k]=-1e30f; };
  auto layer=[&](const uint4&c,bool first){ const U4 c4[4]={c.x,c.y,c.z,c.w}; float f[8],g=t%2?0.f:wb;
    UNROLL
    for(int k=0;k<4;++k){ f[2*k]=__fmaf_rn(A[2*k],lo<T>(c4[k]),E[2*k]); f[2*k+1]=__fmaf_rn(A[2*k+1],hi<T>(c4[k]),E[2*k+1]); }
    UNROLL
    for(int k=0;k<8;++k){ f[k]=bend<2>(f[k]); g=__fmaf_rn(V[k],f[k],g); }
    g=with_partner(g); if(first) ref=g; top=fmaxf(top,g); const float e=two((g-ref)*1.44269504f); Z+=e;
    UNROLL
    for(int k=0;k<8;++k){ S[k]=__fmaf_rn(e,f[k],S[k]); M[k]=fmaxf(M[k],f[k]); } };
  UNROLL
  for(int k=1;k<MR;++k) ask();
  for(int it=i0;it<i1;++it){ if(s!=sq){ __syncthreads(); all_groups(sh,P,o,s); __syncthreads(); if(t<16) line(sh,o,16/o.G,t,ab[t],ab[16+t]); __syncthreads(); sq=s;
      UNROLL
      for(int k=0;k<8;++k) A[k]=ab[c0+k],E[k]=ab[16+c0+k]; }
    clear();
    UNROLL
    for(int g=0;g<3;++g){ const U4 from=ring+((q-(MR-1))%MR)*(6*MT*16); here<MR-2>(); ask();
      UNROLL
      for(int k=0;k<6;++k) if(k<5||g<2) layer(sh_get(from+k*(MT*16)),g==0&&k==0); }
    if(__any_sync(0xffffffffu,!(top-ref<60.f))){ const uint4*const y=X0+((size_t)s*DD*HW+p)*2; ref=top; clear(); for(int z=0;z<DD;++z) layer(y[z*st],false); }
    const float r=1.f/Z; uint4*const u=Y+((size_t)s*HW+p+t/2)*4+t%2; u[0]=make_uint4(pack<T>(S[0]*r,S[1]*r),pack<T>(S[2]*r,S[3]*r),pack<T>(S[4]*r,S[5]*r),pack<T>(S[6]*r,S[7]*r)); u[2]=make_uint4(pack<T>(M[0],M[1]),pack<T>(M[2],M[3]),pack<T>(M[4],M[5]),pack<T>(M[6],M[7])); p+=MP; if(p==HW) p=0,++s; }
  here<0>(); }
// ---- 32 -> 32 channels, 3x3, on the full grid (the convolution after the depth mix and the two of the first stage): x averaged and bent (ACT 2) or as it is (0), the answers written and averaged.
// One block a unit, twelve warps, as in `two`: two teams of four warps multiply, each its own region of 16 x 16 places; four warps fetch and bend for both teams, a lane 16 bytes at a time and always its own. A team has three boxes of 18 x 18 entries: one is being multiplied, one bent, one filled.
// Layouts of x and y: channels last; blocks of 16 channels; or places in eights, (B, H, W/8, 4, 8 places, 8 channels), where what a warp has of 8 places and 8 channels is one line of 128 bytes
static const int SR=16,SS=18,SN=SS*SS,SP=SN*16,SB=4*SP,SW=2*9*1024,SBOX=3,SC=2,STAB=4*32*24,SA_=SW+2*SBOX*SB,SALL=SA_+2*STAB+64*4*2+32*8*2;
// where 16 bytes (channels 8c..8c+7 of place q of square s) lie; way 0 channels last, 1 blocks of 16 channels, 2 places in eights
DEV size_t lies(int way,int s,U4 HW,U4 q,int c){ return way==2?((size_t)s*HW+(q&~7u))*4+(U4)c*8+(q&7):way==1?((size_t)(s*2+c/2)*HW+q)*2+c%2:((size_t)s*HW+q)*4+c; }
template<class T,int ACT> __global__ void __launch_bounds__(384,1) same(Begin l,Norm o,int G1,int wx,int wy,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4; const U4 S=where(shm),HW=(U4)l.H*l.W; T0_
  // a team's regions begin and end with a chunk of SC regions of a line, over which its sums run before they are rounded
  const int nc=(l.rx+SC-1)/SC; auto from_=[&](int team){ const int c=(int)((I8)(blockIdx.x*2+team)*(l.B*l.ry*nc)/(gridDim.x*2)); return c/nc*l.rx+c%nc*SC; };
  auto there=[](int team,int k){ return 1+team*6+k; }; auto used=[](int team,int k){ return 4+team*6+k; };
  for(int c=t;c<SW/16;c+=384) ask16(S+c*16,V+c); asked(); here<0>(); __syncthreads();
  if(w<8){ const int team=w/4,me=w%4,i0=from_(team),NR=from_(team+1)-i0; if(NR<=0) return; Spot at=spot(l,i0,SR,SR); const U4 Q=S+SW+team*SBOX*SB; I8*const tot=(I8*)(shm+SA_+team*STAB)+(me*32)*3; const bool g1=g&1,g2=g&2;
    float C[4][4][4],m[8]={0,0,0,0,0,0,0,0},q[8]={0,0,0,0,0,0,0,0}; const U4 pl=(U4)((i>>3&1)*8+i%8)*16+(U4)(i>>4)*SP+(U4)(me*4*SS*16); auto channel=[&](int e){ return 8*(e>>1)+2*g+(e&1); };
    if(i<4) for(int e=0;e<8;++e) for(int k=0;k<3;++k) tot[channel(e)*3+k]=0;
    auto multiply=[&](U4 from){ U4 x[2][4][4],b[2][4]; const U4 p=from+pl,v=S+i*16;
      auto places=[&](int d){ const int n=d%9;
        UNROLL
        for(int u=0;u<4;++u) grid4(x[d&1][u],p+(U4)(d/9)*(2*SP)+(U4)((u+n/3)*SS+n%3)*16); };
      auto weights=[&](int e){ grid4(b[e&1],v+(U4)e*512); };
      places(0); weights(0);
      UNROLL
      for(int d=0;d<18;++d)
        UNROLL
        for(int k=0;k<2;++k){ const int e=d*2+k; if(e+1<36) weights(e+1); if(k==1&&d<17) places(d+1);
          UNROLL
          for(int h=0;h<2;++h)
            UNROLL
            for(int u=0;u<4;++u) if(d==0) mma0<T>(C[u][2*k+h],x[d&1][u],b[e&1]+2*h); else mma<T>(C[u][2*k+h],x[d&1][u],b[e&1]+2*h); } };
    // the answers: added up, rounded once, written
    auto leave=[&](){ const U4 q0=(U4)(at.y+4*me)*l.W+at.x+r;
      UNROLL
      for(int u=0;u<4;++u){ U4 z[2][4]; const U4 to=q0+(U4)u*l.W;               // z[place r or r+8][half]
        UNROLL
        for(int h=0;h<4;++h)
          UNROLL
          for(int e=0;e<2;++e){ const float f=C[u][h][2*e],f1=C[u][h][2*e+1]; m[2*h]+=f; m[2*h+1]+=f1; q[2*h]=__fmaf_rn(f,f,q[2*h]); q[2*h+1]=__fmaf_rn(f1,f1,q[2*h+1]); z[e][h]=pack<T>(f,f1); }
        if(wy==2){ U4*const y=(U4*)(Y+lies(2,at.s,HW,to-r,0))+r*4+g;
          UNROLL
          for(int e=0;e<2;++e)
            UNROLL
            for(int h=0;h<4;++h) y[e*128+h*32]=z[e][h]; }
        else
          UNROLL
          for(int k=0;k<2;++k){ U4 d[4]; const bool yb=wy==1;                   // channels last: a place's four halves; blocks: two places' two halves
            UNROLL
            for(int e=0;e<4;++e) d[e]=yb?z[e>>1][2*k+(e&1)]:z[k][e];
            swap4(d,g1,g2); Y[yb?lies(1,at.s,HW,to+8*(g>>1),2*k+(g&1)):lies(0,at.s,HW,to+8*k,g)]=make_uint4(d[0],d[1],d[2],d[3]); } } };
    for(int j=0,k=0;j<NR;++j){ T_(0) bell_wait(there(team,k),256); T_(1) multiply(Q+k*SB); T_(2) if(j+SBOX<NR) bell_ring(used(team,k),256); leave(); T_(3) if(++k==SBOX) k=0; const int s=at.s; const bool end=(at.x/SR)%SC==SC-1||at.x+SR==l.W; on(l,at,SR,SR);
      if(end){
        UNROLL
        for(int e=0;e<8;++e){
          UNROLL
          for(int n=4;n<32;n*=2){ m[e]+=__shfl_xor_sync(0xffffffffu,m[e],n); q[e]+=__shfl_xor_sync(0xffffffffu,q[e],n); } }
        if(i<4)
          UNROLL
          for(int e=0;e<8;++e){ I8*const z=tot+channel(e)*3; const U8 v=fix32(q[e]); z[0]+=fix16(m[e]); z[1]+=(U4)v; z[2]+=(I8)(v>>32); if(!(q[e]<1073741824.f)) atomicAdd(over+s,1); }
        UNROLL
        for(int e=0;e<8;++e) m[e]=q[e]=0;
        if(i<4&&(j+1==NR||at.s!=s)) for(int e=0;e<8;++e){ const int c=channel(e); I8*const z=tot+c*3,*const d=P+((size_t)s*G1+c/(32/G1))*3; for(int k_=0;k_<3;++k_){ atomicAdd((U8*)d+k_,(U8)z[k_]); z[k_]=0; } } } } }
  else{ const int tp=t-256; static const int NE=(SN+31)/32; struct Side{ int NR; Spot ax; U4 box; int sq; U4 in[SBOX]; int sn[SBOX]; float a[8],b[8]; } d_[2];      // in, sn: which of the lane's entries lie in the picture, and the square, of the region being bent and of the ones on their way
    auto ask=[&](Side&d,int k,int ahead){ U4 in=0; const U4 to=d.box+k*SB; for(int n=0;n<NE;++n){ const int e=tp/4+32*n,y=d.ax.y-1+e/SS,x=d.ax.x-1+e%SS; if(e>=SN) break; const U4 z=to+(U4)(g*SN+e)*16; if(y>=0&&x>=0&&y<l.H&&x<l.W){ in|=1u<<n; ask16(z,X+lies(wx,d.ax.s,HW,(U4)y*l.W+x,g)); } else sh_put(z,make_uint4(0,0,0,0)); } asked(); d.in[ahead]=in; d.sn[ahead]=d.ax.s; on(l,d.ax,SR,SR); };
    auto bends=[&](const Side&d,int k){ const U4 to=d.box+k*SB+(U4)(g*SN+tp/4)*16,in=d.in[0]; auto some=[&](auto k_,auto n_){ static const int K=decltype(k_)::v,N=decltype(n_)::v; uint4 v[N]; float f[N][8];
        UNROLL
        for(int n=0;n<N;++n) v[n]=sh_get(to+(K+n)*512);
        UNROLL
        for(int n=0;n<N;++n){ const U4 z[4]={v[n].x,v[n].y,v[n].z,v[n].w};
          UNROLL
          for(int e=0;e<4;++e) f[n][2*e]=__fmaf_rn(d.a[2*e],lo<T>(z[e]),d.b[2*e]),f[n][2*e+1]=__fmaf_rn(d.a[2*e+1],hi<T>(z[e]),d.b[2*e+1]); }
        UNROLL
        for(int n=0;n<N;++n){ U4 z[4]; const U4 keep=in>>(K+n)&1?0xffffffffu:0;
          UNROLL
          for(int e=0;e<4;++e) z[e]=pack<T>(bend<2>(f[n][2*e]),bend<2>(f[n][2*e+1]))&keep; sh_put(to+(K+n)*512,make_uint4(z[0],z[1],z[2],z[3])); } };
      some(Int<0>(),Int<5>()); some(Int<5>(),Int<5>()); if(tp<4*(SN%32)) some(Int<10>(),Int<1>()); };      // the last round holds four entries only
    auto enter=[&](Side&d,int s,int team){ float2*const sh=(float2*)(shm+SA_+2*STAB+64*4*2)+team*32; float*const ab=(float*)(shm+SA_+2*STAB)+team*64; bell_wait(13,128); for(int g_=tp;g_<o.G;g_+=128){ float u,v; finish(Px+((size_t)s*o.G+g_)*3,o.N,o.cv,o.cm,o.eps,u,v); sh[g_]=make_float2(u,v); } bell_wait(13,128); if(tp<32) line(sh,o,32/o.G,tp,ab[tp],ab[32+tp]); bell_wait(13,128);
      UNROLL
      for(int e=0;e<8;++e) d.a[e]=ab[8*g+e],d.b[e]=ab[32+8*g+e]; bell_wait(13,128); d.sq=s; };
    int most=0;
    UNROLL
    for(int team=0;team<2;++team){ Side&d=d_[team]; const int i0=from_(team); d.NR=from_(team+1)-i0; d.ax=spot(l,i0,SR,SR); d.box=S+SW+team*SBOX*SB; d.sq=-1; most=max(most,d.NR); }
    // both teams' copies in turn, so that the last groups asked for are known: region n+1 and n+2 are on their way while n is bent
    UNROLL
    for(int n=0;n<SBOX-1;++n)
      UNROLL
      for(int team=0;team<2;++team){ if(n<d_[team].NR) ask(d_[team],n,n); else asked(); }
    for(int n=0,k=0;n<most;++n){
      UNROLL
      for(int team=0;team<2;++team){ Side&d=d_[team]; T_(8) here<2*(SBOX-1)-1>(); if(n<d.NR){ T_(9) if(ACT){ if(d.sn[0]!=d.sq) enter(d,d.sn[0],team); bends(d,k); } settled(); bell_ring(there(team,k),256); T_(10) }
        const int f=n+SBOX-1,kf=k==0?SBOX-1:k-1; if(f<d.NR){ if(n>0) bell_wait(used(team,kf),256); ask(d,kf,SBOX-1); } else asked();
        UNROLL
        for(int e=0;e<SBOX-1;++e) d.in[e]=d.in[e+1],d.sn[e]=d.sn[e+1]; T_(11) }
      if(++k==SBOX) k=0; } } }
// ---- the end of the first stage and the start of the second in one step: y = bend(average(x) + bend(average(r))), written channels last for the way up, and at once through the two convolutions with step 2 that begin the second stage (3x3, and the 2x2 of the way past), whose answers are written and averaged.
// A block: eight warps, a region of 16 lines x 32 places, that is 8 x 16 answers. The box holds one line more above and one place more to the left: 17 x 33 entries, in every line first the 17 places left of an even one, then the 16 even ones, so that every second place lies side by side.
// Warps 0..3 have 16 outputs each of the 3x3 convolution, warps 4..7 of the 2x2, for all 128 answers of the region, so a lane adds up the same four channels all the time
static const int UY=16,UX=32,UL=33,UN=(UY+1)*UL,UQ=UN*16,UB=4*UQ,UW1=4*2*9*512,UW2=4*2*4*512,UALL=3*UB+UW1+UW2+128*4+64*8;
DEV int left_first(int x){ return x&1?17+(x-1)/2:x/2; }                          // where place x-1 of a line lies (x = 0..32)
template<class T> __global__ void __launch_bounds__(256,1) turn(Begin l,Norm o,Norm u,int G1,int G2,int way,const uint4*__restrict__ X,const I8*__restrict__ P,const uint4*__restrict__ R,const I8*__restrict__ Pr,const uint4*__restrict__ V,uint4*__restrict__ Y,uint4*__restrict__ Y1,I8*__restrict__ P1,uint4*__restrict__ Y2,I8*__restrict__ P2,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),NR=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)-i0; if(NR<=0) return; T0_
  const U4 S=where(shm),Rb=S+2*UB,W=S+3*UB,HW=(U4)l.H*l.W,hw=HW/4; float*const ab=(float*)(shm+3*UB+UW1+UW2); float2*const sh=(float2*)(ab+128); Spot at=spot(l,i0,UY,UX),nx=at; const bool g1=g&1,g2=g&2; const int xw=way&16?2:way&1,rw=way&64?2:1;
  static const int NE=(UN+63)/64; const int k_=t/4;                              // entry k_+64k, channels 8g..8g+7. in: which of the lane's entries lie in the picture
  U4 in=0,ni=0;
  auto ask=[&](U4 to){ ni=0; for(int k=0;k<NE;++k){ const int e=k_+64*k; if(e>=UN) break; const int y=e/UL,x=e%UL,yy=nx.y+y-1,xx=nx.x+x-1; const U4 d=(U4)(g*UN+y*UL+left_first(x))*16; if(yy>=0&&xx>=0){ ni|=1u<<k; const U4 q=(U4)yy*l.W+xx; ask16(to+d,X+lies(xw,nx.s,HW,q,g)); ask16(Rb+d,R+lies(rw,nx.s,HW,q,g)); } else sh_put(to+d,make_uint4(0,0,0,0)); } asked(); on(l,nx,UY,UX); };
  for(int c=t;c<(UW1+UW2)/16;c+=256) ask16(W+c*16,V+c); ask(S); float A[8],E[8],F[8],D[8]; int sq=-1;
  U4 pe[NE];                                                                    // where the lane's entries lie in the box
  UNROLL
  for(int k=0;k<NE;++k){ const int e=k_+64*k<UN?k_+64*k:0; pe[k]=(U4)(g*UN+e/UL*UL+left_first(e%UL))*16; }
  auto bends=[&](U4 to){ uint4*const y0=Y+((size_t)at.s*HW+(size_t)at.y*l.W+at.x)*4+g; auto some=[&](auto ka_,auto n_){ static const int K=decltype(ka_)::v,N=decltype(n_)::v; uint4 v[N],z[N]; float f[N][8],h[N][8];
      UNROLL
      for(int k=0;k<N;++k) v[k]=sh_get(to+pe[K+k]),z[k]=sh_get(Rb+pe[K+k]);
      UNROLL
      for(int k=0;k<N;++k){ const U4 a[4]={z[k].x,z[k].y,z[k].z,z[k].w};
        UNROLL
        for(int e=0;e<4;++e) h[k][2*e]=bend<2>(__fmaf_rn(F[2*e],lo<T>(a[e]),D[2*e])),h[k][2*e+1]=bend<2>(__fmaf_rn(F[2*e+1],hi<T>(a[e]),D[2*e+1])); }
      UNROLL
      for(int k=0;k<N;++k){ const U4 a[4]={v[k].x,v[k].y,v[k].z,v[k].w};
        UNROLL
        for(int e=0;e<4;++e) f[k][2*e]=bend<2>(__fmaf_rn(A[2*e],lo<T>(a[e]),E[2*e])+h[k][2*e]),f[k][2*e+1]=bend<2>(__fmaf_rn(A[2*e+1],hi<T>(a[e]),E[2*e+1])+h[k][2*e+1]); }
      UNROLL
      for(int k=0;k<N;++k) if(in>>(K+k)&1){ const int e=k_+64*(K+k),y=e/UL,x=e%UL; const uint4 d=make_uint4(pack<T>(f[k][0],f[k][1]),pack<T>(f[k][2],f[k][3]),pack<T>(f[k][4],f[k][5]),pack<T>(f[k][6],f[k][7])); sh_put(to+pe[K+k],d); if(y>0&&x>0) y0[((size_t)(y-1)*l.W+(x-1))*4]=d; } };
    some(Int<0>(),Int<3>()); some(Int<3>(),Int<3>()); some(Int<6>(),Int<3>()); };
  float C[8][2][4]; Tot a[4];
  UNROLL
  for(int e=0;e<4;++e) a[e]={0,0,0,0,0};
  const U4 pl=(U4)((i>>3&1)*8+i%8)*16+(U4)(i>>4)*UQ;
  auto multiply=[&](U4 from,auto three_){ static const bool THREE=decltype(three_)::v; static const int N=THREE?18:8; U4 x[2][8][4],b[2][4]; const U4 p=from+pl,v=W+(THREE?0:UW1)+(U4)(w&3)*(N*512)+i*16;
    auto bring=[&](int d){ const int n=d%(N/2),dy=THREE?n/3:1+n/2,dx=THREE?n%3:1+n%2;
      UNROLL
      for(int u=0;u<8;++u) grid4(x[d&1][u],p+(U4)(d/(N/2))*(2*UQ)+(U4)((2*u+dy)*UL+(dx==1?17:dx/2))*16);
      grid4(b[d&1],v+(U4)d*512); };
    bring(0);
    UNROLL
    for(int d=0;d<N;++d){ if(d+1<N) bring(d+1);
      UNROLL
      for(int h=0;h<2;++h)
        UNROLL
        for(int u=0;u<8;++u) if(d==0) mma0<T>(C[u][h],x[d&1][u],b[d&1]+2*h); else mma<T>(C[u][h],x[d&1][u],b[d&1]+2*h); } };
  // the answers of this warp's 16 channels (block k of four): added up, rounded once, written
  auto leave=[&](){ float m[4]={0,0,0,0},q[4]={0,0,0,0}; const bool last=way>>(w<4?3:2)&1; const U4 q0=(U4)(at.y/2)*(l.W/2)+at.x/2+r+8*(g>>1); uint4*const to=(w<4?Y1:Y2)+(last?((size_t)at.s*hw+q0)*8+(w&3)*2+(g&1):((size_t)(at.s*4+(w&3))*hw+q0)*2+(g&1)); const size_t line_=(size_t)(l.W/2)*(last?8:2);
    UNROLL
    for(int n=0;n<8;++n){ U4 d[4];
      UNROLL
      for(int h=0;h<2;++h)
        UNROLL
        for(int e=0;e<2;++e){ const float f=C[n][h][2*e],f1=C[n][h][2*e+1]; m[2*h]+=f; m[2*h+1]+=f1; q[2*h]=__fmaf_rn(f,f,q[2*h]); q[2*h+1]=__fmaf_rn(f1,f1,q[2*h+1]); d[2*e+h]=pack<T>(f,f1); }
      swap4(d,g1,g2); if(last){ const int e_=g>>1; to[n*line_]=make_uint4(d[0],d[1],d[2],d[3]); (void)e_; } else to[n*line_]=make_uint4(d[0],d[1],d[2],d[3]); }
    UNROLL
    for(int e=0;e<4;++e){
      UNROLL
      for(int k=4;k<32;k*=2){ m[e]+=__shfl_xor_sync(0xffffffffu,m[e],k); q[e]+=__shfl_xor_sync(0xffffffffu,q[e],k); } if(i<4) add_sum(a[e],m[e],q[e]); } };
  for(int j=0;j<NR;++j){ const U4 now=S+(j&1)*UB; T_(0) here<0>(); in=ni; if(at.s!=sq){ __syncthreads(); all_groups(sh,P,o,at.s); all_groups(sh+32,Pr,u,at.s); __syncthreads(); if(t<32) line(sh,o,32/o.G,t,ab[t],ab[32+t]),line(sh+32,u,32/u.G,t,ab[64+t],ab[96+t]); __syncthreads(); sq=at.s;
      UNROLL
      for(int e=0;e<8;++e) A[e]=ab[8*g+e],E[e]=ab[32+8*g+e],F[e]=ab[64+8*g+e],D[e]=ab[96+8*g+e]; }
    T_(1) bends(now); T_(2) __syncthreads(); T_(3) if(j+1<NR) ask(S+(~j&1)*UB); if(w<4) multiply(now,Int<1>()); else multiply(now,Int<0>()); T_(4) leave(); T_(5) const int s=at.s; on(l,at,UY,UX);
    if(i<4&&(j+1==NR||at.s!=s))
      for(int e=0;e<4;++e){ const int c=16*(w&3)+8*(e>>1)+2*g+(e&1); if(w<4) hand_over(a[e],P1+(size_t)s*G1*3,G1,64,c,over+s); else hand_over(a[e],P2+(size_t)s*G2*3,G2,64,c,over+s); } } }
// ---- handles, called as those of start.cu. X: (B, H, W, 24) 16-bit numbers: a zero, the layers, zeros; V: weights as alone_table() and two_table() in start80.py lay them. -1: not a shape these steps can do. Without stream and X: 80, the number of these layouts
extern "C" int alonex(ST q,int half,int B,int H,int W,int D,int G,const void*X,const void*V,I8*P,int*over){ if(!q&&!X) return 80; if(H%AY||W%AX||(D!=16&&D!=17)||16%G) return -1; const Begin l={H,W,D,B,W/AX,H/AY,B*(W/AX)*(H/AY),0};
  return half?launch(alone<HF>,min(2*units(),l.items),ATH,AALL,q,l,G,(const U4*)X,(const uint4*)V,P,over):launch(alone<BF>,min(2*units(),l.items),ATH,AALL,q,l,G,(const U4*)X,(const uint4*)V,P,over); }
extern "C" int twox(ST q,int half,int act,int B,int H,int W,int D,int G0,int G1,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,void*Y,I8*P,int*over){ if(!q&&!X) return 80; if(H%RY||W%RX||D!=ZL||16%G0||16%G1) return -1; const Begin l={H,W,D,B,W/RX,H/RY,B*(W/RX)*(H/RY),0};
  const Norm o=norm_(G0,(I8)H*W*D,16,eps,g,b); static_assert(TALL<=163840&&AALL<=81920,"shared memory");
#define RUN(T,A) launch(two<T,A>,min(units(),(l.items+1)/2),TTH,TALL,q,l,o,G1,(const U4*)X,Px,(const uint4*)V,(uint4*)Y,P,over)
  return half?(act==1?RUN(HF,1):RUN(HF,2)):(act==1?RUN(BF,1):RUN(BF,2)); }
// X: what twox wrote, (B*17, H, W/8, 2, 8, 8) 16-bit numbers; w: 16 weights, wb: their shift; Y: (B, H, W, 32). The third number isn't used
extern "C" int mixx(ST q,int half,int,int B,int HW,int G,const void*X,const I8*P,float eps,const float*g,const float*b,const float*w,float wb,void*Y){ if(HW%(MT/2)||16%G) return -1; const Norm o=norm_(G,(I8)HW*17,16,eps,g,b); const int items=B*(HW/(MT/2)); static_assert(MALL<=163840,"shared memory");
  return half?launch(mix<HF>,min(units()*(MALL>81920?1:2),items),MT,MALL,q,HW,items,(const uint4*)X,P,o,w,wb,(uint4*)Y):launch(mix<BF>,min(units()*(MALL>81920?1:2),items),MT,MALL,q,HW,items,(const uint4*)X,P,o,w,wb,(uint4*)Y); }
// x, Y: (B, H, W, 32); in blocks of 16 channels (B, 2, H, W, 16) with way 1 (x) and 2 (Y); places in eights (B, H, W/8, 4, 8, 8) with way 16 (x) and 32 (Y), the fastest; act 0: x as it is, 2: averaged with Px (norm of G groups: eps, g, b) and bent (LeakyReLU); V: weights as same_table() in start80.py lays them; P: averages of the answers for a norm of G1 groups
extern "C" int samex(ST q,int half,int act,int way,int B,int H,int W,int G,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,void*Y,I8*P,int G1,int*over){ if(!q&&!X) return 80; if(H%SR||W%SR||32%G||32%G1||(act&&act!=2)) return -1; const Begin l={H,W,1,B,W/SR,H/SR,B*(W/SR)*(H/SR),0}; const Norm o=norm_(G,(I8)H*W,32,eps,g,b); static_assert(SALL<=163840,"shared memory"); const int wx=way&16?2:way&1,wy=way&32?2:way>>1&1;
#define SAME(T,A) launch(same<T,A>,min(units(),(B*(H/SR)*((W/SR+SC-1)/SC)+1)/2),384,SALL,q,l,o,G1,wx,wy,(const uint4*)X,Px,(const uint4*)V,(uint4*)Y,P,over)
  return half?(act?SAME(HF,2):SAME(HF,0)):(act?SAME(BF,2):SAME(BF,0)); }
// X: (B, H, W, 32), with way 1 (B, 2, H, W, 16), with way 16 places in eights, and its averages P for a norm of G groups (eps, g, b); R: (B, 2, H, W, 16), in blocks of 16 channels, or with way 64 places in eights, with its own; Y: (B, H, W, 32); Y1, Y2: (B, 4, H/2, W/2, 16) in blocks of 16 channels or, with way 8 (Y1) and 4 (Y2), (B, H/2, W/2, 64): the answers of the 3x3 and the 2x2 convolution with step 2 (32 -> 64), P1, P2: their averages for norms of G1 and G2 groups; V: weights as turn_table() in start80.py lays them
extern "C" int turnx(ST q,int half,int way,int B,int H,int W,const void*X,const I8*P,int G,float eps,const float*g,const float*b,const void*R,const I8*Pr,int Gr,float epsr,const float*gr,const float*br,const void*V,void*Y,void*Y1,I8*P1,int G1,void*Y2,I8*P2,int G2,int*over){ if(!q&&!X) return 80; if(H%UY||W%UX||32%G||32%Gr||64%G1||64%G2) return -1; const Begin l={H,W,1,B,W/UX,H/UY,B*(W/UX)*(H/UY),0}; const Norm o=norm_(G,(I8)H*W,32,eps,g,b),u=norm_(Gr,(I8)H*W,32,epsr,gr,br); static_assert(UALL<=163840,"shared memory");
#define TURN(T) launch(turn<T>,min(units(),l.items),256,UALL,q,l,o,u,G1,G2,way,(const uint4*)X,P,(const uint4*)R,Pr,(const uint4*)V,(uint4*)Y,(uint4*)Y1,P1,(uint4*)Y2,P2,over)
  return half?TURN(HF):TURN(BF); }
