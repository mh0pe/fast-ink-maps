// The planar net's way up and its end, for Ampere cards (sm_80), float16. Same handles as sizes.cu of the Blackwell build where a step does the same (risex, lastx).
//   rise:  the last level in one step: the level below averaged, bent, through its 1x1 convolution (four places each, a shift), beside what comes across, through the 3x3 convolution, raw answers with averages
//   last:  the end of the net: average, bend, one weighted sum a place in 32 bits
//   lift, cross: the level before (128 channels to 64) in two steps: the level below averaged (or bent already), bent, through its 1x1 convolution, written as a picture twice as wide; then the 3x3 convolution over that and what comes across
// 16-bit numbers in and out, every sum and bend in 32 bits; averages as whole numbers over chunks that depend on the place in the square only.
#include "ampere_l.h"
// where 16 bytes (channels 8c..8c+7 of place q of square s, C channels in all) lie; way 0 channels last, 1 blocks of 16 channels, 2 places in eights: (B, H, W/8, C/8, 8 places, 8 channels), 3 in sixteens: (B, H, W/16, C/8, even places and odd ones, 8 places, 8 channels), as all steps here write
template<int C> DEV size_t lies(int way,int s,U4 HW,U4 q,int c){ return way==3?((size_t)s*HW+(q&~15u))*(C/8)+(U4)c*16+(q&1)*8+(q&15)/2:way==2?((size_t)s*HW+(q&~7u))*(C/8)+(U4)c*8+(q&7):way==1?((size_t)(s*(C/16)+c/2)*HW+q)*2+c%2:((size_t)s*HW+q)*(C/8)+c; }
DEV uint2 get8(const uint2*p){ return *p; }
// ---- the last level: 64 channels below, 32 across, 32 answers. A region is 16 x 16 places. One block a unit, twelve warps: two teams of four multiply, each its own region, half a region apart; four warps bring and prepare for both.
// The 3x3 convolution's box, for every eight channels a plane of 16-byte entries; in a line first every second place, then the ones between, so that the 1x1 convolution's answers (one place below: two in a line above) are written side by side.
// Part U (from below): 20 x 20 entries, two lines and columns more than needed, so that no answer has to be left out; part K (across): 18 x 18. A team has one of each and multiplies U and K in turn, so one is filled while the other is in use.
// Lane 4r+g of a matrix instruction: rows r and r+8 are the places 2r and 2r+1 of a line of 16
static const int RY=16,RX=16,UE=20,KE=18,UPL=UE*UE*16,KPL=KE*KE*16,W3B=72*512,W1B=32*512,UH=4*UPL,KH=4*KPL,TBOX=UH+KH,TAB_=4*32*24,RT=W3B+W1B+2*TBOX,RAB=RT+2*TAB_,RSH=RAB+2*128*4,RSU=RSH+2*64*8,RALL=RSU+128,RC=2;
template<class T> __global__ void __launch_bounds__(384,1) rise(Begin l,Norm o,int wx,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V1,const float*__restrict__ sh,const uint4*__restrict__ K,const uint4*__restrict__ V3,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4; const U4 S=where(shm); T0_
  const int nc=(l.rx+RC-1)/RC; auto from_=[&](int team){ const int c=(int)((I8)(blockIdx.x*2+team)*(l.B*l.ry*nc)/(gridDim.x*2)); return c/nc*l.rx+c%nc*RC; };       // a team's share: whole chunks of RC regions
  auto uready=[](int team){ return 1+team*4; }; auto kready=[](int team){ return 2+team*4; }; auto uused=[](int team){ return 3+team*4; }; auto kused=[](int team){ return 4+team*4; };
  for(int c=t;c<(W3B+W1B)/16;c+=384) ask16(S+c*16,c<W3B/16?V3+c:V1+(c-W3B/16)); if(t<32) ((float*)(shm+RSU))[t]=sh[t]; asked(); here<0>(); __syncthreads();
  if(w<8){ const int team=w/4,me=w%4,i0=from_(team),NR=from_(team+1)-i0; if(NR<=0) return; Spot at=spot(l,i0,RY,RX); I8*const tot=(I8*)(shm+RT+team*TAB_)+(me*32)*3;
    float C[4][4][4],m[8]={0,0,0,0,0,0,0,0},q[8]={0,0,0,0,0,0,0,0}; auto channel=[&](int e){ return 8*(e>>1)+2*g+(e&1); };
    if(i<4) for(int e=0;e<8;++e) for(int k=0;k<3;++k) tot[channel(e)*3+k]=0;
    // half a region's inputs: two runs of 16 channels x three columns of neighbours, six lines each. A grid of 8 x 8 numbers serves all the lines of answers that need it: lines are loaded into a ring of eight sets of registers, columns up and down in turn
    const int e_=i>>3&1; const U4 p=S+W3B+W1B+team*TBOX+(U4)(i%8)*16;
    const U4 pu=p+(U4)((4*me+1)*UE)*16+(U4)(i>>4)*UPL,pk=p+UH+(U4)(4*me*KE)*16+(U4)(i>>4)*KPL,u0=pu+(e_?11:0)*16,u1=pu+(e_?1:11)*16,k0=pk+(e_?9:0)*16,k1=pk+(e_?1:9)*16,v=S+i*16;
    auto multiply=[&](auto part_){ static const int PART=decltype(part_)::v,E=PART?KE:UE,PL=PART?KPL:UPL; const U4 a0=PART?k0:u0,a1=PART?k1:u1; U4 x[8][4],b[2][4];
      auto places=[&](int c){ const int d=c/6,n=c%6,dx=d%3; grid4(x[c&7],(dx==1?a1:a0)+(U4)((d&1?5-n:n)*E+dx/2)*16+(U4)(d/3)*(2*PL)); };
      auto weights=[&](int e){ grid4(b[e&1],v+(U4)(PART*36+e)*512); };
      UNROLL
      for(int c=0;c<4;++c) places(c); weights(0);
      UNROLL
      for(int d=0;d<6;++d)
        UNROLL
        for(int s=0;s<3;++s){
          UNROLL
          for(int c=6*d+2*s+4;c<6*d+2*s+6;++c) if(c<36) places(c);
          UNROLL
          for(int k=0;k<2;++k){ const int e=(d*3+s)*2+k; if(e+1<36) weights(e+1);
            UNROLL
            for(int h=0;h<2;++h)
              UNROLL
              for(int u=0;u<4;++u){ const int n=(6*d+s+(d&1?3-u:u))&7; if(PART==0&&d==0&&s==0) mma0<T>(C[u][2*k+h],x[n],b[e&1]+2*h); else mma<T>(C[u][2*k+h],x[n],b[e&1]+2*h); } } } };
    // the answers: added up, rounded once, written: 16 places of a line in 1,024 bytes, for each eight channels first the even places, then the odd ones
    auto leave=[&](){ U4*const y=(U4*)Y+(((size_t)at.s*l.H+at.y+4*me)*(l.W/16)+at.x/16)*256+i;
      UNROLL
      for(int u=0;u<4;++u)
        UNROLL
        for(int h=0;h<4;++h)
          UNROLL
          for(int e=0;e<2;++e){ const float f=C[u][h][2*e],f1=C[u][h][2*e+1]; m[2*h]+=f; m[2*h+1]+=f1; q[2*h]=__fmaf_rn(f,f,q[2*h]); q[2*h+1]=__fmaf_rn(f1,f1,q[2*h+1]); y[(size_t)u*(l.W*16)+(h*2+e)*32]=pack<T>(f,f1); } };
    for(int j=0;j<NR;++j){ T_(0) bell_wait(uready(team),256); T_(1) multiply(Int<0>()); if(j+1<NR) bell_ring(uused(team),256); T_(2) bell_wait(kready(team),256); T_(3) multiply(Int<1>()); if(j+1<NR) bell_ring(kused(team),256); T_(4) leave(); T_(5)
      const int s=at.s; const bool end=(at.x/RX)%RC==RC-1||at.x+RX==l.W; on(l,at,RY,RX);
      if(end){
        UNROLL
        for(int e=0;e<8;++e){
          UNROLL
          for(int n=4;n<32;n*=2){ m[e]+=__shfl_xor_sync(0xffffffffu,m[e],n); q[e]+=__shfl_xor_sync(0xffffffffu,q[e],n); } }
        if(i<4)
          UNROLL
          for(int e=0;e<8;++e){ I8*const z=tot+channel(e)*3; const U8 v_=fix32(q[e]); z[0]+=fix16(m[e]); z[1]+=(U4)v_; z[2]+=(I8)(v_>>32); if(!(q[e]<1073741824.f)) atomicAdd(over+s,1); }
        UNROLL
        for(int e=0;e<8;++e) m[e]=q[e]=0;
        if(i<4&&(j+1==NR||at.s!=s)) for(int e=0;e<8;++e){ const int c=channel(e); I8*const z=tot+c*3,*const d=P+((size_t)s*32+c)*3; for(int k_=0;k_<3;++k_){ atomicAdd((U8*)d+k_,(U8)z[k_]); z[k_]=0; } } } } }
  else{ const int me=w-8,tp=t-256,hl=l.H/2,wl=l.W/2; const U4 hw=(U4)hl*wl; struct Side{ int NR,sq,m; Spot ux,kx; U4 box; } A,Z; { const int i0=from_(0),i1=from_(1),i2=from_(2); A={i1-i0,-1,0,spot(l,i0,RY,RX),spot(l,i0,RY,RX),S+W3B+W1B}; Z={i2-i1,-1,1,spot(l,i1,RY,RX),spot(l,i1,RY,RX),S+W3B+W1B+TBOX}; }      // A: the team whose part U is worked on, Z: the other one; they change places after every step
    const int most=max(A.NR,Z.NR),GN=me==3?1:2;                                // a warp's places below: 32 of the 100 (the last warp four)
    // a lane: four places (two of each 16), four channels of each run of 16, which are its share of a matrix instruction's left side; ly, lx: line and column in the 10 x 10 places
    U4 to[4];
    UNROLL
    for(int k=0;k<4;++k){ const int n=min(32*me+k*8+r,99); to[k]=(U4)(2*(n/10)*UE+n%10)*16+g*4; }
    uint2 raw[4][4]; U4 rin=0;                                                  // the numbers below of the region after this one, on their way; which of the four places lie in the picture
    auto take=[&](const Side&d){ rin=0; const Spot&a=d.ux;
      UNROLL
      for(int k=0;k<4;++k){ const int n_=min((int)fresh(32*me+k*8+r),99),y=a.y/2-1+n_/10,x=a.x/2-1+n_%10; const bool in=y>=0&&x>=0&&y<hl&&x<wl; rin|=(U4)in<<k; const U4 z=(U4)min(max(y,0),hl-1)*wl+(U4)min(max(x,0),wl-1); if(k<2*GN)
          UNROLL
          for(int n=0;n<4;++n) raw[k][n]=get8((const uint2*)(X+lies<64>(wx,a.s,hw,z,2*n+(g>>1)))+(g&1)); } };
    auto enter=[&](Side&d,int s){ const int m=d.m; float2*const f=(float2*)(shm+RSH)+m*64; float*const ab=(float*)(shm+RAB)+m*128; bell_wait(13,128); for(int c=tp;c<o.G;c+=128){ float u,z; finish(Px+((size_t)s*o.G+c)*3,o.N,o.cv,o.cm,o.eps,u,z); f[c]=make_float2(u,z); } bell_wait(13,128); if(tp<64) line(f,o,64/o.G,tp,ab[tp],ab[64+tp]); bell_wait(13,128); d.sq=s; };
    auto ask=[&](Side&d_){ const Spot&a=d_.kx; const U4 d=d_.box+UH+(U4)g*KPL; const int n0=(int)fresh(tp/4);
#pragma unroll 1
      for(int n=n0;n<KE*KE;n+=32){ const int by=n/KE,bx=n%KE,y=a.y+by-1,x=a.x+bx-1; const U4 z=d+(U4)(by*KE+(bx&1?9:0)+bx/2)*16; if(y>=0&&x>=0&&y<l.H&&x<l.W) ask16(z,K+(((size_t)a.s*l.H+y)*l.W+x)*4+g); else sh_put(z,make_uint4(0,0,0,0)); } asked(); on(l,d_.kx,RY,RX); };
    // the 1x1 convolution of a region: bent in 32 bits, 128 answers for every place below, put where the 3x3 convolution wants them. other: what to announce half way through
    auto below=[&](bool next_,auto gn_,auto&&other){ static const int N=2*decltype(gn_)::v; const U4 in=rin; const int s=A.ux.s; if(s!=A.sq) enter(A,s); const U4 ab=S+RAB+A.m*512+(U4)g*16,dst=A.box; U4 a[N/2][4][4],b[2][4];
      UNROLL
      for(int n=0;n<4;++n){ const uint4 a_=sh_get(ab+n*64),e_=sh_get(ab+256+n*64); const float a4[4]={__uint_as_float(a_.x),__uint_as_float(a_.y),__uint_as_float(a_.z),__uint_as_float(a_.w)},e4[4]={__uint_as_float(e_.x),__uint_as_float(e_.y),__uint_as_float(e_.z),__uint_as_float(e_.w)};
        UNROLL
        for(int k=0;k<N;++k){ const uint2 z=raw[k][n]; a[k/2][n][k%2]=pack<T>(bend<2>(__fmaf_rn(a4[0],lo<T>(z.x),e4[0])),bend<2>(__fmaf_rn(a4[1],hi<T>(z.x),e4[1]))); a[k/2][n][2+k%2]=pack<T>(bend<2>(__fmaf_rn(a4[2],lo<T>(z.y),e4[2])),bend<2>(__fmaf_rn(a4[3],hi<T>(z.y),e4[3]))); } }
      on(l,A.ux,RY,RX); if(next_) take(Z);
      const U4 v=S+W3B+i*16; grid4(b[0],v);
      UNROLL
      for(int n=0;n<8;++n){ float d[N/2][2][4],c0[2][4]; const int dy=n>>2,dx=n>>1&1;
        UNROLL
        for(int h=0;h<2;++h){ const U4 z=S+RSU+(U4)((2*(n&1)+h)*8+2*g)*4; c0[h][0]=c0[h][2]=__uint_as_float(sh_4(z)); c0[h][1]=c0[h][3]=__uint_as_float(sh_4(z+4)); }      // the shifts, where the sums begin
        UNROLL
        for(int z=0;z<4;++z){ const int e=n*4+z; if(e<31) grid4(b[~e&1],v+(U4)(e+1)*512);
          UNROLL
          for(int k=0;k<N/2;++k)
            UNROLL
            for(int h=0;h<2;++h) if(z==0) mmaf<T>(d[k][h],a[k][z],b[e&1]+2*h,c0[h]); else mma<T>(d[k][h],a[k][z],b[e&1]+2*h); }
        UNROLL
        for(int k=0;k<N/2;++k)
          UNROLL
          for(int h=0;h<2;++h)
            UNROLL
            for(int f=0;f<2;++f){ const int c=2*k+f; const U4 z=in>>c&1?pack<T>(d[k][h][2*f],d[k][h][2*f+1]):0; if(32*me+c*8+r<100) put_4(dst+to[c]+(U4)((2*(n&1)+h)*UPL+(dy*UE+(dx?0:10))*16),z); }
        if(n==3) other(); }
      settled(); bell_ring(uready(A.m),256); };
    if(A.NR>0) take(A);
    // step k: part U of team k%2's region k/2; meanwhile part K for the other team comes: its region before that one (first team's turn) or the same
    for(int k=0;k<=2*most;++k){ const int n=k>>1,n1=k&1?n:n-1; const bool got=n1>=0&&n1<Z.NR,next_=(k+1)/2<Z.NR; T_(8) if(got){ if(n1>0) bell_wait(kused(Z.m),256); ask(Z); }
      auto tell=[&](){ if(got){ here<0>(); settled(); bell_ring(kready(Z.m),256); } }; T_(9)
      if(n<A.NR){ if(n>0) bell_wait(uused(A.m),256); T_(10) if(GN==2) below(next_,Int<2>(),tell); else below(next_,Int<1>(),tell); } else{ tell(); if(next_) take(Z); } T_(11)
      const Side y=A; A=Z; Z=y; } } }
// ---- lift. X: the level below, CI channels, raw (NRM: with its averages Px) or already bent; V: weights (ones() in rise80.py); sh: a shift for each of the C channels; U: (B, 2h, 2h, C) in sixteens.
// An item: 128 of the 4 C answers for PL places (whole rows of eight). A block keeps its answers' weights and goes from places to places: eight warps load and bend them all into shared memory, then each multiplies half the places for 32 of the answers
template<int CI,int C> struct LiftPlan{ static const int PL=CI==320?64:128,WB=CI*256,XB=PL*CI*2,AB=WB+XB,FB=AB+CI*8,SB=FB+CI*8,ALL=SB+512,OG=C/32,NZ=(PL*CI/8+255)/256,MG=PL/32; };
template<class T,int CI,int C,bool NRM> __global__ void __launch_bounds__(256,1) lift(int B,int h,Norm o,int wx,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,const float*__restrict__ sh,U4*__restrict__ U){
  typedef LiftPlan<CI,C> G; static const int PL=G::PL,NZ=G::NZ,MG=G::MG,RUN=CI/16; SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4; const U4 S=where(shm),hw=(U4)h*h; const int PG=B*(int)hw/PL,items=PG*G::OG,i0=(int)((I8)blockIdx.x*items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*items/gridDim.x); if(i1<=i0) return;
  uint4 raw[NZ]; int sq=-1,og=-1; const int wp=w&1,wo=w>>1;
  auto take=[&](int it){ const int p0=it%PG*PL;
    UNROLL
    for(int n=0;n<NZ;++n){ const int z=t+256*n; if(z<PL*CI/8){ const int c=z/8%(CI/8),p=p0+z/8/(CI/8)*8+z%8; raw[n]=X[lies<CI>(wx,p/(int)hw,hw,p%hw,c)]; } } };
  take(i0);
  for(int it=i0;it<i1;++it){ const int p0=it%PG*PL,s=p0/(int)hw;
    if(it/PG!=og){ og=it/PG; for(int c=t;c<G::WB/16;c+=256) ask16(S+c*16,V+(size_t)og*(G::WB/16)+c); asked(); if(t<128) ((float*)(shm+G::SB))[t]=sh[(og*128+t)%C]; }
    if(NRM&&s!=sq){ sq=s; float2*const f=(float2*)(shm+G::FB); all_groups(f,Px,o,s); __syncthreads();
#pragma unroll 1
      for(int c=t;c<CI;c+=256) line(f,o,CI/o.G,c,((float*)(shm+G::AB))[c],((float*)(shm+G::AB))[CI+c]); __syncthreads(); }
    UNROLL
    for(int n=0;n<NZ;++n){ const int z=t+256*n; if(z<PL*CI/8){ const int c=z/8%(CI/8),p=z/8/(CI/8)*8+z%8; uint4 v=raw[n];
        if(NRM){ const U4 ab=S+G::AB+c*32; const uint4 a0=sh_get(ab),a1=sh_get(ab+16),e0=sh_get(ab+CI*4),e1=sh_get(ab+CI*4+16); const float a[8]={__uint_as_float(a0.x),__uint_as_float(a0.y),__uint_as_float(a0.z),__uint_as_float(a0.w),__uint_as_float(a1.x),__uint_as_float(a1.y),__uint_as_float(a1.z),__uint_as_float(a1.w)},e[8]={__uint_as_float(e0.x),__uint_as_float(e0.y),__uint_as_float(e0.z),__uint_as_float(e0.w),__uint_as_float(e1.x),__uint_as_float(e1.y),__uint_as_float(e1.z),__uint_as_float(e1.w)}; const U4 q[4]={v.x,v.y,v.z,v.w}; U4 d[4];
          UNROLL
          for(int k=0;k<4;++k) d[k]=pack<T>(bend<2>(__fmaf_rn(a[2*k],lo<T>(q[k]),e[2*k])),bend<2>(__fmaf_rn(a[2*k+1],hi<T>(q[k]),e[2*k+1]))); v=make_uint4(d[0],d[1],d[2],d[3]); }
        sh_put(S+G::WB+(U4)(c*PL+p)*16,v); } }
    if(it+1<i1) take(it+1);
    here<0>(); __syncthreads();
    float d[MG][4][4]; { U4 a[2][MG][4],b[2][2][4]; const U4 xp=S+G::WB+(U4)(wp*MG*16+(i>>3&1)*8+i%8)*16+(U4)(i>>4)*PL*16,v=S+(U4)wo*1024+i*16; float c0[4][4];
      UNROLL
      for(int k=0;k<4;++k){ const float*const e=(const float*)(shm+G::SB)+wo*32+k*8+2*g; c0[k][0]=c0[k][2]=e[0]; c0[k][1]=c0[k][3]=e[1]; }
      auto bring=[&](int n){
        UNROLL
        for(int m=0;m<MG;++m) grid4(a[n&1][m],xp+(U4)(n*2*PL+m*16)*16); grid4(b[n&1][0],v+(U4)n*4096); grid4(b[n&1][1],v+(U4)n*4096+512); };
      bring(0);
      UNROLL
      for(int n=0;n<RUN;++n){ if(n+1<RUN) bring(n+1);
        UNROLL
        for(int m=0;m<MG;++m)
          UNROLL
          for(int k=0;k<4;++k) if(n==0) mmaf<T>(d[m][k],a[n&1][m],b[n&1][k/2]+k%2*2,c0[k]); else mma<T>(d[m][k],a[n&1][m],b[n&1][k/2]+k%2*2); } }
    // two rows of eight places in every sixteen; an answer's place above and channel
    const int H=2*h;
    UNROLL
    for(int m=0;m<2*MG;++m){ const int p=p0+(wp*MG*2+m)*8-s*(int)hw,y=p/h,x8=p%h/8;
      UNROLL
      for(int k=0;k<4;++k){ const int O=og*128+wo*32+k*8,ps=O/C,c8=O%C/8; U[((((size_t)s*H+2*y+ps/2)*(H/16)+x8)*(C/8)+c8)*64+(ps%2)*32+i]=pack<T>(d[m/2][k][m%2*2],d[m/2][k][m%2*2+1]); } }
    __syncthreads(); } }
// ---- cross. U: what lift wrote; K: what comes across, C channels each; V: weights (crosses() in rise80.py); Y: raw answers, C channels, in sixteens; P: their averages, one group a channel.
// An item: 64 answers for a tile of 16 x 16 places. A block's eight warps are two teams of four; a team has a tile of its own, both the same answers, so they share the weights. A warp: 8 lines x 16 places x 32 answers, all in registers. Three buffers, each the weights and both tiles' places for 16 inputs
#ifndef QN_
#define QN_ 3
#endif
static const int QE=18,QX=QE*QE*32,QW=36*512,QB=QW+2*QX,QN=QN_,QALL=QN*QB;
template<class T,int C> __global__ void __launch_bounds__(256,1) cross(Begin l,int wk,const uint4*__restrict__ U,const uint4*__restrict__ K,const uint4*__restrict__ V,U4*__restrict__ Y,I8*__restrict__ P,int*over){
  static const int RUN=C/8,OG=C/64; SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4,team=w/4,wl=w&1,wo=w>>1&1; const U4 S=where(shm),HW=(U4)l.H*l.W; T0_
  const int NT=l.items,all=NT*OG,i0=(int)((I8)blockIdx.x*all/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*all/gridDim.x); if(i1<=i0) return;
  // the block's items in pairs with the same answers, or one alone
  struct Step{ int j,run; bool two; }; auto pair=[&](int j){ return j+1<i1&&(j+1)%NT!=0; }; auto on_=[&](Step&s){ if(++s.run==RUN){ s.run=0; s.j+=s.two?2:1; s.two=pair(s.j); } };
  Step now={i0,0,pair(i0)},then=now; int slot=0,free_=0; const int tt=t%128;
  auto ask=[&](){ const U4 to=S+free_*QB; const int run=then.run,j=then.j+team; const uint4*const v=V+((size_t)(then.j/NT)*RUN+run)*(QW/16); const int tn=(int)fresh(tt),t_=(int)fresh(t);
#pragma unroll 1
    for(int c=t_;c<QW/16;c+=256) ask16(to+c*16,v+c);
    if(team==0||then.two){ const Spot a=spot(l,j%NT,16,16); const U4 d=to+QW+team*QX; const bool k=run>=RUN/2; const uint4*const X=k?K:U; const int way=k?wk:3,c8=(k?run-RUN/2:run)*2;
#pragma unroll 1
      for(int n=tn;n<QE*QE*2;n+=128){ const int e=n/2,by=e/QE,bx=e%QE,y=a.y+by-1,x=a.x+bx-1; const U4 z=d+(U4)((n&1)*QE*QE+by*QE+(bx&1?9:0)+bx/2)*16; if(y>=0&&x>=0&&y<l.H&&x<l.W) ask16(z,X+lies<C>(way,a.s,HW,(U4)y*l.W+x,c8+(n&1))); else sh_put(z,make_uint4(0,0,0,0)); } }
    asked(); on_(then); if(++free_==QN) free_=0; };
  float D[8][4][4]; const int e_=i>>3&1; const U4 pa=S+QW+team*QX+(U4)((wl*8)*QE+i%8+(i>>4)*QE*QE)*16,p0=pa+(e_?9:0)*16,p1=pa+(e_?1:9)*16,vb=S+wo*1024+i*16;
  auto multiply=[&](U4 at,bool fresh_,auto&&mid){ U4 x[10][4],b[2][2][4]; const U4 a0=p0+at,a1=p1+at,v=vb+at;
    auto line_=[&](int dx,int n){ grid4(x[n],(dx==1?a1:a0)+(U4)(n*QE+dx/2)*16); }; auto weights=[&](int e){ grid4(b[e&1][0],v+(U4)e*2048); grid4(b[e&1][1],v+(U4)e*2048+512); };
    if(fresh_)
      UNROLL
      for(int u=0;u<8;++u)
        UNROLL
        for(int k=0;k<4;++k)
          UNROLL
          for(int f=0;f<4;++f) D[u][k][f]=0;
    line_(0,0); line_(0,1); line_(0,2); weights(0);
    UNROLL
    for(int dx=0;dx<3;++dx){ if(dx==1) mid();
      UNROLL
      for(int dy=0;dy<3;++dy){ const int e=dx*3+dy; if(e<8) weights(e+1);
        UNROLL
        for(int u=0;u<8;++u){ if(dy==0&&u+3<10) line_(dx,u+3); if(dy==2&&u>=5&&dx<2) line_(dx+1,u-5);
          UNROLL
          for(int k=0;k<4;++k) mma<T>(D[u][k],x[u+dy],b[e&1][k/2]+k%2*2); } } } };
  auto leave=[&](){ const int j=now.j+team; const Spot a=spot(l,j%NT,16,16); const int c8=j/NT*8+wo*4; U4*const y=Y+((((size_t)a.s*l.H+a.y+wl*8)*(l.W/16)+a.x/16)*(C/8)+c8)*64+i; const size_t line_=(size_t)(l.W/16)*(C/8)*64; float m[8]={0,0,0,0,0,0,0,0},q[8]={0,0,0,0,0,0,0,0};
    UNROLL
    for(int u=0;u<8;++u)
      UNROLL
      for(int k=0;k<4;++k)
        UNROLL
        for(int e=0;e<2;++e){ const float f=D[u][k][2*e],f1=D[u][k][2*e+1]; m[2*k]+=f; m[2*k+1]+=f1; q[2*k]=__fmaf_rn(f,f,q[2*k]); q[2*k+1]=__fmaf_rn(f1,f1,q[2*k+1]); y[u*line_+(k*2+e)*32]=pack<T>(f,f1); }
    UNROLL
    for(int e=0;e<8;++e){
      UNROLL
      for(int n=4;n<32;n*=2){ m[e]+=__shfl_xor_sync(0xffffffffu,m[e],n); q[e]+=__shfl_xor_sync(0xffffffffu,q[e],n); } }
    if(i<4)
      UNROLL
      for(int e=0;e<8;++e) hand_sum(P+(size_t)a.s*C*3,C,C,c8*8+(e>>1)*8+2*g+(e&1),m[e],q[e],over+a.s); };
  int left=0; for(Step s=now;s.j<i1;s.j+=s.two?2:1,s.two=pair(s.j)) left+=RUN; const int asks=min(left,QN-1); for(int n=0;n<asks;++n) ask();
  // run n is multiplied while n+1 arrives and n+2 is asked for (by one team before, by the other in the middle of its work, so that the matrix units go on)
  for(int n=0;n<left;++n){ const int more_=min(QN-2,left-1-n); if(more_==2) here<2>(); else if(more_==1) here<1>(); else here<0>(); __syncthreads(); T_(0) const bool more=n+QN-1<left,mine=team==0||now.two; if(more&&(team==0||!mine)) ask(); T_(1)
    if(mine){ multiply(slot*QB,now.run==0,[&](){ if(more&&team) ask(); }); T_(2) if(now.run==RUN-1) leave(); T_(3) }
    on_(now); if(++slot==QN) slot=0; } }
// ---- the last step: average, bend, one weighted sum a place, in 32 bits throughout. X: what rise wrote
template<class T> __global__ void __launch_bounds__(256) last(int H,int W,Norm o,int nb,const uint4*__restrict__ X,const I8*__restrict__ Px,const float*__restrict__ v,float shift,float*__restrict__ Y){
  __shared__ float2 nm[32]; __shared__ float ab[64]; const int t=threadIdx.x,s=blockIdx.x/nb,b=blockIdx.x%nb,HW=H*W; all_groups(nm,Px,o,s); __syncthreads(); if(t<32) line(nm,o,32/o.G,t,ab[2*t],ab[2*t+1]); __syncthreads(); float a[32],e[32],c[32];
  UNROLL
  for(int k=0;k<32;++k) a[k]=ab[2*k],e[k]=ab[2*k+1],c[k]=v[k];
  const int p1=(b+1)*(HW/nb); for(int p=b*(HW/nb)+t;p<p1;p+=256){ const uint4*const x=X+((size_t)s*HW+(p&~15))*4+(p&15)/2; float y=shift; uint4 u[4];
    UNROLL
    for(int h=0;h<4;++h) u[h]=x[(h*2+(p&1))*8];
    UNROLL
    for(int h=0;h<4;++h){ const U4 z[4]={u[h].x,u[h].y,u[h].z,u[h].w};
      UNROLL
      for(int j=0;j<4;++j){ const int k=h*8+2*j; y=__fmaf_rn(c[k],bend<2>(__fmaf_rn(a[k],lo<T>(z[j]),e[k])),y); y=__fmaf_rn(c[k+1],bend<2>(__fmaf_rn(a[k+1],hi<T>(z[j]),e[k+1])),y); } }
    Y[(size_t)s*HW+p]=y; } }
// ---- handles, called as those of sizes.cu; one group a channel or fewer in all averages. half: bit 0 float16, bits 1 to 3: X lies in blocks of 16 channels (2), in eights (4) or in sixteens (8), otherwise channels last. K: channels last. S: as `last` reads it. V1, V3: weights as rise80.py lays them. Without stream and X: 80
extern "C" int risex(ST q,int half,int B,int H,int W,int CI,int C,int CK,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V1,const float*sh,const void*K,const void*V3,void*S,I8*P,int*over){ if(!q&&!X) return 80; if(H%RY||W%RX||CI!=64||C!=32||CK!=32) return -1; const Begin l={H,W,1,B,W/RX,H/RY,B*(W/RX)*(H/RY),0}; const Norm o=norm_(CI,(I8)(H/2)*(W/2),CI,eps,g,b); static_assert(RALL<=163840,"shared memory"); const int nb=min(units(),(B*(H/RY)*((W/RX+RC-1)/RC)+1)/2),wx=half&8?3:half&4?2:half>>1&1;
#define RISE(T) launch(rise<T>,nb,384,RALL,q,l,o,wx,(const uint4*)X,Px,(const uint4*)V1,sh,(const uint4*)K,(const uint4*)V3,(uint4*)S,P,over)
  return half&1?RISE(HF):-1; }
extern "C" int lastx(ST q,int half,int B,int H,int W,int C,float eps,const float*g,const float*b,const void*X,const I8*Px,const float*v,float shift,float*Y){ if(!q&&!X) return 80; if(C!=32||W%16) return -1; const int HW=H*W,nb=max(1,HW/2048); if(HW%nb||(HW/nb)%16) return -1; const Norm o=norm_(C,(I8)HW,C,eps,g,b);
#define LAST(T) launch(last<T>,B*nb,256,2048,q,H,W,o,nb,(const uint4*)X,Px,v,shift,Y)
  return half&1?LAST(HF):-1; }
// B squares of h x h places below, CI channels -> C channels at twice the size: (128, 64) only; the levels with more channels are no faster this way than with the library's convolutions, so they get -1. nrm 0: X is bent already (Px, g, b unused)
extern "C" int liftx(ST q,int half,int nrm,int B,int h,int CI,int C,int G,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,const float*sh,void*U){ if(!q&&!X) return 80; if(h%8||(nrm&&CI%G)) return -1; Norm o; if(nrm) o=norm_(G,(I8)h*h,CI,eps,g,b); const int wx=half&8?3:half&4?2:half>>1&1;
#define LIFTS(T,I,O) { typedef LiftPlan<I,O> R; static_assert(R::ALL<=163840,"shared memory"); if(h*h%R::PL||(wx==3&&h%16)) return -1; const int nb=min(units(),B*h*h/R::PL*R::OG); return nrm?launch(lift<T,I,O,true>,nb,256,R::ALL,q,B,h,o,wx,(const uint4*)X,Px,(const uint4*)V,sh,(U4*)U):launch(lift<T,I,O,false>,nb,256,R::ALL,q,B,h,o,wx,(const uint4*)X,Px,(const uint4*)V,sh,(U4*)U); }
#define LIFTC(I,O) if(CI==I&&C==O&&(half&1)) LIFTS(HF,I,O)
  LIFTC(128,64) return -1; }
// U from liftx, K: C channels across, channels last or with half bit 1 in blocks of 16 -> S: C raw channels in sixteens, P their averages, one group a channel
extern "C" int crossx(ST q,int half,int B,int H,int W,int C,const void*U,const void*K,const void*V,void*S,I8*P,int*over){ if(!q&&!U) return 80; if(H%16||W%16) return -1; const Begin l={H,W,1,B,W/16,H/16,B*(W/16)*(H/16),0}; static_assert(QALL<=163840,"shared memory"); const int wk=half>>1&1;
#define CROSSC(O) if(C==O&&(half&1)) return launch(cross<HF,O>,min(units(),l.items*(O/64)),256,QALL,q,l,wk,(const uint4*)U,(const uint4*)K,(const uint4*)V,(U4*)S,P,over);
  CROSSC(64) return -1; }
