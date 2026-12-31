// Convolutions 3x3x3 with step 2 in the plane (and 1 or 2 in depth) for Ampere cards (A100: sm_80), as one flow: average and bend (SiLU) on the way in, multiply on the matrix units, round once, write, take the averages of the answers.
// One block a compute unit. It works through regions of TY x TX places of the answer; a step brings one run of 16 channels of one input layer of the region: (2 TY + 1) x (2 TX + 1) places, even lines before odd ones and even places before odd ones,
// so that every one of the nine neighbours is only another start and eight places side by side lie in one piece. Two trades share the block: MW warps multiply and keep the running answers in registers, HW warps send for the numbers two steps ahead and bend those of the next step.
// All meet once a step, so three buffers take turns: multiplied, bent, arriving.
//   step 1 in depth: layer after layer, all channels each; an input layer goes to three layers of answers, all weights of a part of the answers lie in shared memory.
//   step 2 in depth: 16 channels after 16 channels, for two layers of answers: first the odd input layers (they go to one or two of them), then the even ones; the weights of the next run arrive meanwhile, one layer of the kernel (tap) at a time.
#include "ampere_d.h"
struct Lay{ U4 layer,place,block; };                                            // in pieces of 16 bytes: from a layer, a place, 16 channels to the next
DEV size_t lies(const Lay&a,int z,int e){ return (size_t)((U4)z*a.layer+(U4)(e>>1)*a.block+(U4)(e&1)); }          // channels 8 e .. 8 e + 7 of layer z
struct Job{ int H,W,B,D,DO,C,CO,CI,parts,ry,rx,dr,items,Gb; Lay x,y; };          // H, W: of the answer; DO: layers of answers; CI: runs of 16 inputs; dr: runs of layers; items: regions in all
#ifdef EMU
DEV void grid2(U4*r,U4 at){ const int t=emu::cur,w=t/32*32,l=t%32; emu::lanebuf[t][8]=at; emu_together(4); U4 q[2]; for(int j=0;j<2;++j) memcpy(q+j,emu_at(emu::lanebuf[w+8*j+l/4][8],16)+l%4*4,4); emu_together(5); r[0]=q[0]; r[1]=q[1]; }
template<int N> DEV void together(){ meet(1,N); }
template<class T> DEV U4 pair(float a,float b){ return pack<T>(a,b); }
#else
DEV void grid2(U4*r,U4 at){ asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(r[0]),"=r"(r[1]):"r"(at)); }
template<int N> DEV void together(){ asm volatile("bar.sync 1, %0;"::"n"(N):"memory"); }          // only the warps that bend
template<class T> DEV U4 pair(float a,float b); template<> DEVX U4 pair<HF>(float a,float b){ U4 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; } template<> DEVX U4 pair<BF>(float a,float b){ U4 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; }          // two numbers rounded into one register (base.h's pack turns the card's own NaN into -0 with bf16)
#endif
template<int SD_,int N_,int TY_,int TX_,int MW_,int LW_,int MB_,int NB_> struct Plan{ static const int SD=SD_,N=N_,TY=TY_,TX=TX_,MW=MW_,LW=LW_,MB=MB_,NB=NB_,
  LV=SD==1?3:2,BX=2*TX+1,BY=2*TY+1,NP=BX*BY,HAD=(NP+7)/8*128,NAD=2*HAD,WM=TY*TX/(16*MB),WN=N/(8*NB),TH=(MW+LW)*32,LT=LW*32,JP=(2*NP+LT-1)/LT,TAP=9*N*32,KW=3*TAP,RUN=TX==16?1:2,OUT=MB*(NB/2)+(NB&1?MB/2:0);
  static_assert(WM*WN==MW&&WM*MB*16==TY*TX&&WN*NB*8==N&&(TX==8||TX==16)&&(NB%2==0||MB%2==0)&&JP<=32,"plan");
  static size_t room(int C,int CI){ return 2*NAD+(SD==1?CI:1)*KW+C*8; } };
// a step of a block's work: item, input layer (number q of the item's list), run g of 16 inputs, buffer
template<class G> struct Step{ int it,end,q,nq,g,buf,part,s,y0,x0,z0,z1; bool on;
  DEVX void item(const Job&l){ on=it<end; if(!on) return; const int R=l.ry*l.rx*l.dr; int k=it; part=k/(l.B*R); k%=l.B*R; s=k/R; k%=R; const int e=k%l.dr; k/=l.dr; y0=k/l.rx*G::TY; x0=k%l.rx*G::TX; z0=l.DO*e/l.dr; z1=l.DO*(e+1)/l.dr; q=g=0; nq=G::SD==1?min(z1,l.D-1)-max(z0-1,0)+1:z0?5:4; }
  DEVX void next(const Job&l){ buf^=1; if(!on) return; if(G::SD==1){ if(++g<l.CI) return; g=0; if(++q<nq) return; } else{ if(++q<nq) return; q=0; if(++g<l.CI) return; } g=q=0; ++it; item(l); }
  DEVX int layer()const{ return (G::SD==1?max(z0-1,0):max(2*z0-1,0))+q; }
  DEVX int stage()const{ return q+(z0?0:1); } };                                 // step 2 in depth: input layer 2 z0 - 1 + stage: kernel layer 0, 1, 2 for answer z0 at stage 0, 1, 2 and for z0 + 1 at stage 2, 3, 4
static const float A2=-1.44269504f;                                             // -1 / ln 2: with scales and shifts multiplied by it e^-y is 2^y', and the answer y' / (A2 (1 + 2^y'))
template<class T,class G> __global__ void __launch_bounds__(G::TH,1) flow(Job l,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  static const int SD=G::SD,N=G::N,TY=G::TY,TX=G::TX,MW=G::MW,LW=G::LW,MB=G::MB,NB=G::NB,LV=G::LV,BX=G::BX,NP=G::NP,HAD=G::HAD,NAD=G::NAD,WM=G::WM,TH=G::TH,LT=G::LT,JP=G::JP,TAP=G::TAP,KW=G::KW,RUN=G::RUN,DN=SD==1?3*N*32:N*32;
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32; const U4 A0=where(shm),W0=A0+2*NAD,Q0=W0+(SD==1?l.CI:1)*KW; T0_
  Step<G> p; p.it=(int)((I8)blockIdx.x*l.items/gridDim.x); p.end=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x); p.buf=0; p.item(l); if(!p.on) return;
  // weights: [part][run of 16 inputs]: step 1 in depth: [neighbour][layer of answers z-1, z, z+1][8 answers][half][answer][8 inputs]; step 2: [layer of the kernel][neighbour][8 answers][half][answer][8 inputs]
  auto load=[&](){ const int n=(SD==1?l.CI:1)*KW/16; const uint4*const f=V+(size_t)(p.part*l.CI+(SD==1?0:p.g))*(KW/16); for(int c=t;c<n;c+=TH) sh_put(W0+(U4)c*16,f[c]); }; int pw=p.part; const int first=p.it; (void)first; load();
  if(w<MW){                                                                     // ---- multiply. A warp holds MB x 16 places and NB x 8 answers of LV layers
    float c[LV][MB][NB][4],m[NB][2]; const int wm=w%WM,wn=w/WM,b0=wm*MB,odd=wn*NB&1; const bool u1=i&1,u2=i&2; const U4 mine=(U4)((i>>4)*HAD)+(U4)((RUN==1?i&15:(i>>3&1)*BX+(i&7))+b0*RUN*BX)*16,wmine=(U4)(wn*NB*256+i*16);
#define ALL_(k) UNROLL \
    for(int b=0;b<MB;++b) \
      UNROLL \
      for(int n=0;n<NB;++n) \
        UNROLL \
        for(int v=0;v<4;++v) k
    ALL_((c[0][b][n][v]=0,c[1][b][n][v]=0,c[LV-1][b][n][v]=0)); UNROLL
    for(int n=0;n<NB;++n) m[n][0]=m[n][1]=0;
    // finished answers leave in small pieces that lie between the matrix instructions of the next step: averages, round once, four lanes swap so that each holds whole pieces of 16 bytes, write, clear. A group of four pieces: both halves of 16 answers at two places, or of an odd last half four places
    uint4*yp=0; int fs=0,fp=0; auto aim=[&](int zo){ fs=p.s; fp=p.part; yp=Y+lies(l.y,p.s*l.DO+zo,(p.part*(N/8)+wn*NB)&~1)+(size_t)((U4)(p.y0+b0*RUN)*(U4)l.W+(U4)(p.x0+(i>>2)))*l.y.place; };
    auto out=[&](auto K_,int v){ static const int K=decltype(K_)::v,EV=MB*(NB/2); const bool ev=v<EV; const int n=ev?v%(NB/2>0?NB/2:1)*2:NB-1,b=ev?v/(NB/2>0?NB/2:1):(v-EV)*2; U4 d[4]; UNROLL
      for(int k=0;k<4;++k){ const int bb=ev?b:b+(k>>1),nn=ev?n+(k&1):n,f=ev?k>>1:k&1; float&g=c[K][bb][nn][2*f],&h=c[K][bb][nn][2*f+1]; m[nn][0]+=g; m[nn][1]=__fmaf_rn(g,g,m[nn][1]); m[nn][0]+=h; m[nn][1]=__fmaf_rn(h,h,m[nn][1]); d[k]=pair<T>(g,h); g=h=0; }
      swap4(d,u1,u2); const int nn=ev?n+(u1?1:0):n,bb=ev?b:b+(u2?1:0),f=ev?(u2?1:0):(u1?1:0); yp[(size_t)((U4)((odd+nn)>>1)*l.y.block+(U4)((odd+nn)&1)+((U4)(bb*RUN+(RUN==2?f:0))*(U4)l.W+(U4)(RUN==1?f*8:0))*l.y.place)]=make_uint4(d[0],d[1],d[2],d[3]); };
    auto leave=[&](auto K_){ UNROLL
      for(int v=0;v<G::OUT;++v) out(K_,v); };
    // an item's sums, first over the lanes with the same answers, then as whole numbers into the square's table
    auto tell=[&](){ UNROLL
      for(int n=0;n<NB;++n){ UNROLL
        for(int v=0;v<2;++v) UNROLL
          for(int x=4;x<32;x*=2) m[n][v]+=__shfl_xor_sync(0xffffffffu,m[n][v],x);
        if(i<4) hand_sum(P+(size_t)fs*l.Gb*3,l.Gb,l.CO,fp*N+(wn*NB+n)*8+2*i,m[n][0],m[n][1],over+fs); m[n][0]=m[n][1]=0; } };
    // the products of a run with the slots K0 .. K1 - 1 of the answers; meanwhile slot GO (or none: -1) leaves
    auto mult=[&](auto k0_,auto k1_,auto go_,U4 A,const U4*wa){ static const int K0=decltype(k0_)::v,K1=decltype(k1_)::v,GO=decltype(go_)::v; static const bool FEW=LV*MB*NB>=32; U4 a[FEW?2:MB][4],r[2][(NB+1)/2][4],wk[LV]; UNROLL
      for(int k=K0;k<K1;++k) wk[k]=fresh(wa[k]); A=fresh(A);
      auto places=[&](int d,int b,int to){ const int dy=d/3,dx=d%3; grid4(a[to],A+(U4)((dy==1?TY+1:dy>>1)*BX+(dx==1?TX+1:dx>>1)+b*RUN*BX)*16); };
      auto weights=[&](int e,int d,int k){ UNROLL
        for(int n=0;n<NB;n+=2) if(n+1<NB) grid4(r[e][n/2],wk[k]+(U4)(d*DN+n*256)); else grid2(r[e][n/2],wk[k]+(U4)(d*DN+n*256)); };
      if(FEW) places(0,0,0); else UNROLL                                        // few registers left: the places of two instructions wait at a time, and are loaded again for the second layer of answers
        for(int b=0;b<MB;++b) places(0,b,b); weights(0,0,K0);
      UNROLL
      for(int d=0;d<9;++d)
        UNROLL
        for(int k=K0;k<K1;++k){ const int s=d*(K1-K0)+k-K0,e=s&1; if(k+1<K1) weights(e^1,d,k+1); else if(d<8) weights(e^1,d+1,K0); if(GO>=0&&s<G::OUT) out(Int<(GO>=0?GO:0)>(),s);
          UNROLL
          for(int b=0;b<MB;++b){ const int q=s*MB+b; if(FEW){ if(b+1<MB) places(d,b+1,~q&1); else if(k+1<K1) places(d,0,~q&1); else if(d<8) places(d+1,0,~q&1); } UNROLL
            for(int n=0;n<NB;++n) mma<T>(c[k][b][n],a[FEW?q&1:b],r[e][n/2]+(n&1)*2); if(!FEW&&k==K1-1&&d<8) places(d+1,b,b); } }
      if(GO>=0) UNROLL
        for(int v=9*(K1-K0);v<G::OUT;++v) out(Int<(GO>=0?GO:0)>(),v); };
    bool pend=false; __syncthreads();
    while(p.on){ T_(0) if(SD==1&&p.part!=pw){ pw=p.part; load(); __syncthreads(); } const int z=p.layer(); const U4 A=A0+(U4)p.buf*NAD+mine; U4 wa[LV];
      if(SD==1){ const int K0=z-1>=p.z0?0:z>=p.z0?1:2,K1=z+1<p.z1?3:z<p.z1?2:1; UNROLL
        for(int k=0;k<LV;++k) wa[k]=W0+(U4)p.g*KW+(U4)(k*N*32)+wmine;
        if(pend){ if(K1>1) mult(Int<0>(),Int<2>(),Int<LV-1>(),A,wa); else mult(Int<0>(),Int<1>(),Int<LV-1>(),A,wa); if(K1==3) mult(Int<LV-1>(),Int<LV>(),Int<-1>(),A,wa); pend=false; }          // the slot that was finished last leaves first and takes its share of this layer afterwards
        else if(K0==0) K1==3?mult(Int<0>(),Int<LV>(),Int<-1>(),A,wa):K1==2?mult(Int<0>(),Int<2>(),Int<-1>(),A,wa):mult(Int<0>(),Int<1>(),Int<-1>(),A,wa); else if(K0==1) mult(Int<1>(),Int<LV>(),Int<-1>(),A,wa); else mult(Int<LV-1>(),Int<LV>(),Int<-1>(),A,wa); T_(1)
        if(p.g==l.CI-1){ if(p.q==p.nq-1){ aim(z-1); leave(Int<0>()); if(z==l.D-1){ aim(z); leave(Int<1>()); } tell(); ALL_((c[0][b][n][v]=0,c[1][b][n][v]=0,c[LV-1][b][n][v]=0)); }
          else{ ALL_({ const float u=c[0][b][n][v]; c[0][b][n][v]=c[1][b][n][v]; c[1][b][n][v]=c[LV-1][b][n][v]; c[LV-1][b][n][v]=u; }); if(K0==0){ aim(z-1); pend=true; } } } }
      else{ const int st=p.stage(); wa[0]=W0+wmine+(U4)min(st,2)*TAP; wa[1]=W0+wmine+(U4)max(st-2,0)*TAP;
        if(st<2){ if(pend){ mult(Int<0>(),Int<1>(),Int<1>(),A,wa); tell(); pend=false; } else mult(Int<0>(),Int<1>(),Int<-1>(),A,wa); } else if(st==2) mult(Int<0>(),Int<2>(),Int<-1>(),A,wa); else if(pend){ mult(Int<1>(),Int<2>(),Int<0>(),A,wa); pend=false; } else mult(Int<1>(),Int<2>(),Int<-1>(),A,wa); T_(1)
        if(p.g==l.CI-1&&(st==2||st==4)){ aim(p.z0+(st>>2)); pend=true; } } T_(2)
      p.next(l); __syncthreads(); }
    if(SD==2&&pend){ leave(Int<1>()); tell(); } }
  else{                                                                         // ---- fetch and bend. A thread takes 8 channels (the same half always) of every LT/2-th place, in the picture's order. The raw numbers of the step after the next wait in registers; as soon as three pieces are bent, the next three are sent for
    const int h=t-MW*32,half=h&1; U4 src[JP],dst[JP],top=0,left=0,mask=0; const U4 row=(U4)(2*l.W)*l.x.place; float2*const ab=(float2*)(shm+(Q0-A0)); int sq=-1; UNROLL
    for(int j=0;j<JP;++j){ const int e=h/2+j*(LT/2),y=e/BX,x=e%BX; src[j]=(U4)y*row+(U4)x*l.x.place; dst[j]=(U4)(((y&1?TY+1:0)+(y>>1))*BX+(x&1?TX+1:0)+(x>>1))*16; if(e<NP){ mask|=1u<<j; if(y==0) top|=1u<<j; if(x==0) left|=1u<<j; } }
    auto inside=[&](const Step<G>&a){ return mask&~(a.y0==0?top:0u)&~(a.x0==0?left:0u); };
    U4 raw[JP][4]; static const int GR=3,WP=(TAP/16+LT-1)/LT,WG=(WP*GR+JP-1)/JP;          // pieces bent together; pieces of a layer of the kernel a thread, and as many of them after each group
    // bend step b's numbers (they are in the registers), send for step a's, and for the weights at wf
    auto turn=[&](const Step<G>&b,const Step<G>&a,int tap,const uint4*wf){ if(b.on&&b.s!=sq){ sq=b.s; for(int c=h;c<l.C;c+=LT){ float r,m; finish(Px+((size_t)sq*o.G+c/(l.C/o.G))*3,o.N,o.cv,o.cm,o.eps,r,m); const float u=r*o.g[c]; ab[c]=make_float2(A2*u,A2*__fmaf_rn(u,-m,o.b[c])); } together<LT>(); }
      const U4 to=fresh(A0+(U4)b.buf*NAD+(U4)half*HAD),q=Q0+(U4)((2*b.g+half)*64),in=a.on?inside(a):0u; const uint4*const f=X+(I8)lies(l.x,a.s*l.D+a.layer(),2*a.g+half)+((I8)(2*a.y0-1)*(2*l.W)+(2*a.x0-1))*(I8)l.x.place; float ka[8],kb[8]; UNROLL
      for(int k=0;k<8;k+=2){ const uint4 v=sh_get(q+k*8); ka[k]=__uint_as_float(v.x); kb[k]=__uint_as_float(v.y); ka[k+1]=__uint_as_float(v.z); kb[k+1]=__uint_as_float(v.w); }
      const U4 wt=W0+(U4)(tap*TAP+h*16); UNROLL
      for(int j=0;j<JP;j+=GR){ float y[GR][8]; UNROLL
        for(int e=0;e<GR&&j+e<JP;++e) UNROLL
          for(int k=0;k<8;++k) y[e][k]=__fmaf_rn(ka[k],k&1?hi<T>(raw[j+e][k/2]):lo<T>(raw[j+e][k/2]),kb[k]); UNROLL
        for(int e=0;e<GR&&j+e<JP;++e) UNROLL
          for(int k=0;k<8;++k) y[e][k]*=over1(__fmaf_rn(A2,two(y[e][k]),A2)); UNROLL
        for(int e=0;e<GR&&j+e<JP;++e){ if(mask>>(j+e)&1) sh_put(to+dst[j+e],make_uint4(pair<T>(y[e][0],y[e][1]),pair<T>(y[e][2],y[e][3]),pair<T>(y[e][4],y[e][5]),pair<T>(y[e][6],y[e][7]))); if(in>>(j+e)&1){ const uint4 v=f[src[j+e]]; raw[j+e][0]=v.x; raw[j+e][1]=v.y; raw[j+e][2]=v.z; raw[j+e][3]=v.w; } }
        if(SD==2&&tap>=0) UNROLL
          for(int e=j/GR*WG;e<(j/GR+1)*WG&&e<WP;++e) if(h+e*LT<TAP/16) ask16(wt+(U4)(e*LT*16),wf+h+e*LT); }
      const U4 none=b.on?mask&~inside(b):0u; if(none) UNROLL
        for(int j=0;j<JP;++j) if(none>>j&1) sh_put(to+dst[j],make_uint4(0,0,0,0)); };
    Step<G> a=p,b=p; a.on=true; UNROLL
    for(int j=0;j<JP;++j) raw[j][0]=raw[j][1]=raw[j][2]=raw[j][3]=0;
    b.on=false; turn(b,a,-1,V); b=p; a.next(l); turn(b,a,-1,V); __syncthreads();
    while(p.on){ T_(0) if(SD==1&&p.part!=pw){ pw=p.part; load(); __syncthreads(); } a.next(l); b.next(l); int tap=-1; const uint4*wf=V;
      if(SD==2){ // step 2 in depth: a layer of the kernel is sent for as soon as the one at its place has been used for the last time: layers 0 and 1 for the next run (or item), layer 2 for this one
        const int st=p.stage(); int part=p.part,g=p.g; if(p.q==0&&(p.it!=first||p.g)) tap=2; else if(st>=3){ tap=st-3; if(++g==l.CI){ g=0; if(p.it+1>=p.end) tap=-1; else part=(p.it+1)/(l.B*l.ry*l.rx*l.dr); } } if(tap>=0) wf=V+(size_t)(part*l.CI+g)*(KW/16)+tap*(TAP/16); }
      turn(b,a,tap,wf); T_(1) if(SD==2){ asked(); here<0>(); } T_(2) p.next(l); __syncthreads(); T_(3) } } }
template<class T,class G> static int start(ST q,Job l,const Norm&o,const void*X,const I8*Px,const void*V,void*Y,I8*P,int*over){ if(l.H%G::TY||l.W%G::TX||l.CO%G::N) return -2; l.ry=l.H/G::TY; l.rx=l.W/G::TX; l.parts=l.CO/G::N; const int U=units(),n=l.ry*l.rx*l.parts;          // n: regions of a square
  if(G::SD==2) l.dr=l.DO/2; else if(!l.dr){          // into how many runs a square's layers are cut: what suits 8 and 16 squares on 108 units, whatever the batch and the card, for the averages of a run are added up in one piece (another cut, other last digits)
    float best=1e30f; for(int d=1;d<=9&&l.D/d>1;++d){ const float c=(float)(2*((8*n*d+107)/108)+(16*n*d+107)/108)*((float)l.D/d+(d>1?.9f:.2f)); if(c<best) best=c,l.dr=d; } } l.items=l.B*n*l.dr;
  return launch(flow<T,G>,min(U,l.items),G::TH,G::room(l.C,l.CI),q,l,o,(const uint4*)X,Px,(const uint4*)V,(uint4*)Y,P,over); }
// H, W: of the answer. way: +1 X in blocks of 16 channels, each a whole picture of a layer, +2 Y in blocks, otherwise a place's channels side by side. kind: 0, or 16 times the number of runs of layers. V: shrink() in down80.py. P, Px: whole numbers, three a group. Without stream and X: the number of the layout of the weights
extern "C" int downx(ST q,int half,int way,int kind,int B,int H,int W,int D,int C,int CO,int sd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,void*Y,I8*P,int*over){
  if(!q&&!X) return 80; if(C%16||CO%16||C%Ga||CO%Gb||(CO/Gb)%2||(sd!=1&&sd!=2)||(sd==2&&D%4)) return -1; Job l={}; l.H=H; l.W=W; l.B=B; l.D=D; l.DO=D/sd; l.C=C; l.CO=CO; l.CI=C/16; l.Gb=Gb; l.dr=kind>>4; const U4 n4=4*H*W,n1=H*W;
  if(way&1) l.x={(U4)(C/16)*n4*2,2,n4*2}; else l.x={n4*(U4)(C/8),(U4)(C/8),2}; if(way&2) l.y={(U4)(CO/16)*n1*2,2,n1*2}; else l.y={n1*(U4)(CO/8),(U4)(CO/8),2}; const Norm o=norm_(Ga,(I8)D*n4,C,eps,g,b);
#define PLAN(c,co,s,...) if(C==c&&CO==co&&sd==s) return half?start<HF,Plan<s,__VA_ARGS__>>(q,l,o,X,Px,V,Y,P,over):start<BF,Plan<s,__VA_ARGS__>>(q,l,o,X,Px,V,Y,P,over);
#ifdef PLANS
  PLANS
#else
  PLAN(16,32,1, 32,16,8,4,4,2,4)
  PLAN(32,48,1, 48,16,8,8,4,2,3)
  PLAN(48,64,1, 32,8,8,4,4,2,2)
  PLAN(48,96,2, 96,16,8,8,4,4,3)
  if(H%12==0) PLAN(96,256,2, 128,12,8,8,4,3,4)
  PLAN(96,256,2, 128,8,8,8,4,2,4)
#endif
  return -3; }
