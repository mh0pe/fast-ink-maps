// The 3D layers 64 -> 64 in the middle of the focus nets (KD = 5 or 3 layers x 3x3 places, the places next to each other or two apart), for Ampere cards (A100: sm_80), as one flow: average, add, bend on the way in, multiply, round once, write, take the averages of the answers.
// The matrix units are the slow part, so the answers stay where they are and everything else comes past: a block keeps 7 layers x 8x8 places x 64 answers in the registers of eight warps; 16 inputs of all layers it needs lie in shared memory (twice: in use, being bent),
// and one layer of the kernel for those 16 inputs (twice: in use, arriving) makes a step. Four more warps fetch and bend. 24x24 places x 21 layers x 8 squares are 216 such pieces, two for each of the 108 units.
#include "ampere_m.h"
struct Mid{ int H,W,D,B,ry,rx,items; };
template<int KD_,int DIL_> struct Cut{ static const int KD=KD_,DIL=DIL_,ZL=7,NZ=ZL+KD-1,BW=8+2*DIL,NP=BW*BW,HAD=NP*16,LAD=2*HAD,NAD=NZ*LAD,CH=9*64*32,MW=8,LW=4,TH=(MW+LW)*32,LT=LW*32,JT=(2*NZ*NP+LT-1)/LT,JS=(JT+KD-1)/KD,WP=CH/16/LT; static const size_t ROOM=2*NAD+2*CH+64*8; };
struct Piece{ int it,s,z0,y0,x0; bool on; template<class M> DEVX void set(const M&l,int k,int end){ it=k; on=k<end; if(!on) return; const int dr=l.D/7; x0=k%l.rx*8; k/=l.rx; y0=k%l.ry*8; k/=l.ry; z0=k%dr*7; s=k/dr; } };
template<int N> DEV void together(){
#ifdef EMU
  meet(1,N);
#else
  asm volatile("bar.sync 1, %0;"::"n"(N):"memory");
#endif
}
#ifdef EMU
template<class T> DEV U4 pair(float a,float b){ return pack<T>(a,b); }
#else
template<class T> DEV U4 pair(float a,float b); template<> DEVX U4 pair<HF>(float a,float b){ U4 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; } template<> DEVX U4 pair<BF>(float a,float b){ U4 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; }
#endif
static const float A2=-1.44269504f;                                             // -1 / ln 2: with scales and shifts multiplied by it e^-y is 2^y', and the answer y' / (A2 (1 + 2^y'))
// NRM: average, scale and bend (otherwise the numbers go in as they are). RES: R is added before the bend. U: the bent numbers once more, as X lies, if wanted
template<class T,class G,bool NRM,bool RES> __global__ void __launch_bounds__(G::TH,1) mid(Mid l,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ R,uint4*__restrict__ U,const uint4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  static const int KD=G::KD,DIL=G::DIL,ZL=G::ZL,BW=G::BW,NP=G::NP,HAD=G::HAD,LAD=G::LAD,NAD=G::NAD,CH=G::CH,MW=G::MW,LT=G::LT,JS=G::JS,WP=G::WP,STEPS=4*KD,MB=ZL,NB=4;
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32; const U4 A0=where(shm),W0=A0+2*NAD,Q0=W0+2*CH; T0_ Piece p; const int i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x); p.set(l,i0,i1); if(!p.on) return;
  if(w<MW){                                                                     // ---- multiply. A warp holds two lines of eight places in all 7 layers, and 32 answers
    float c[MB][NB][4],m[NB][2]; const int wm=w%4,wn=w/4; const bool u1=i&1,u2=i&2; const U4 mine=(U4)((i>>4)*HAD+((2*wm+(i>>3&1))*BW+(i&7))*16),wmine=(U4)(wn*NB*256+i*16); UNROLL
    for(int n=0;n<NB;++n){ m[n][0]=m[n][1]=0; UNROLL
      for(int b=0;b<MB;++b) UNROLL
        for(int v=0;v<4;++v) c[b][n][v]=0; }
    __syncthreads(); int ab=0,wb=0;
    while(p.on){
      for(int g=0;g<4;++g){ for(int k=0;k<KD;++k){ T_(0) const U4 A=fresh(A0+(U4)ab*NAD+(U4)k*LAD+mine),W=fresh(W0+(U4)wb*CH+wmine); U4 a[2][4],r[2][NB/2][4];
          auto places=[&](int e,int d,int b){ grid4(a[e],A+(U4)(b*LAD+(d/3*BW+d%3)*DIL*16)); }; auto weights=[&](int e,int d){ UNROLL
            for(int n=0;n<NB;n+=2) grid4(r[e][n/2],W+(U4)(d*2048+n*256)); };
          places(0,0,0); weights(0,0); UNROLL
          for(int d=0;d<9;++d){ if(d<8) weights(~d&1,d+1); UNROLL
            for(int b=0;b<MB;++b){ const int q=d*MB+b; if(b+1<MB) places(~q&1,d,b+1); else if(d<8) places(~q&1,d+1,0); UNROLL
              for(int n=0;n<NB;++n) mma<T>(c[b][n],a[q&1],r[d&1][n/2]+(n&1)*2); } }
          wb^=1; T_(1) if(g==3&&k==KD-1){                                       // ---- all of it done: averages, round once, four lanes swap so that each holds whole pieces of 16 bytes, write
            uint4*const y0=Y+((size_t)((U4)(p.s*l.D+p.z0)*(U4)(l.H*l.W)+(U4)(p.y0+2*wm)*(U4)l.W+(U4)(p.x0+(i>>2)))*8+wn*4); UNROLL
            for(int b=0;b<MB;++b) UNROLL
              for(int n=0;n<NB;n+=2){ U4 d[4]; UNROLL
                for(int j=0;j<4;++j){ float&x=c[b][n+(j&1)][j&2],&y=c[b][n+(j&1)][(j&2)+1]; float*const u=m[n+(j&1)]; u[0]+=x; u[1]=__fmaf_rn(x,x,u[1]); u[0]+=y; u[1]=__fmaf_rn(y,y,u[1]); d[j]=pair<T>(x,y); x=y=0; }
                swap4(d,u1,u2); y0[(size_t)((U4)(b*l.H*l.W)+(u2?(U4)l.W:0u))*8+n+(u1?1:0)]=make_uint4(d[0],d[1],d[2],d[3]); }
            UNROLL
            for(int n=0;n<NB;++n){ UNROLL
              for(int v=0;v<2;++v) UNROLL
                for(int x=4;x<32;x*=2) m[n][v]+=__shfl_xor_sync(0xffffffffu,m[n][v],x);
              if(i<4) hand_sum(P+(size_t)p.s*24,8,64,(wn*NB+n)*8+2*i,m[n][0],m[n][1],over+p.s); m[n][0]=m[n][1]=0; } }
          T_(2) __syncthreads(); }
        ab^=1; }
      p.set(l,p.it+1,i1); } }
  else{                                                                         // ---- fetch and bend: during the KD steps of a run the next run's numbers, in KD shares; and in every step the next layer of the kernel
    const int h=t-MW*32,half=h&1; float2*const ab=(float2*)(shm+(Q0-A0)); int sq=-1;
    auto bring=[&](const Piece&b,int g,int buf,int share){ if(!b.on) return; float ka[8],kb[8]; if(NRM){ if(share==0){ if(b.s!=sq){ sq=b.s; if(h<64){ float r,q; finish(Px+((size_t)sq*o.G+h/(64/o.G))*3,o.N,o.cv,o.cm,o.eps,r,q); const float u=r*o.g[h]; ab[h]=make_float2(A2*u,A2*__fmaf_rn(u,-q,o.b[h])); } together<LT>(); } }
          const U4 q=Q0+(U4)((2*g+half)*64); UNROLL
          for(int k=0;k<8;k+=2){ const uint4 v=sh_get(q+k*8); ka[k]=__uint_as_float(v.x); kb[k]=__uint_as_float(v.y); ka[k+1]=__uint_as_float(v.z); kb[k+1]=__uint_as_float(v.w); } }
      U4 x[JS][4],r[RES?JS:1][4],in=0,has=0; const U4 to=A0+(U4)buf*NAD+(U4)half*HAD; const U4 own=(U4)(b.s*l.D)*(U4)(l.H*l.W); size_t at[JS]; UNROLL
      for(int j=0;j<JS;++j){ const int e=(h>>1)+(share*JS+j)*(LT/2),lz=e/NP,pl=e%NP,y=b.y0-DIL+pl/BW,xx=b.x0-DIL+pl%BW,z=b.z0-KD/2+lz; if(e<G::NZ*NP) has|=1u<<j; const bool ok=e<G::NZ*NP&&(unsigned)z<(unsigned)l.D&&(unsigned)y<(unsigned)l.H&&(unsigned)xx<(unsigned)l.W; at[j]=(size_t)(own+(U4)(z*l.H+y)*(U4)l.W+(U4)xx)*8+2*g+half; if(ok){ in|=1u<<j; const uint4 v=X[at[j]]; x[j][0]=v.x; x[j][1]=v.y; x[j][2]=v.z; x[j][3]=v.w; if(RES){ const uint4 q=R[at[j]]; r[RES?j:0][0]=q.x; r[RES?j:0][1]=q.y; r[RES?j:0][2]=q.z; r[RES?j:0][3]=q.w; } } else x[j][0]=x[j][1]=x[j][2]=x[j][3]=r[RES?j:0][0]=r[RES?j:0][1]=r[RES?j:0][2]=r[RES?j:0][3]=0; }
      if(NRM){ float y[JS][8]; UNROLL
        for(int j=0;j<JS;++j) UNROLL
          for(int k=0;k<8;++k){ y[j][k]=__fmaf_rn(ka[k],k&1?hi<T>(x[j][k/2]):lo<T>(x[j][k/2]),kb[k]); if(RES) y[j][k]=__fmaf_rn(A2,k&1?hi<T>(r[RES?j:0][k/2]):lo<T>(r[RES?j:0][k/2]),y[j][k]); }
        UNROLL
        for(int j=0;j<JS;++j) UNROLL
          for(int k=0;k<8;++k) y[j][k]*=over1(__fmaf_rn(A2,two(y[j][k]),A2)); UNROLL
        for(int j=0;j<JS;++j) UNROLL
          for(int k=0;k<4;++k) x[j][k]=in>>j&1?pair<T>(y[j][2*k],y[j][2*k+1]):0; }
      UNROLL
      for(int j=0;j<JS;++j) if(has>>j&1){ const int e=(h>>1)+(share*JS+j)*(LT/2),lz=e/NP,pl=e%NP,y=pl/BW-DIL,xx=pl%BW-DIL; const uint4 v=make_uint4(x[j][0],x[j][1],x[j][2],x[j][3]); sh_put(to+(U4)(lz*LAD+pl*16),v); if(RES) if(U&&(unsigned)y<8u&&(unsigned)xx<8u&&(unsigned)(lz-KD/2)<(unsigned)ZL) U[at[j]]=v; } };
    auto weigh=[&](int n,int buf){ const uint4*const f=V+(size_t)n*(CH/16); const U4 to=W0+(U4)buf*CH; UNROLL
      for(int e=0;e<WP;++e) ask16(to+(U4)(h+e*LT)*16,f+h+e*LT); };
    Piece b=p; for(int k=0;k<KD;++k) bring(b,0,0,k); weigh(0,0); asked(); here<0>(); __syncthreads(); int ab_=0,wb=0;
    while(p.on){ const bool more=p.it+1<i1; for(int g=0;g<4;++g){ if(g==3) b.set(l,p.it+1,i1); for(int k=0;k<KD;++k){ const int n=g*KD+k+1; T_(0) if(n<STEPS||more) weigh(n<STEPS?n:0,wb^1); asked(); bring(b,g==3?0:g+1,ab_^1,k); T_(1) here<0>(); wb^=1; T_(2) __syncthreads(); } ab_^=1; } p.set(l,p.it+1,i1); } } }
template<class T,class G,bool NRM,bool RES> static int go_(ST q,const Mid&l,const Norm&o,const void*X,const I8*Px,const void*R,void*U,const void*V,void*Y,I8*P,int*over){ return launch(mid<T,G,NRM,RES>,min(units(),l.items),G::TH,G::ROOM,q,l,o,(const uint4*)X,Px,(const uint4*)R,(uint4*)U,(const uint4*)V,(uint4*)Y,P,over); }
// X, R, U, Y: (B, D, H, W, 64) 16-bit; H, W multiples of 8, D of 7. Px: averages of X (Ga groups), or none: then the numbers go in as they are. R: added after the averages, or none; U: where the bent sum goes once more, or none. V: heavy() in mid80.py. P: whole-number sums of the answers, 8 groups. Without stream and X: the number of the weights' layout
extern "C" int midx(ST q,int half,int B,int D,int H,int W,int kd,int dil,int Ga,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*R,void*U,const void*V,void*Y,I8*P,int*over){
  if(!q&&!X) return 80; if(H%8||W%8||D%7||(Px&&64%Ga)||(R&&!Px)) return -1; Mid l={H,W,D,B,H/8,W/8,B*(D/7)*(H/8)*(W/8)}; const Norm o=norm_(Px?Ga:8,(I8)D*H*W,64,eps,g,b);
#define KIND(k,e) if(kd==k&&dil==e) return !Px?(half?go_<HF,Cut<k,e>,false,false>(q,l,o,X,Px,R,U,V,Y,P,over):go_<BF,Cut<k,e>,false,false>(q,l,o,X,Px,R,U,V,Y,P,over)):R?(half?go_<HF,Cut<k,e>,true,true>(q,l,o,X,Px,R,U,V,Y,P,over):go_<BF,Cut<k,e>,true,true>(q,l,o,X,Px,R,U,V,Y,P,over)):(half?go_<HF,Cut<k,e>,true,false>(q,l,o,X,Px,R,U,V,Y,P,over):go_<BF,Cut<k,e>,true,false>(q,l,o,X,Px,R,U,V,Y,P,over));
  KIND(5,1) KIND(5,2) KIND(3,1) return -2; }
