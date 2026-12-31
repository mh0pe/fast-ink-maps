// The volumetric start of Reader V5 for Ampere cards (A100: sm_80). The first convolution (one number a place and layer in, 16 out) is cheap on the matrix units, so it is worked out wherever its bent layers are needed; they are never written to the card's memory.
//   pickx: the depth choice of the first level, straight from the picture: first convolution, averaged and bent; depth convolution, averaged and bent; 4 heads, softmax over the 16 layers; the weighted sum and the largest value of the bent layers, the depth's mean and spread; the 1x1 convolution behind them, whose answers are written and averaged.
//   fallx: first look and step down in one: averages and bends the first convolution, averages the depth convolution (3 layers, 16 -> 16) of the bent layers, and takes them through the first step down (3x3x3, every second layer, line and place, 16 -> 48), whose answers are written and averaged.
// Averages: 32-bit float sums over a small chunk that depends on the place in the square only, then whole numbers, so a square gives the same whatever stands beside it.
#include "ampere_b.h"
struct Shift{ float v[16][16]; };                                              // the depth convolution's shift, for each layer and channel
// ---- the first convolution for 16 places and the two layers 2j and 2j+1. The picture's numbers lie in shared memory as words of two (word j: numbers 2j and 2j+1; number 0 is a zero, number z+1 is layer z), one plane a word, one word a place, XS words a line. Both layers need words j and j+1 of the nine neighbours only:
// of a neighbour's three numbers two lie in one word (the pair), the third is half of the other word. Nine pairs, five of the thirds as they are and four put together to two words fill the 16 pairs of numbers that two matrices of 16 x 16 have a row.
// A lane (r, g) needs the neighbours g, g+4 and 8 of its two places: with 42 words a line the 32 words of a load lie in 32 different columns of shared memory (or are the same)
static const int XS=42;
struct Side{ U4 a,b,c,ce,co,ae,ao,be,bo; };                                    // where the three neighbours lie, which word of the third, how halves are put together (for the even and the odd layer)
DEV Side side(int g,U4 plane){ Side s; auto at=[&](int q){ return (U4)((q/3)*XS+q%3)*4; }; s.a=at(g); s.b=at(g+4); s.c=at(8); s.ce=g==2?plane:0; s.co=g==3?plane:0; s.ae=g==3?0x5410u:0x3210u; s.ao=g==3?0x7632u:0x3210u; s.be=g<2?0x3210u:g==2?0x5410u:0x7654u; s.bo=g<2?0x3210u:g==2?0x7632u:0x7654u; return s; }
// a[layer][matrix][4]: the lane's share for places r (h=0) and r+8 (h=1); x: address of word j of the place's first neighbour
DEV void rows27(U4 a[2][2][4],const Side&s,U4 plane,int h,U4 x){ const U4 a0=sh_4(x+s.a),a1=sh_4(x+s.a+plane),b0=sh_4(x+s.b),b1=sh_4(x+s.b+plane),ce=sh_4(x+s.c+s.ce),co=sh_4(x+s.c+s.co);
  a[0][0][h]=a0; a[0][0][h+2]=b0; a[0][1][h]=pick_(a1,b1,s.ae); a[0][1][h+2]=pick_(b1,ce,s.be); a[1][0][h]=a1; a[1][0][h+2]=b1; a[1][1][h]=pick_(a0,b0,s.ao); a[1][1][h+2]=pick_(b0,co,s.bo); }
// SiLU of N numbers that carry the factor KS already: x = KS y with KS = -log2(e), y/(1+e^-y) = x/(KS+KS 2^x). SH numbers (1, 2 or 4) share one 1/x; then x has to stop somewhere, so that the shared product doesn't get too large: below y = -21.8 the answer is smaller than half of the smallest 16-bit float
#ifndef FS_
#define FS_ 1
#endif
static const float KS=-1.44269504f;
template<int N,int SH> DEV void bends(float*x){ float d[N]; const float top=SH==4?30.9f:31.5f;
  UNROLL
  for(int k=0;k<N;++k){ if(SH>1) x[k]=upto(x[k],top); d[k]=__fmaf_rn(KS,two(x[k]),KS); }
  UNROLL
  for(int k=0;k<N;k+=SH){ float s[4];
    if(SH==1) s[0]=over1(d[k]); if(SH==2){ const float r=over1(d[k]*d[k+1]); s[0]=r*d[k+1]; s[1]=r*d[k]; }
    if(SH==4){ const float p=d[k]*d[k+1],q=d[k+2]*d[k+3],r=over1(p*q),rp=r*q,rq=r*p; s[0]=rp*d[k+1]; s[1]=rp*d[k]; s[2]=rq*d[k+3]; s[3]=rq*d[k+2]; }
    UNROLL
    for(int e=0;e<SH;++e) x[k+e]*=s[e]; } }
// words J0..J1-1 of the picture's numbers for YY x XN places, the first of them (y0,x0) of square s, into planes of shared memory; what lies outside is zero. n threads share the work, t is one of them
template<int J0,int J1,int YY,int XN> DEV void bring(int H,int W,int s,int y0,int x0,const U4*X,U4 to,U4 plane,int t,int n){ for(int c=t;c<YY*XN;c+=n){ const int y=c/XN,x=c%XN,yy=y0+y,xx=x0+x; const bool in=yy>=0&&xx>=0&&yy<H&&xx<W; const U4*const from=X+((size_t)((U4)s*H+yy)*W+xx)*12; const U4 d=to+(U4)(y*XS+x)*4;
    UNROLL
    for(int j=J0;j<J1;++j) if(in) ask4(d+j*plane,from+j); else put_4(d+j*plane,0); } asked(); }
// the four numbers of 32 lanes that belong to the same channels, added up; then into the table
DEV float over8(float f){ f+=__shfl_xor_sync(0xffffffffu,f,4); f+=__shfl_xor_sync(0xffffffffu,f,8); return f+__shfl_xor_sync(0xffffffffu,f,16); }
// ---- pickx. A tile: 16 lines x 32 places. Every warp works alone, 16 places of a line after the other, through all layers from the top down; only the picture's numbers lie in shared memory (this tile's and the next one's), everything else stays in registers.
// The bent numbers go into the next matrix instruction as 32-bit floats with 11 digits (tf32): a matrix instruction leaves its answers as the next one takes them, and nothing has to be packed (which would take as long as e^x)
// Softmax on the way: the weights are counted from the first layer's logit, 2^(l - l0); if a sum leaves the range of floats, the warp does its places again, counted from the largest logit
#ifndef PW_
#define PW_ 8
#endif
#ifndef SH_
#define SH_ 2
#endif
#ifndef BS_
#define BS_ 0
#endif
#ifndef RA_
#define RA_ 0
#endif
#ifndef D16_
#define D16_ 1
#endif
#define D16 (D16_&&std::is_same<T,HF>::value)                                  // the depth convolution in 16 bits; bf16 keeps the 11 digits
static const int PW=PW_,PY=PW==12?24:16,PX=32,PP=(PY+2)*XS*4,PBUF=9*PP,PQ=3*PBUF,PK=PQ+2048,PZ=PK+144,PTH=PW*32,PALL=PZ+6*512; static_assert(PBUF%16==0,"copies");      // three tiles of numbers, the 1x1 convolution's weights, depths and their squares, the depth convolution's weights
// is one of the two numbers of a word not finite?
template<class T> DEV U4 odd2(U4 v){ const bool h=sizeof(T)==sizeof(HF)&&std::is_same<T,HF>::value; return ((v&(h?0x7C007C00u:0x7F807F80u))+(h?0x04000400u:0x00800080u))&0x80008000u; }
template<class T> __global__ void __launch_bounds__(PTH,1) pick(Begin l,Norm o,Norm on_,const U4*__restrict__ X,const I8*__restrict__ Px,const U4*__restrict__ V,Shift zb,const I8*__restrict__ Pn,I8*__restrict__ P,uint4*__restrict__ Y,float4*__restrict__ Fo,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),NT=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)-i0; if(NT<=0) return; T0_
  const U4 S=where(shm); const Side sd=side(g,PP); const bool g1=g&1,g2=g&2; U4 b1[2][2][4]; float bz[3][2][2][2],bh[2][2],A[4],E[4],An[4],En[4]; const auto wf=[&](int k){ return __uint_as_float(V[k*32+i]); };
  UNROLL
  for(int k=0;k<16;++k) b1[k>>3][k>>2&1][k&3]=V[k*32+i];
  UNROLL
  for(int k=0;k<24;++k) bz[k>>3][k>>2&1][k>>1&1][k&1]=wf(16+k);
  UNROLL
  for(int k=0;k<4;++k) bh[k>>1][k&1]=wf(40+k);
  for(int c=t;c<512;c+=PTH) put_4(S+PQ+c*4,V[44*32+c]);
  if(t<36){ const int z=t%18-1; const float a=__fmaf_rn((float)z,2.f/15.f,-1.f); put_4(S+PK+t*4,__float_as_uint(t<18?a:a*a)); }
  U4 bd[3][2][2]; if(D16)
    UNROLL
    for(int k=0;k<12;++k) bd[k>>2][k>>1&1][k&1]=V[(60+k)*32+i];
  if(BS_&&w<6) sh_put(S+PZ+w*512+i*16,make_uint4(V[(16+w*4)*32+i],V[(17+w*4)*32+i],V[(18+w*4)*32+i],V[(19+w*4)*32+i]));
  Spot p=spot(l,i0,PY,PX); int sq=-1; bring<0,9,PY+2,PX+2>(l.H,l.W,p.s,p.y-1,p.x-1,X,S,PP,t,PTH);
  for(int n=0;n<NT;++n){ const U4 buf=S+(U4)(n%3)*PBUF; Spot nx=p; on(l,nx,PY,PX); T_(0) if(n+1<NT){ bring<0,9,PY+2,PX+2>(l.H,l.W,nx.s,nx.y-1,nx.x-1,X,S+(U4)((n+1)%3)*PBUF,PP,t,PTH); here<1>(); } else here<0>(); __syncthreads(); T_(1)
    if(p.s!=sq){ sq=p.s;
      UNROLL
      for(int e=0;e<4;++e){ const int c=8*(e>>1)+2*g+(e&1); float rr,mm; finish(Px+((size_t)sq*o.G+c/(16/o.G))*3,o.N,o.cv,o.cm,o.eps,rr,mm); float a=rr*o.g[c]; A[e]=a*KS; E[e]=__fmaf_rn(a,-mm,o.b[c])*KS; finish(Pn+((size_t)sq*on_.G+c/(16/on_.G))*3,on_.N,on_.cv,on_.cm,on_.eps,rr,mm); a=rr*on_.g[c]; An[e]=a*KS; En[e]=__fmaf_rn(a,-mm,on_.b[c])*KS; } }
    U4 odd=0;                                                                   // numbers that aren't finite would get lost in the rounding below: count them here
    for(int c=t;c<PY*PX;c+=PTH){ const U4 at=buf+(U4)((c/PX+1)*XS+c%PX+1)*4;
      UNROLL
      for(int j=0;j<9;++j) odd|=odd2<T>(sh_4(at+j*PP)); }
    if(odd) atomicAdd(over+p.s,1);
    float m[4]={0,0,0,0},q[4]={0,0,0,0}; const U4 tk=S+PK+(g1?72:0);
    ONCE
    for(int k=w;k<2*PY;k+=PW){ const int y=k>>1,x0=(k&1)*16; const U4 at=buf+(U4)(y*XS+x0+r)*4; float R[4],s0[4],s1[4],mix[2][4],top[2][4]; U4 most[4];                       // R: the logit the weights are counted from, times log2(e); sums of the weights, and of the weights times the depth (lanes 0 and 2) or its square (lanes 1 and 3: two lanes have the same heads); [channels 0..7 | 8..15][place r | r+8, two channels]
      auto go=[&](auto mode_){ static const int MODE=decltype(mode_)::v; float f1[2][4],rest[2][4]; U4 w1[4];                                       // MODE 0: counted from the first layer; 1: only looks for the largest logits; 2: counted from those. f1: the last layer bent, rest: the depth convolution's next answer as far as it has come
        UNROLL
        for(int e=0;e<4;++e){ s0[e]=s1[e]=0;
          UNROLL
          for(int v=0;v<2;++v) mix[v][e]=0,top[v][e]=-1e30f; }
        auto take=[&](float tz,bool first,const float*h,const float f[2][4],const U4*w2){
          if(D16&&MODE!=1)
            UNROLL
            for(int e=0;e<4;++e) most[e]=first?w2[e]:max2<T>(most[e],w2[e]);
          UNROLL
          for(int e=0;e<4;++e){ if(MODE==1){ R[e]=first?h[e]*-KS:fmaxf(R[e],h[e]*-KS); continue; } if(MODE==0&&first) R[e]=h[e]*-KS; const float c=two(__fmaf_rn(h[e],-KS,-R[e])); const int v=e&1,b=e&2; s0[e]+=c; s1[e]=__fmaf_rn(c,tz,s1[e]);
            UNROLL
            for(int u=b;u<b+2;++u) { mix[v][u]=__fmaf_rn(c,f[v][u],mix[v][u]); if(!D16) top[v][u]=fmaxf(top[v][u],f[v][u]); } } };
        auto look=[&](float d[2][4],float*h){ float x[2][4];                    // a layer's answers of the depth convolution, averaged and bent, through the heads: h[place][heads 0, 2 or 1, 3]
          UNROLL
          for(int e=0;e<8;++e) x[e>>2][e&3]=__fmaf_rn(An[(e>>2)*2+(e&1)],d[e>>2][e&3],En[(e>>2)*2+(e&1)]);
          bends<8,SH_>(x[0]);
          UNROLL
          for(int e=0;e<8;++e) x[e>>2][e&3]=RA_?__uint_as_float(__float_as_uint(x[e>>2][e&3])+0x1000u):r11(x[e>>2][e&3]);             // RA_: the matrix unit takes the first 11 digits and leaves the rest
          const float none[4]={0,0,0,0}; mma_t_from(h,none,x[0],bh[0]); mma_t(h,x[1],bh[1]); };
        auto pair=[&](int j,auto first_){ static const bool FIRST=decltype(first_)::v; U4 a[2][2][4]; float c[2][2][4],f[2][2][4],d[2][4],e_[2][4]; U4 w2[2][4];                     // layers 2j and 2j+1 bent; with them the depth convolution's answers 2j-1 and 2j are complete
          UNROLL
          for(int h=0;h<2;++h) rows27(a,sd,PP,h,at+(U4)j*PP+h*32);
          UNROLL
          for(int e=0;e<2;++e)
            UNROLL
            for(int z=0;z<2;++z)
              UNROLL
              for(int v=0;v<2;++v) if(e==0) mma0<T>(c[z][v],a[z][0],b1[z][0]+2*v); else mma<T>(c[z][v],a[z][1],b1[z][1]+2*v);
          UNROLL
          for(int z=0;z<2;++z){
            UNROLL
            for(int e=0;e<8;++e) f[z][e>>2][e&3]=__fmaf_rn(A[(e>>2)*2+(e&1)],c[z][e>>2][e&3],E[(e>>2)*2+(e&1)]);
            bends<8,SH_>(f[z][0]);
            UNROLL
            for(int e=0;e<8;++e) if(!D16) f[z][e>>2][e&3]=r11(f[z][e>>2][e&3]); else if(e&1){ const U4 a2=pack<T>(f[z][e>>2][e&2],f[z][e>>2][(e&2)+1]); w2[z][e>>1]=a2; f[z][e>>2][e&2]=lo<T>(a2); f[z][e>>2][(e&2)+1]=hi<T>(a2); } }
          const int z0=2*j; float wz[6][2][2]; if(!D16)
          UNROLL
          for(int s=0;s<6;++s) if(BS_){ const uint4 b=sh_get(S+PZ+s*512+i*16); wz[s][0][0]=__uint_as_float(b.x); wz[s][0][1]=__uint_as_float(b.y); wz[s][1][0]=__uint_as_float(b.z); wz[s][1][1]=__uint_as_float(b.w); } else for(int e=0;e<4;++e) wz[s][e>>1][e&1]=bz[s>>1][s&1][e>>1][e&1];
          UNROLL
          for(int v=0;v<2;++v){ const float a0=zb.v[z0][8*v+2*g],a1=zb.v[z0][8*v+2*g+1],b0=zb.v[z0+1][8*v+2*g],b1_=zb.v[z0+1][8*v+2*g+1]; d[v][0]=d[v][2]=a0; d[v][1]=d[v][3]=a1; e_[v][0]=e_[v][2]=b0; e_[v][1]=e_[v][3]=b1_; }
          if(D16)
            UNROLL
            for(int s=0;s<3;++s)
              UNROLL
              for(int v=0;v<2;++v){ if(s||!FIRST) mma<T>(d[v],s?w2[s-1]:w1,bd[s][v]); if(s<2) mma<T>(e_[v],w2[s],bd[s][v]); if(s==0&&!FIRST) mma<T>(rest[v],w2[0],bd[2][v]); }
          else
          UNROLL
          for(int s=0;s<6;++s)
            UNROLL
            for(int v=0;v<2;++v){ const int u=s&1; if(s>1||!FIRST) mma_t(d[v],s<2?f1[u]:f[(s>>1)-1][u],wz[s][v]); if(s<4) mma_t(e_[v],f[s>>1][u],wz[s][v]); if(s<2&&!FIRST) mma_t(rest[v],f[0][u],wz[4+s][v]); }
          float h0[4],h1[4]; if(!FIRST) look(rest,h0); look(d,h1); const uint2 dz=sh_2(tk+(U4)j*8); if(!FIRST) take(__uint_as_float(dz.x),false,h0,f1,w1); take(__uint_as_float(dz.y),FIRST,h1,f[0],w2[0]);
          UNROLL
          for(int e=0;e<8;++e) rest[e>>2][e&3]=e_[e>>2][e&3],f1[e>>2][e&3]=f[1][e>>2][e&3],w1[e>>1]=w2[1][e>>1]; };
        pair(0,Int<1>());
        ONCE
        for(int j=1;j<8;++j) pair(j,Int<0>());
        float h[4]; look(rest,h); take(__uint_as_float(sh_4(tk+64)),false,h,f1,w1); };
      go(Int<0>()); bool far=false;
      UNROLL
      for(int e=0;e<4;++e) far|=!(s0[e]<1e30f);
      if(any_lane(far)){ go(Int<1>()); go(Int<2>()); }
      float yy[2][4];
      UNROLL
      for(int e=0;e<4;++e){ const float one=over1(s0[e]); const int v=e&1,b=e&2; s1[e]*=one; yy[0][e]=yy[1][e]=0;
        UNROLL
        for(int u=b;u<b+2;++u) mix[v][u]=r11(mix[v][u]*one),top[v][u]=D16?(u&1?hi<T>(most[2*v+(u>>1)]):lo<T>(most[2*v+(u>>1)])):r11(top[v][u]); }
      UNROLL
      for(int u=0;u<4;++u)
        UNROLL
        for(int v=0;v<2;++v){ const U4 b=S+PQ+(U4)((u*4+v*2)*32+i)*4; const float bq[2]={__uint_as_float(sh_4(b)),__uint_as_float(sh_4(b+128))}; mma_t(yy[v],u<2?mix[u]:top[u-2],bq); }
      const size_t place=((size_t)p.s*l.H+p.y+y)*l.W+p.x+x0+r; { const float o0=__shfl_xor_sync(0xffffffffu,g1?s1[0]:s1[2],1),o1=__shfl_xor_sync(0xffffffffu,g1?s1[1]:s1[3],1),a0=g1?o0:s1[0],a1=g1?o1:s1[1],c0=fmaxf(__fmaf_rn(-a0,a0,g1?s1[2]:o0),0.f),c1=fmaxf(__fmaf_rn(-a1,a1,g1?s1[3]:o1),0.f); const float s=__shfl_xor_sync(0xffffffffu,g2?a0:c0,2),u=__shfl_xor_sync(0xffffffffu,g2?a1:c1,2);                    // lanes 0 and 1 have heads 0 and 2, lanes 2 and 3 heads 1 and 3; lanes 0 and 2 write place r, 1 and 3 place r+8
        Fo[(place+(g1?8:0))*2+(g>>1)]=g2?make_float4(s,c0,u,c1):make_float4(a0,s,a1,u); }
      U4 d[4];
      UNROLL
      for(int e=0;e<4;++e){ const float a=yy[e&1][e&2],b=yy[e&1][(e&2)+1]; const int c=(e&1)*2; m[c]+=a; m[c+1]+=b; q[c]=__fmaf_rn(a,a,q[c]); q[c+1]=__fmaf_rn(b,b,q[c+1]); d[e]=pack<T>(a,b); }
      swap4(d,g1,g2); Y[(place+8*(g>>1))*2+(g&1)]=make_uint4(d[0],d[1],d[2],d[3]); }
    UNROLL
    for(int e=0;e<4;++e){ const float a=over8(m[e]),b=over8(q[e]); if(i<4) hand_sum(P+(size_t)p.s*l.R*3,l.R,16,8*(e>>1)+2*g+(e&1),a,b,over+p.s); }
    p=nx; T_(2) } }
template<class T> static int pick_step(ST q,Begin l,Norm o,Norm n,const void*X,const I8*Px,const void*V,const Shift&zb,const I8*Pn,I8*P,void*Y,float*F,int*over){ return launch(pick<T>,min(units(),l.items),PTH,PALL,q,l,o,n,(const U4*)X,Px,(const U4*)V,zb,Pn,P,(uint4*)Y,(float4*)F,over); }
// X, G, eps, g, b, Px as for fallx; V: pick80() on the card; zb: 16 x 16 floats of the host; Pn: sums of the depth convolution (Gn groups) as fallx leaves them, gn, bn: that norm; P: sums of the answers (GP groups); Y: (B, H*W, 16); F: (B, H*W, 8 floats): the depth's mean and spread for each head. Without stream and X: 80
extern "C" int pickx(ST q,int half,int B,int H,int W,int G,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,const float*zb,int Gn,const float*gn,const float*bn,const I8*Pn,int GP,I8*P,void*Y,float*F,int*over){
  if(B<1||H<1||W<1||H%PY||W%PX||G<1||16%G||Gn<1||16%Gn||GP<1||16%GP) return -1; if(!q&&!X) return 80; Shift z; memcpy(&z,zb,sizeof z); const Begin l={H,W,16,B,W/PX,H/PY,B*(W/PX)*(H/PY),GP}; const Norm o=norm_(G,(I8)H*W*16,16,eps,g,b),n=norm_(Gn,(I8)H*W*16,16,eps,gn,bn);
  return half?pick_step<HF>(q,l,o,n,X,Px,V,z,Pn,P,Y,F,over):pick_step<BF>(q,l,o,n,X,Px,V,z,Pn,P,Y,F,over); }
// ---- fallx. A tile: 8 x 16 answers, so 16 x 32 places and one line above and one place to the left. A bent layer in shared memory: [8 channels][17 lines][16 even places, 17 odd ones (from -1)], 16 bytes each: what the step down reads for 8 answers side by side then lies in one piece
// Warps 0..3 (one a quarter unit) do the step down, two lines of answers each; warps 4..11 make the bent layers, two lines (four groups of 16 places) each, the first four of them the line above, the places to the left and the corner as well.
// Stage s: the makers write layers 2s and 2s+1 (counted on over all tiles) into a ring of five, the others take layers 2s-3 .. 2s-1 to the answers of stage s-1. All meet once a stage.
static const int NY=8,NX_=16,FY=2*NY+1,FE=33,FP=FY*FE*16,FL=2*FP,RN=5,XY=2*NY+3,XX=2*NX_+3,XP=XY*XS*4,XW=9,WD=27*3*512,WF=4*512,WZ=3*512;
static const int AR=0,AD=RN*FL,AX=AD+WD,AF=(AX+XW*XP+15)/16*16,AZ=AF+WF,ALL=AZ+WZ,DW=4,BW=8,TH=(DW+BW)*32; static_assert(ALL<=163840,"shared memory");
struct Fall{ int H,W,B,rx,ry,items,G1,G2; };
struct At{ int s,y,x; }; DEV At at_(const Fall&l,int i){ const int per=l.rx*l.ry,r=i%per; return {i/per,r/l.rx*2*NY,r%l.rx*2*NX_}; }
DEV void on(const Fall&l,At&p){ p.x+=2*NX_; if(p.x==l.W){ p.x=0; p.y+=2*NY; if(p.y==l.H) p.y=0,++p.s; } }
DEV int entry(int x){ return x&1?16+(x+1)/2:x/2; }
template<class T> __global__ void __launch_bounds__(TH,1) fall(Fall l,Norm o,const U4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,Shift zb,I8*__restrict__ P1,uint4*__restrict__ Y,I8*__restrict__ P2,int*over){
  SHM(shm) const int t=threadIdx.x,w=t/32,i=t%32,r=i/4,g=i%4,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),NT=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x)-i0,NS=NT*8; if(NT<=0) return; T0_
  const U4 S=where(shm); for(int c=t;c<(WD+WF+WZ)/16;c+=TH) ask16((c<WD/16?S+AD:S+AF-WD)+c*16,V+c);
  if(w<DW){ asked(); here<0>(); __syncthreads();                                // ---- the step down
    At p=at_(l,i0); const int h2=l.H/2,w2=l.W/2; const U4 row=(U4)((i>>4)*FP+((i>>3&1)*8+i%8)*16+(4*w+1)*FE*16),wb=S+AD+i*16; const bool g1=g&1,g2=g&2; float C[2][6][4],m[6][2],q[6][2]; int rp=0;           // C: 2 lines of 16 answers, 6 x 8 channels
    UNROLL
    for(int n=0;n<6;++n)
      UNROLL
      for(int e=0;e<2;++e) m[n][e]=q[n][e]=0;
    __syncthreads();                                                            // stage 0: nothing to do yet
    for(int s=0;s<NS;++s){ const int j=s&7; const U4 f0=S+(U4)((rp+4)%5)*FL+row,f1=S+(U4)rp*FL+row,f2=S+(U4)((rp+1)%5)*FL+row; rp=rp>=3?rp-3:rp+2; T_(0)
      UNROLL
      for(int u=0;u<2;++u)
        UNROLL
        for(int n=0;n<6;++n)
          UNROLL
          for(int v=0;v<4;++v) C[u][n][v]=0;
      auto run=[&](auto d0_){ static const int D0=decltype(d0_)::v; U4 a[2][2][4],b[2][3][4];
        auto bring=[&](int d){ const int dy=d%9/3,dx=d%3; const U4 at=(d<9?f0:d<18?f1:f2)+(U4)((dy-1)*FE+(dx==1?0:dx==0?16:17))*16;
          UNROLL
          for(int u=0;u<2;++u) grid4(a[d&1][u],at+(U4)(u*2*FE*16));
          UNROLL
          for(int k=0;k<3;++k) grid4(b[d&1][k],wb+(U4)(d*3+k)*512); };
        bring(D0);
        UNROLL
        for(int d=D0;d<27;++d){ if(d<26) bring(d+1);
          UNROLL
          for(int k=0;k<3;++k)
            UNROLL
            for(int h=0;h<2;++h)
              UNROLL
              for(int u=0;u<2;++u) mma<T>(C[u][2*k+h],a[d&1][u],b[d&1][k]+2*h); } };
      if(j==0) run(Int<9>()); else run(Int<0>());                               // before the first layer there are only zeros
      T_(1) const size_t hw=(size_t)h2*w2*2; uint4*const y0=Y+(size_t)(p.s*8+j)*3*hw+((size_t)(p.y/2+2*w)*w2+p.x/2+r+8*(g>>1))*2+(g&1);
      UNROLL
      for(int u=0;u<2;++u)
        UNROLL
        for(int k=0;k<3;++k){ U4 d[4];
          UNROLL
          for(int h=0;h<2;++h)
            UNROLL
            for(int e=0;e<2;++e){ const float a=C[u][2*k+h][2*e],b=C[u][2*k+h][2*e+1]; m[2*k+h][0]+=a; m[2*k+h][1]+=b; q[2*k+h][0]=__fmaf_rn(a,a,q[2*k+h][0]); q[2*k+h][1]=__fmaf_rn(b,b,q[2*k+h][1]); d[2*e+h]=pack<T>(a,b); }
          swap4(d,g1,g2); y0[(size_t)(u*w2*2)+k*hw]=make_uint4(d[0],d[1],d[2],d[3]); }
      if(j==7){
        UNROLL
        for(int n=0;n<6;++n)
          UNROLL
          for(int e=0;e<2;++e){ const float a=over8(m[n][e]),b=over8(q[n][e]); if(i<4) hand_sum(P2+(size_t)p.s*l.G2*3,l.G2,48,8*n+2*g+e,a,b,over+p.s); m[n][e]=q[n][e]=0; }
        on(l,p); }
      T_(2) __syncthreads(); T_(3) } }
  else{ const int bw=w-DW,tb=t-DW*32; At p=at_(l,i0),nx=p; const Side sd=side(g,XP); float A[4],E[4],m[4]={0,0,0,0},q[4]={0,0,0,0}; int sq=-1,rp=0;                             // ---- the makers
    // words J0..J1-1 of a tile's numbers of the picture, two places more on every side than answers of the first convolution are wanted
    auto ask=[&](const At&n,auto j0_,auto j1_){ static const int J0=decltype(j0_)::v,J1=decltype(j1_)::v; for(int c=tb;c<XY*XX;c+=BW*32){ const int y=c/XX,x=c%XX,yy=n.y+y-2,xx=n.x+x-2; const bool in=yy>=0&&xx>=0&&yy<l.H&&xx<l.W; const U4*const from=X+((size_t)((U4)n.s*l.H+yy)*l.W+xx)*12; const U4 d=S+AX+(U4)(y*XS+x)*4;
        UNROLL
        for(int j=J0;j<J1;++j) if(in) ask4(d+j*XP,from+j); else put_4(d+j*XP,0); } asked(); };
    asked(); ask(p,Int<0>(),Int<XW>()); here<0>(); __syncthreads();
    U4 b1[2][2][4],bz[3][4],old[4][2][4];
    UNROLL
    for(int k=0;k<4;++k) grid4(b1[k>>1][k&1],S+AF+k*512+i*16);
    UNROLL
    for(int k=0;k<3;++k) grid4(bz[k],S+AZ+k*512+i*16);
    for(int s=0;s<NS;++s){ const int j=s&7; const U4 to0=S+(U4)rp*FL,to1=S+(U4)((rp+1)%5)*FL,xj=S+AX+(U4)j*XP; rp=rp>=3?rp-3:rp+2; T_(0)
      if(j==0){ if(p.s!=sq){ sq=p.s;
          UNROLL
          for(int e=0;e<4;++e){ const int c=8*(e>>1)+2*g+(e&1); float rr,mm; finish(Px+((size_t)sq*o.G+c/(16/o.G))*3,o.N,o.cv,o.cm,o.eps,rr,mm); const float a=rr*o.g[c]; A[e]=a*KS; E[e]=__fmaf_rn(a,-mm,o.b[c])*KS; } }
        if(s>0) ask(p,Int<4>(),Int<XW>()); nx=p; on(l,nx); }
      if(j==4&&s+4<NS) ask(nx,Int<0>(),Int<4>());                               // words 0..3 are through with stage 3
      // U groups of 16 places: numbers of the picture, matrix instructions, averaged and bent, rounded, into the ring. px, py: the lane's two places, counted from the tile's corner
      auto make=[&](auto u_,const int(*py)[2],const int(*px)[2],bool only,U4 out[][2][4]){ static const int U=decltype(u_)::v; U4 a[U][2][2][4]; float c[U][2][2][4];
        UNROLL
        for(int u=0;u<U;++u)
          UNROLL
          for(int h=0;h<2;++h) rows27(a[u],sd,XP,h,xj+(U4)((py[u][h]+1)*XS+px[u][h]+1)*4);
        UNROLL
        for(int e=0;e<2;++e)
          UNROLL
          for(int u=0;u<U;++u)
            UNROLL
            for(int z=0;z<2;++z)
              UNROLL
              for(int n=0;n<2;++n) if(e==0) mma0<T>(c[u][z][n],a[u][z][0],b1[z][0]+2*n); else mma<T>(c[u][z][n],a[u][z][1],b1[z][1]+2*n);
        UNROLL
        for(int u=0;u<U;++u){ const bool in0=p.y+py[u][0]>=0&&p.x+px[u][0]>=0,in1=p.y+py[u][1]>=0&&p.x+px[u][1]>=0;
          UNROLL
          for(int z=0;z<2;++z){ float f[8];
            UNROLL
            for(int k=0;k<8;++k) f[k]=__fmaf_rn(A[(k>>2)*2+(k&1)],c[u][z][k>>2][k&3],E[(k>>2)*2+(k&1)]);
            bends<8,FS_>(f);
            UNROLL
            for(int n=0;n<2;++n)
              UNROLL
              for(int h=0;h<2;++h){ U4 d=pack<T>(f[4*n+2*h],f[4*n+2*h+1]); if(out) out[u][z][2*n+h]=d; if(!(h?in1:in0)) d=0; if(!only||(r==0&&h==0)) put_4((z?to1:to0)+(U4)(n*FP+((py[u][h]+1)*FE+entry(px[u][h]))*16+g*4),d); } } } };
      float zs[3][4];                                                           // shifts of the layers of answers 2j-1, 2j, 2j+1
      UNROLL
      for(int k=0;k<3;++k)
        UNROLL
        for(int e=0;e<4;++e){ const int z=2*j-1+k; zs[k][e]=z<0?0.f:zb.v[z][8*(e>>1)+2*g+(e&1)]; }
      UNROLL
      for(int k=0;k<4;k+=2){ int py[2][2],px[2][2]; const int y=2*bw+(k>>1);
        UNROLL
        for(int u=0;u<2;++u)
          UNROLL
          for(int h=0;h<2;++h) py[u][h]=y,px[u][h]=16*u+8*h+r;
        U4 f[2][2][4]; make(Int<2>(),py,px,false,f);                           // a matrix instruction leaves its answers as the next one takes its numbers: the depth convolution of the bent layers goes on from the registers
        auto deep=[&](auto z_){ static const int Z=decltype(z_)::v;              // the layer of answers 2j-1+Z of both groups: up to three layers of input
          UNROLL
          for(int u=0;u<2;++u)
            UNROLL
            for(int n=0;n<2;++n){ const float c0[4]={zs[Z][2*n],zs[Z][2*n+1],zs[Z][2*n],zs[Z][2*n+1]}; float d[4];
              const U4*const a0=Z==0?old[k+u][0]:Z==1?old[k+u][1]:f[u][0],*const a1=Z==0?old[k+u][1]:Z==1?f[u][0]:f[u][1];
              if(Z==1&&j==0) mma_from<T>(d,c0,f[u][0],bz[1]+2*n); else{ mma_from<T>(d,c0,a0,bz[0]+2*n); mma<T>(d,a1,bz[1]+2*n); }
              if(Z<2) mma<T>(d,Z==0?f[u][0]:f[u][1],bz[2]+2*n);
              UNROLL
              for(int v=0;v<4;++v){ const int e=2*n+(v&1); m[e]+=d[v]; q[e]=__fmaf_rn(d[v],d[v],q[e]); } } };
        if(j>0) deep(Int<0>()); deep(Int<1>()); if(j==7) deep(Int<2>());
        UNROLL
        for(int u=0;u<2;++u)
          UNROLL
          for(int v=0;v<4;++v) old[k+u][0][v]=f[u][0][v],old[k+u][1][v]=f[u][1][v]; }
      if(bw<4){ int py[1][2],px[1][2];                                          // the line above (two groups), the places to the left, the corner
        UNROLL
        for(int h=0;h<2;++h) py[0][h]=bw==2?8*h+r:-1,px[0][h]=bw<2?16*bw+8*h+r:-1;
        make(Int<1>(),py,px,bw==3,(U4(*)[2][4])0); }
      if(j==7){
        UNROLL
        for(int e=0;e<4;++e){ const float a=over8(m[e]),b=over8(q[e]); if(i<4) hand_sum(P1+(size_t)p.s*l.G1*3,l.G1,16,8*(e>>1)+2*g+(e&1),a,b,over+p.s); m[e]=q[e]=0; }
        p=nx; }
      T_(1) if(j==7||j==2) here<0>(); T_(2) __syncthreads(); T_(3) }
    __syncthreads(); } }                                                        // the last stage: only the step down
template<class T> static int fall_(ST q,Fall l,Norm o,const void*X,const I8*Px,const void*V,const Shift&zb,I8*P1,void*Y,I8*P2,int*over){ return launch(fall<T>,min(units(),l.items),TH,ALL,q,l,o,(const U4*)X,Px,(const uint4*)V,zb,P1,(uint4*)Y,P2,over); }
// X: 24 numbers a place (zero, 16 layers, zeros), H x W places, H a multiple of 16, W of 32. G, eps, g, b, Px: the norm of the first convolution and its sums; V: fall80() on the card; zb: 16 x 16 floats of the host; P1: sums of the depth convolution (G1 groups);
// Y: (B*8, 3, H/2, W/2, 16), the answers of the step down in blocks of 16 channels; P2: their sums (G2 groups). Called without stream and X: 80, the number of this layout of the weights
extern "C" int fallx(ST q,int half,int B,int H,int W,int G,float eps,const float*g,const float*b,const void*X,const I8*Px,const void*V,const float*zb,int G1,I8*P1,int G2,void*Y,I8*P2,int*over){
  if(B<1||H<1||W<1||H%(2*NY)||W%(2*NX_)||G<1||16%G||G1<1||16%G1||G2<1||48%G2) return -1; if(!q&&!X) return 80; Shift z; memcpy(&z,zb,sizeof z); Fall l={H,W,B,W/(2*NX_),H/(2*NY),0,G1,G2}; l.items=B*l.rx*l.ry; const Norm o=norm_(G,(I8)H*W*16,16,eps,g,b);
  return half?fall_<HF>(q,l,o,X,Px,V,z,P1,Y,P2,over):fall_<BF>(q,l,o,X,Px,V,z,P1,Y,P2,over); }
