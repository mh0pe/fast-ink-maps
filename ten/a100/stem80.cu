// The first convolution of a focus net (1 number a place and layer in, 16 out, 3 layers deep, 5x5 places, step 2 in the plane) for Ampere cards (A100: sm_80): multiply on the matrix units, round once, write, take the averages of the unrounded answers.
// X holds 24 numbers a place: a zero, the layers, zeros. These three pieces of 16 bytes go from the card's memory to shared memory as they are; there the matrix instruction finds them turned: a row is a layer, a column one of the 25 neighbours.
// All 24 weights-times-neighbours registers of a thread stay the same for the whole run. A layer's answer takes the numbers of three layers: multiply everything with the weights for the layer above, move the sums up by one layer, go on with the middle weights, move up, go on with the last.
// A block goes down strips of 16 places of the answer, two lines a step; each step needs four new lines of X (sent for two steps ahead) and the last three of the step before. A warp has two places (or four) side by side in all layers. Finished answers leave at the start of the next step.
#include "ampere_m.h"
#ifdef EMU
DEV void grid4t(U4*r,U4 at){ const int t=emu::cur,w=t/32*32,l=t%32; emu::lanebuf[t][8]=at; emu_together(4); U4 q[4]; for(int j=0;j<4;++j){ uint16_t u[2]; for(int k=0;k<2;++k) memcpy(u+k,emu_at(emu::lanebuf[w+8*j+l%4*2+k][8],16)+l/4*2,2); q[j]=u[0]|((U4)u[1]<<16); } for(int j=0;j<4;++j) r[j]=q[j]; emu_together(5); }
DEV float from_lane(float x,int k){ const int t=emu::cur,w=t/32*32; memcpy(&emu::lanebuf[t][9],&x,4); emu_together(6); float y; memcpy(&y,&emu::lanebuf[w+(k&31)][9],4); emu_together(7); return y; }
template<class T> DEV U4 pair(float a,float b){ return pack<T>(a,b); }
#else
DEV void grid4t(U4*r,U4 at){ asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(at)); }          // the same as grid4, every grid turned: lane 8j+c names column c of grid j
DEV float from_lane(float x,int k){ return __shfl_sync(0xffffffffu,x,k); }
template<class T> DEV U4 pair(float a,float b); template<> DEVX U4 pair<HF>(float a,float b){ U4 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; } template<> DEVX U4 pair<BF>(float a,float b){ U4 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;":"=r"(r):"f"(b),"f"(a)); return r; }
#endif
#ifndef PLW
#define PLW 2
#endif
struct Stem{ int H,W,D,B,rows,per,items; };                                      // H, W: of the answer; rows: steps of a strip; per: steps of a square
static const int PL=37,SLOT=12*PL,NR=4,WPS=16/PLW,THS=WPS*32,LINE=105,PCS=(4*LINE+THS-1)/THS,ROOMS=NR*SLOT*16; static_assert(PL%8==5&&SLOT%8==4,"eight neighbours one after the other lie in eight different banks");
// steps one after the other. At the start of a strip (or of a block's share) comes one that only brings the lines above
struct Walk{ int it,end,s,x0,yy; bool pre,on;
  DEVX void at(const Stem&l){ const int r=it%l.per; s=it/l.per; x0=r/l.rows*16; yy=r%l.rows; pre=true; }
  DEVX void next(const Stem&l){ if(!on) return; if(pre){ pre=false; return; } if(++it>=end){ on=false; return; } if(++yy==l.rows) at(l); } };
template<class T> __global__ void __launch_bounds__(THS,1) stem(Stem l,const uint4*__restrict__ X,const U4*__restrict__ V,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  SHM(shm) static const int NT=3*PLW; const int t=threadIdx.x,w=t/32,i=t%32,r=i>>2,g=i&3; const U4 A0=where(shm); const bool u1=i&1,u2=i&2; T0_
  Walk p; p.it=(int)((I8)blockIdx.x*l.items/gridDim.x); p.end=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x); p.on=p.it<p.end; if(!p.on) return; p.at(l); Walk a=p;
  U4 wt[3][2][2][2]; { const int c=r*8; UNROLL
    for(int k=0;k<12;++k){ const U4*const f=V+(size_t)k*64+c; wt[k>>2][k>>1&1][k&1][0]=f[g]; wt[k>>2][k>>1&1][k&1][1]=f[4+g]; } }          // [layer of the kernel][16 of the neighbours][8 answers]: [answer r][16 neighbours]
  // where a lane's column lies: two runs of neighbours; three (six) pairs of pieces of 8 layers
  U4 at[2],pc[NT]; bool old[2]; { const int j=i>>3,rr=i&7,ry=w/(8/PLW),xw=2*PLW*(w%(8/PLW)); UNROLL
    for(int q=0;q<2;++q){ const int n=q*16+(j>>1)*(q?1:8)+rr,dy=n/5-2,dx=n%5-2,ln=2*ry+dy+3; old[q]=ln<4; at[q]=(U4)((ln&3)*PL+2*xw+dx+2)*16; }          // the last seven columns are neighbours 17 to 23 once more, with weights of zero
    UNROLL
    for(int k=0;k<NT;++k){ const int e=2*k+(j&1); pc[k]=(U4)(e%3*4*PL+e/3*2)*16; } }
  // a thread's share of the four lines a step brings
  auto bring=[&](const Walk&b,int slot){ if(!b.on) return; const int y0=4*(b.yy-(b.pre?1:0))+1,x0=2*b.x0-2,H2=2*l.H,W2=2*l.W; UNROLL
    for(int e=0;e<PCS;++e){ const int n=t+e*THS; if(n<4*LINE){ const int ln=n/LINE,c=n%LINE/3,k=n%LINE%3,y=y0+ln,x=x0+c; const U4 to=A0+(U4)(slot*SLOT+(k*4+ln)*PL+c)*16; if((unsigned)y<(unsigned)H2&&(unsigned)x<(unsigned)W2) ask16(to,X+((size_t)((U4)(b.s*H2+y)*(U4)W2+(U4)x))*3+k); else sh_put(to,make_uint4(0,0,0,0)); } } };
  float c[NT][2][4]; U4 keep[PLW*3][4]; uint4*yp=0; bool pend=false; Tot sum[2]={{0,0,0,0,0},{0,0,0,0,0}};
#define ANS(p_,b_,n_,v_) c[(3*(p_)+(b_))>>1][n_][((3*(p_)+(b_))&1)*2+(v_)]
#define EACH(k) UNROLL \
    for(int q=0;q<2*PLW;++q) UNROLL \
      for(int n=0;n<2;++n) UNROLL \
        for(int v=0;v<2;++v) k
  const U4 HW2=(U4)(l.H*l.W)*2; const bool third=16+r<l.D;                        // whether this lane's line of the third piece is a layer
  auto leave=[&](){ UNROLL
    for(int k=0;k<PLW;++k) UNROLL
      for(int b=0;b<3;++b) if(b<2||third){ const U4*const d=keep[k*3+b]; yp[(size_t)(b*8)*HW2+k*4]=make_uint4(d[0],d[1],d[2],d[3]); } };
  // a block's sums of a square into its table: first within the warp
  auto tell=[&](int s){ UNROLL
    for(int n=0;n<2;++n){ Tot&o=sum[n]; U8 v[3]={(U8)o.m,(U8)o.a,((U8)o.c<<32)|o.b}; U4 bad=o.bad; o={0,0,0,0,0}; for(int x=1;x<32;x*=2) if(x!=2){ UNROLL
        for(int k=0;k<3;++k){ const U4 lo_=__shfl_xor_sync(0xffffffffu,(U4)v[k],x),hi_=__shfl_xor_sync(0xffffffffu,(U4)(v[k]>>32),x); v[k]+=((U8)hi_<<32)|lo_; } bad+=__shfl_xor_sync(0xffffffffu,bad,x); }
      if(i==0||i==2){ U8*const d=(U8*)(P+(size_t)s*12+(2*n+(g>>1))*3); UNROLL
        for(int k=0;k<3;++k) atomicAdd(d+k,v[k]); if(bad) atomicAdd(over+s,1); } } };
  bring(a,0); asked(); a.next(l); bring(a,1); asked(); here<1>(); __syncthreads(); int j=0;
  while(p.on){ T_(0) a.next(l); bring(a,(j+2)&3); asked(); T_(1) if(pend){ leave(); pend=false; }
    if(!p.pre){ const U4 now=A0+(U4)((j&3)*SLOT*16),was=A0+(U4)(((j+3)&3)*SLOT*16); U4 e[NT][2][4]; UNROLL
      for(int q=0;q<2;++q){ const U4 f=fresh((old[q]?was:now)+at[q]); UNROLL
        for(int k=0;k<NT;++k) grid4t(e[k][q],f+pc[k]); }
      auto times=[&](int z,bool begin){ UNROLL
        for(int q=0;q<2;++q) UNROLL
          for(int n=0;n<2;++n) UNROLL
            for(int k=0;k<NT;++k) if(begin&&q==0) mma0<T>(c[k][n],e[k][q],wt[z][q][n]); else mma<T>(c[k][n],e[k][q],wt[z][q][n]); };
      // every sum goes one layer up: row 0 of the next piece of 8 layers becomes row 7 of this one
      auto lift=[&](){ EACH({ UNROLL
            for(int b=0;b<3;++b){ float&h=ANS(q,b,n,v); h=from_lane(b<2&&i<4?ANS(q,b<2?b+1:b,n,v):h,(i+4)&31); } }) };
      times(2,true); lift(); times(1,false); lift(); times(0,false); T_(2)
      // averages of the unrounded answers, one rounding, four lanes swap so that each holds whole pieces of 16 bytes: place g >> 1, half g & 1
      if(!third) EACH(ANS(q,2,n,v)=0); UNROLL
      for(int n=0;n<2;++n){ float m=0,z=0; UNROLL
        for(int q=0;q<2*PLW;++q) UNROLL
          for(int b=0;b<3;++b) UNROLL
            for(int v=0;v<2;++v){ const float f=ANS(q,b,n,v); m+=f; z=__fmaf_rn(f,f,z); } add_sum(sum[n],m,z); }
      UNROLL
      for(int k=0;k<PLW;++k) UNROLL
        for(int b=0;b<3;++b){ U4*const d=keep[k*3+b]; UNROLL
          for(int x=0;x<4;++x) d[x]=pair<T>(ANS(2*k+(x>>1),b,x&1,0),ANS(2*k+(x>>1),b,x&1,1)); swap4(d,u1,u2); }
      yp=Y+((size_t)((U4)(p.s*l.D+r)*(U4)(l.H*l.W)+(U4)(2*p.yy+w/(8/PLW))*(U4)l.W+(U4)(p.x0+2*PLW*(w%(8/PLW))+(g>>1))))*2+(g&1); pend=true; }
    T_(3) const int s0=p.s; p.next(l); if(!p.on||p.s!=s0) tell(s0); here<1>(); T_(4) __syncthreads(); ++j; }
  if(pend) leave(); }
// H, W: of the answer. X: (B, 2H, 2W, 24) 16-bit; V: lens() in stem80.py; Y: (B * D, H, W, 16) 16-bit numbers; P: whole-number sums of 4 groups, three each. Without stream and X: the number of the weights' layout
extern "C" int stem5x(ST q,int half,int B,int H,int W,int D,int G,const void*X,const void*V,void*Y,I8*P,int*over){ if(!q&&!X) return 80; if(H%2||W%16||D<17||D>22||G!=4) return -1; const int rows=H/2,per=rows*(W/16); const Stem l={H,W,D,B,rows,per,B*per};
  return launch(half?stem<HF>:stem<BF>,min(units(),l.items),THS,ROOMS,q,l,(const uint4*)X,(const U4*)V,(uint4*)Y,P,over); }
