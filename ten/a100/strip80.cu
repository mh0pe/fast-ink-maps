// 24 channels at 384x384 (SiLU, with and without an addition) for Ampere cards, one launch: averages and bend on the way in, 3x3 products, addition, one rounding, answers and their averages out. Written for few joules: most of them went into the card's memory here.
// A block fills a compute unit and walks down a strip of the picture, TX places wide, TY rows a round. The last two rows of a round are the first two of the next one: they are kept bent, neither brought nor bent again; so the frame costs 2 columns in TX and nothing else.
// Raw numbers are copied straight into shared memory and bent where they lie. Under way at once: one round multiplied, the next bent, the one after that asked for. One meeting a round. Where a thread's pieces lie is worked out once.
// 24 inputs are one and a half runs of 16. Channels 16 to 23 of two neighbours make one run together: 14 matrix instructions a tile and group of 8 outputs instead of 18.
#include "base.h"
#ifdef EMU
// the stand-in: shared memory starts every block full of numbers that aren't any
#define SHM char*const shm=emu_shm
static void junk(){ memset(emu_shm,0x7f,sizeof emu_shm); } static bool junk_=(emu::begin=junk,true); static int units_=5; extern "C" void set_units(int n){ units_=n; } static int units(){ return units_; }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ GOS(nb,th,bytes,q,f)(a...); return 0; }
static inline float __shfl_xor_sync(uint32_t,float v,int k){ memcpy(emu::lanebuf[emu::cur],&v,4); warp_meet(); float r; memcpy(&r,emu::lanebuf[emu::cur^k],4); warp_meet(); return r; }
static inline long long __float2ll_rn(float x){ return !(x<9.2233720368547758e18f)?(x!=x?(long long)0x8000000000000000ull:0x7fffffffffffffffll):x<=-9.2233720368547758e18f?(long long)0x8000000000000000ull:llrintf(x); }
#else
#define SHM extern __shared__ __align__(128) char shm[]
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
#endif
#define FOR(v,n) UNROLL \
  for(int v=0;v<(n);++v)
// how an array lies, in pieces of 16 bytes (8 channels): a place's channels side by side, or blocks of 16 channels, each a whole picture
struct Lay{ U4 layer,place,block; };
DEV U4 at(const Lay&a,int s,int c8){ return (U4)s*a.layer+(U4)(c8>>1)*a.block+(U4)(c8&1); }
struct Job{ int C,CI,per,rem,Gb,ylast; U4 gi; Lay x,r,u,s; };
// one matrix instruction: d (16 places x 8 outputs) += a (16 places x 16 inputs) * b (16 inputs x 8 outputs). Lane l holds of d: places l/4 and l/4+8, outputs 2(l%4) and the next
#ifdef EMU
DEV U4 sh_at(const void*p){ return (U4)((const char*)p-emu_shm); }
template<class T> DEV void mma(float*d,const U4*a,const U4*b){ emu_mma<std::is_same<T,HF>::value>(d,a,b); }
template<int M> DEV void grids(U4*r,U4 a){ const int t=emu::cur,w=t/32*32,l=t%32; emu::lanebuf[t][0]=a; warp_meet(); for(int j=0;j<M;++j){ const U4 q=emu::lanebuf[w+8*j+l/4][0]; if(q%16||q+16>sizeof emu_shm){ fprintf(stderr,"emu: grid at %u\n",q); abort(); } memcpy(r+j,emu_shm+q+l%4*4,4); } warp_meet(); }
DEV void grid4(U4*r,U4 a){ grids<4>(r,a); }
DEV void grid2(U4*r,U4 a){ grids<2>(r,a); }
DEV void sh_put(U4 a,const U4*v){ if(a%16||a+16>sizeof emu_shm) abort(); memcpy(emu_shm+a,v,16); }
DEV void sh_get(U4 a,U4*v){ if(a%16||a+16>sizeof emu_shm) abort(); memcpy(v,emu_shm+a,16); }
static int soon=0; extern "C" void set_soon(int n){ soon=n; }                    // copies arrive at once (1) or as late as they may (0)
static std::vector<std::pair<U4,uint4>> way_[emu::MAXT]; DEV void ask16(U4 to,const uint4*p){ if(soon) memcpy(emu_shm+to,p,16); else way_[emu::cur].push_back({to,*p}); }
DEV void asked(){}
DEV void arrived(){ for(auto&c:way_[emu::cur]) memcpy(emu_shm+c.first,&c.second,16); way_[emu::cur].clear(); }
#else
DEV U4 sh_at(const void*p){ return (U4)__cvta_generic_to_shared(p); }
template<class T> DEV void mma(float*d,const U4*a,const U4*b);
#define MMA(K) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." K "." K ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]))
template<> DEVX void mma<HF>(float*d,const U4*a,const U4*b){ MMA("f16"); }
template<> DEVX void mma<BF>(float*d,const U4*a,const U4*b){ MMA("bf16"); }
// four grids of 8x8 numbers from shared memory: lane 8j+r names row r of grid j
DEV void grid4(U4*r,U4 a){ asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a)); }
DEV void grid2(U4*r,U4 a){ asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(r[0]),"=r"(r[1]):"r"(a)); }
DEV void sh_put(U4 a,const U4*v){ asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"::"r"(a),"r"(v[0]),"r"(v[1]),"r"(v[2]),"r"(v[3]):"memory"); }
DEV void sh_get(U4 a,U4*v){ asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a)); }
// copies from the card's memory straight into the unit's; whoever asked has to wait for them before the meeting after which others read them
DEV void ask16(U4 to,const uint4*p){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(to),"l"(p):"memory"); }
DEV void asked(){ asm volatile("cp.async.commit_group;":::"memory"); }
DEV void arrived(){ asm volatile("cp.async.wait_group 0;":::"memory"); }
#endif
template<int K_> struct Int{ static const int v=K_; };
#ifndef SKIP
#define SKIP 0                                                              // only for measuring: 1 no bends, 4 no matrix instructions, 8 answers not written, 16 weights brought only twice, 32 numbers brought and bent only three times
#endif
#ifdef STAMPS
__device__ U4 stamps[16][1024]; __device__ U8 spans[4][128]; extern "C" void stampsx(U4*o){ cudaMemcpyFromSymbol(o,stamps,sizeof stamps); } extern "C" void spansx(U8*o){ cudaMemcpyFromSymbol(o,spans,sizeof spans); }
DEV U8 card_time(){ U8 v; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v)); return v; }
#define SPAN_(k) if(threadIdx.x==0&&blockIdx.x<128){ spans[2*(k)][blockIdx.x]=card_time(); spans[2*(k)+1][blockIdx.x]=(U8)clock64(); }
#define T_(k) if(blockIdx.x==STAMPS&&i==0&&ns<1022){ stamps[w][ns++]=((U4)clock()<<4)|(k); stamps[w][ns]=0; }
#else
#define T_(k)
#define SPAN_(k)
#endif
// the bend of 8 numbers at once: y=q.x*x+q.y, for SiLU both already times -1/ln 2, so that e^-y is 2^y' and the answer y'/(-1/ln 2 (1+2^y'))
static const float KE=-1.44269504f;
template<class T,int ACT,bool RES> DEV void bend8(U4*z,const U4*r,const float4*q){ float y[8]; FOR(e,4){ y[2*e]=__fmaf_rn(q[e].x,lo<T>(z[e]),q[e].y); y[2*e+1]=__fmaf_rn(q[e].z,hi<T>(z[e]),q[e].w); if(RES) y[2*e]+=lo<T>(r[e]),y[2*e+1]+=hi<T>(r[e]); }
  if(ACT==1){ float p[8]; FOR(e,8) p[e]=two(y[e]); FOR(e,8) p[e]=__fmaf_rn(KE,p[e],KE); FOR(e,8) p[e]=over1(p[e]); FOR(e,8) y[e]*=p[e]; } else FOR(e,8) y[e]=bend<ACT>(y[e]);
  FOR(e,4) z[e]=pack<T>(y[2*e],y[2*e+1]); }
#ifndef STEP_ASK
#define STEP_ASK 1
#endif
#ifndef BEND_AT
#define BEND_AT 14
#endif
// PY x PX patches of 8 places times 2*MR rows, a warp each
template<int SZ_,int PY_,int PX_,int MR_> struct Strip{ static const int SZ=SZ_,PY=PY_,PX=PX_,MR=MR_,TY=PY*2*MR,TX=PX*8,BW=TX+2,NP=(TY+2)*BW,NA=NP*48,NX=SZ/TX,NY=SZ/TY,RG=NX*NY,NW=14*768,PCS=TY*BW*3,J=(PCS+254)/255,STEPS=6*MR+8,W0=3*NA,T0=W0+NW,ACC=T0+192,BYTES=ACC+256*40; static_assert(PY*PX==8&&SZ%TX==0&&SZ%TY==0&&J<=16&&J*STEP_ASK<STEPS,"plan"); };
template<class T,bool ADD,class G> __global__ void __launch_bounds__(256,1) strip(Job l,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  static const int SZ=G::SZ,PX=G::PX,MR=G::MR,TY=G::TY,TX=G::TX,BW=G::BW,NP=G::NP,NA=G::NA,NY=G::NY,RG=G::RG,J=G::J,STEPS=G::STEPS,B3=3*BW,F2=(2*B3+254)/255,GP=4; static const U4 UP2=(U4)TY*BW*16;
  SHM; const int t=threadIdx.x&255,w=t>>5,i=t&31,b_=blockIdx.x,it0=b_*l.per+min(b_,l.rem),it1=it0+l.per+(b_<l.rem); if(it0>=it1) return; int ns=0; (void)ns; T_(0) SPAN_(0)
  const U4 A0=sh_at(shm),pat=(U4)((i>>3&1)*(MR*BW)+(i&7)+(w/PX*2*MR)*BW+(w%PX)*8)*16,la=pat+(U4)((i>>4)*NP)*16,lp=pat+(U4)(2*NP)*16,Wt=A0+G::W0+(U4)i*16;
  // this thread's pieces of 8 channels: number t+255j of a round's rows, each row 3 pieces a place. gp: from the round's first place in the card's memory, sp: in shared memory. Bits: L, R in the frame's columns, D in the last row, K kept for the next round
  const int h3=t%3; U4 gp[J],sp[J],mI=0,mL=0,mR=0,mD=0,mK=0; auto far_=[&](int row,int col){ return (U4)((row*SZ+col)*(int)l.x.place)+(U4)(h3>>1)*l.x.block+(U4)(h3&1); };
  FOR(j,J){ const int c=t+j*255,row=c/B3,col=(c-row*B3)/3; const U4 k=1u<<j; gp[j]=far_(row+1,col); sp[j]=(U4)(h3*NP+(row+2)*BW+col)*16; if(c<G::PCS&&t<255) mI|=k; if(col==0) mL|=k; if(col==BW-1) mR|=k; if(row==TY-1) mD|=k; if(row>=TY-2) mK|=k; }
  struct Top{ int row,col; bool is; }; auto top=[&](int j){ const int c=t+j*255; Top p; p.row=c/B3; p.col=(c-p.row*B3)/3; p.is=t<255&&c<2*B3; return p; };      // its pieces of the first two rows, where a strip begins
  struct Reg{ const uint4*x; int s,y0,x0; U4 out,mine; bool is,first; };                    // out: pieces outside the picture (or nobody's); mine: pieces of this thread, none when there is no such round
  auto reg=[&](int it){ Reg q; q.is=it<it1; q.s=it/RG; const int q_=it-q.s*RG,sx=q_/NY,ry=q_-sx*NY; q.y0=ry*TY; q.x0=sx*TX; q.first=it==it0||ry==0; const bool l0=q.x0==0,r0=q.x0==SZ-TX; q.out=~mI|(l0?mL:0u)|(r0?mR:0u)|(ry==NY-1?mD:0u); q.mine=q.is?mI:0u; if(!q.is) q.out=~0u; q.x=X+(size_t)((U4)q.s*l.x.layer)+(ptrdiff_t)((q.y0*SZ+q.x0-1)*(int)l.x.place); return q; };
  auto askj=[&](const Reg&q,U4 a,int j){ if(!(q.out>>j&1)) ask16(a+sp[j],q.x+(size_t)gp[j]); };
  auto inside=[&](const Reg&q,const Top&p){ return (unsigned)(q.x0+p.col-1)<(unsigned)SZ&&q.y0+p.row>=1; };
  auto askf=[&](const Reg&q,U4 a){ if(q.is&&q.first) FOR(j,F2){ const Top p=top(j); if(p.is&&inside(q,p)) ask16(a+(U4)(h3*NP+p.row*BW+p.col)*16,q.x+(ptrdiff_t)((int)far_(p.row,p.col)-(int)((U4)SZ*l.x.place))); } };
  float4 f[4]; auto known=[&](){ FOR(e,4) sh_get(A0+G::T0+(U4)(h3*4+e)*16,(U4*)(f+e)); };
  auto bendj=[&](const Reg&q,U4 a,U4 b,bool keep,int j){ if(j<J-1?!q.mine:!(q.mine>>j&1)) return; U4 z[4]={0,0,0,0}; if(!(q.out>>j&1)){ sh_get(a+sp[j],z); if(!(SKIP&1)) bend8<T,1,false>(z,nullptr,f); } sh_put(a+sp[j],z); if(keep&&(mK>>j&1)) sh_put(b+sp[j]-UP2,z); };
  auto bendf=[&](const Reg&q,U4 a){ if(q.is&&q.first) FOR(j,F2){ const Top p=top(j); if(p.is){ const U4 to=a+(U4)(h3*NP+p.row*BW+p.col)*16; U4 z[4]={0,0,0,0}; if(inside(q,p)){ sh_get(to,z); if(!(SKIP&1)) bend8<T,1,false>(z,nullptr,f); } sh_put(to,z); } } };
  auto table=[&](int s){ for(int c=t;c<24;c+=256){ float r,m; finish(Px+((size_t)s*o.G+c/(24/o.G))*3,o.N,o.cv,o.cm,o.eps,r,m); const float q=r*o.g[c]; *(float2*)(shm+G::T0+c*8)=make_float2(KE*q,KE*__fmaf_rn(q,-m,o.b[c])); } };
  // what is to be added, and the answers: this lane's places
  auto place=[&](const Reg&q){ return (U4)(q.y0+w/PX*2*MR)*SZ+(U4)(q.x0+w%PX*8+(i>>2)); };
  uint2 s2[ADD?MR:1][2]; U4 s1[ADD?MR:1][2]; auto adds_=[&](const Reg&q,auto last_){ static const int PL=decltype(last_)::v?3:2,BK=PL==3?2:2*SZ*SZ; const char*const p=(const char*)(S+(size_t)((U4)q.s*l.s.layer+place(q)*PL)),*const p2=p+(i&3)*8,*const p1=p+(i&3)*4; FOR(k,MR) FOR(h,2){ static const int R=SZ*PL*16; const int d=(k+h*MR)*R; s2[k][h]=*(const uint2*)(p2+d); s1[k][h]=*(const U4*)(p1+(d+BK*16)); } };
  auto adds=[&](const Reg&q){ if(ADD&&q.is){ if(l.s.place==3) adds_(q,Int<1>()); else adds_(q,Int<0>()); } };
  U8*const acc=(U8*)(shm+G::ACC); U4*const low=(U4*)(acc+1024); auto wipe=[&](){ FOR(k,4) acc[t*4+k]=0; low[t*2]=low[t*2+1]=0; };
  auto channel=[&](int g_,int v){ const int a=i&3; return g_==2?16+a*2+v:a*4+g_*2+v; }; const int gn=i>>3; const bool own=gn<3&&!(i>>2&1);
  auto flush=[&](int s){ __syncthreads(); if(w==0&&own) FOR(v,2){ U8 a0=0,q0=0,q1=0; FOR(k,8){ const int th=t+k*32; a0+=acc[th*4+v]; q1+=acc[th*4+2+v]; q0+=low[th*2+v]; } U8*const d=(U8*)(P+((size_t)s*l.Gb+(((U4)channel(gn,v)*l.gi)>>16))*3); atomicAdd(d,a0); atomicAdd(d+1,q0); atomicAdd(d+2,q1); } __syncthreads(); wipe(); }; wipe();
  float C[MR][3][4];
  auto leave=[&](const Reg&q){ float m[GP][4]; FOR(z,GP) FOR(v,4) m[z][v]=0.f;
    auto write=[&](auto last_){ static const int PL=decltype(last_)::v?3:2,B1=PL==3?2:2*SZ*SZ; char*const y0=(char*)(Y+(size_t)((U4)q.s*(PL==3?3u*SZ*SZ:4u*SZ*SZ)+place(q)*PL)),*const y2=y0+(i&3)*8,*const y1=y0+(i&3)*4;
      FOR(h,2) FOR(k,MR){ U4 d[3]; FOR(z,3){ const float*c=C[k][z]+2*h; d[z]=pack<T>(c[0],c[1]); const float f0=lo<T>(d[z]),f1=hi<T>(d[z]); m[z][0]+=f0; m[z][1]+=f1; m[z][2]=__fmaf_rn(f0,f0,m[z][2]); m[z][3]=__fmaf_rn(f1,f1,m[z][3]); } const int o_=(k+h*MR)*(SZ*PL*16); *(uint2*)(y2+o_)=make_uint2(d[0],d[1]); *(U4*)(y1+(o_+B1*16))=d[2]; } }; if(l.ylast) write(Int<1>()); else write(Int<0>());
    auto exch=[&](auto e_){ static const int e=decltype(e_)::v,bit=16>>e,half=(GP>>e)/2,HF_=half?half:1; const bool up=i&bit; FOR(z,HF_) FOR(v,4){ if(half){ const float stay=up?m[(z+half)%GP][v]:m[z][v],away=up?m[z][v]:m[(z+half)%GP][v]; m[z][v]=stay+__shfl_xor_sync(0xffffffffu,away,bit); } else m[z][v]+=__shfl_xor_sync(0xffffffffu,m[z][v],bit); } };
    exch(Int<0>()); exch(Int<1>()); exch(Int<2>());
    if(own){ if(!(m[0][2]<1073741824.f)||!(m[0][3]<1073741824.f)) atomicAdd(over+q.s,1); FOR(v,2){ const U8 q0=(U8)__float2ll_rn(m[0][2+v]*4294967296.f); const U4 a=low[t*2+v],n=a+(U4)q0; low[t*2+v]=n; acc[t*4+2+v]+=(q0>>32)+(n<a); acc[t*4+v]+=(U8)__float2ll_rn(m[0][v]*UP); } } };
  // ---- weights stay: nine neighbours with channels 0 to 15; then 16 to 23 of two neighbours at a time: left and middle column in each of the three rows, right column rows 0 and 1; the last one alone, beside zeros
  for(int c=t;c<14*48;c+=256){ const int q=c/48,r=c%48,hf=r>>3&1; int n=q,h=hf; if(q>=9){ h=0; n=q<12?9+3*(q-9)+hf:q==12?11+3*hf:17; if(q==13) h=hf; } ask16(A0+G::W0+(U4)c*16,V+n*48+(r&~8)+h*8); }
  Reg cur=reg(it0),nx=reg(it0+1),nn=reg(it0+2); U4 a0=A0,a1=A0+NA,a2=A0+2*NA; int s_=cur.s; table(s_); FOR(j,J) askj(cur,a0,j); askf(cur,a0); asked(); arrived(); __syncthreads();
  known(); FOR(j,J) askj(nx,a1,j); askf(nx,a1); asked(); FOR(j,J) bendj(cur,a0,a1,nx.is&&!nx.first,j); bendf(cur,a0); adds(cur); arrived(); __syncthreads();
#pragma unroll 1
  for(int it=it0;it<it1;++it){ T_(1)
    if(ADD) FOR(k,MR) FOR(h,2){ C[k][0][2*h]=lo<T>(s2[k][h].x); C[k][0][2*h+1]=hi<T>(s2[k][h].x); C[k][1][2*h]=lo<T>(s2[k][h].y); C[k][1][2*h+1]=hi<T>(s2[k][h].y); C[k][2][2*h]=lo<T>(s1[k][h]); C[k][2][2*h+1]=hi<T>(s1[k][h]); } else FOR(k,MR) FOR(n_,3) FOR(v,4) C[k][n_][v]=0.f;
    if(nx.is&&nx.s!=s_){ s_=nx.s; table(s_); __syncthreads(); known(); }
    const bool keep=nn.is&&!nn.first;
    // steps of products; behind each a piece asked for or bent
    auto side=[&](int n){ FOR(j,J) if(n==j*STEP_ASK) askj(nn,a2,j); if(n==1) askf(nn,a2); FOR(j,J) if(n==BEND_AT+j*(STEPS-1-BEND_AT)/J) bendj(nx,a1,a2,keep,j); if(n==BEND_AT+1) bendf(nx,a1); };
    auto column=[&](auto e_){ static const int e=decltype(e_)::v; U4 a[2][4],b[3][6]; const U4 B=e<3?a0+la+(U4)e*16:a0+lp+(U4)(i>>4)*16; auto q_=[&](int y){ return (U4)(e<3?y*3+e:9+y)*768; }; grid4(a[0],B); FOR(y,3){ grid4(b[y],Wt+q_(y)); grid2(b[y]+4,Wt+q_(y)+512); }
      FOR(r,MR+2){ if(r<MR+1) grid4(a[(r+1)&1],B+(U4)((r+1)*BW)*16); if(!(SKIP&4)) FOR(y,3){ const int k=r-y; if(k>=0&&k<MR) FOR(z,3) mma<T>(C[k][z],a[r&1],b[y]+2*z); } side(e*(MR+2)+r); } }; column(Int<0>()); column(Int<1>()); column(Int<2>()); column(Int<3>());
    T_(2)
    auto last=[&](auto q_){ static const int q=decltype(q_)::v; U4 a[2][4],b[6]; const U4 B=a0+lp+(q?(U4)(2*BW+2)*16:(U4)((i>>4)*BW+2)*16); auto get=[&](U4*r,U4 p){ if(q) grid2(r,p); else grid4(r,p); }; if(q) FOR(k,2) a[k][2]=a[k][3]=0; get(a[0],B); grid4(b,Wt+(U4)(12+q)*768); grid2(b+4,Wt+(U4)(12+q)*768+512);
      FOR(k,MR){ if(k<MR-1) get(a[(k+1)&1],B+(U4)((k+1)*BW)*16); if(!(SKIP&4)) FOR(z,3) mma<T>(C[k][z],a[k&1],b+2*z); side(4*(MR+2)+q*MR+k); } }; last(Int<0>()); last(Int<1>());
    T_(3) asked(); adds(nx); leave(cur); if(it+1>=it1||nx.s!=cur.s) flush(cur.s);
    T_(4) arrived(); __syncthreads(); cur=nx; nx=nn; nn=reg(it+3); { const U4 q=a0; a0=a1; a1=a2; a2=q; } } SPAN_(1) }
// ---- handle, called as flowx in flow.cu; only 24 channels, SiLU. With neither stream nor X: 6, the way the weights have to lie (flat80.cu)
#ifndef FORM
#ifdef EMU
#define FORM Strip<64,2,4,4>
#else
#define FORM Strip<384,1,8,6>
#endif
#endif
#ifndef FORMS
#define FORMS FORM
#endif
#ifndef NAME
#define NAME flowx
#endif
template<class G,bool ADD> static int go(ST q,int B,Job l,Norm o,const void*X,const I8*Px,const void*V,const void*S,void*Y,I8*P,int*over){ const int items=B*G::RG,nb=min(units(),items); l.per=items/nb; l.rem=items%nb; if(G::BYTES>163840) return -2; if(!q&&!X) return 6;
  return launch(strip<HF,ADD,G>,nb,256,(size_t)G::BYTES,q,l,o,(const uint4*)X,Px,(const uint4*)V,(const uint4*)S,(uint4*)Y,P,over); }
extern "C" int NAME(ST q,int half,int act,int way,int B,int H,int W,int D,int C,int CO,int kd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const void*R,const I8*Px,const void*V,const void*S,void*Y,void*U,I8*P,int*over){ if(!half||kd!=1||D!=1||H!=W||W!=FORM::SZ||way>>13||C!=24||CO!=24||act!=1||R||Gb<1||CO%Gb||Ga<1||C%Ga||(!Px&&(q||X))) return -1; Job l; l.C=C; l.CI=2; l.Gb=Gb; l.per=l.rem=0; l.ylast=!(way>>12&1); l.gi=(65536u+CO/Gb-1)/(CO/Gb);       // gi: a channel times this, 16 bits down, is its group (right for all channels here)
  Norm o; o.G=Ga; o.N=(I8)H*W*(C/Ga); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0;
  const U4 hw=(U4)H*W; auto lay=[&](int bit,int c){ Lay y; const U4 blocks=(c+15)/16; const bool last=!(way>>bit&1); y.place=last?c/8:2; y.block=last?2:2*hw; y.layer=last?hw*(c/8):hw*blocks*2; return y; }; l.x=lay(8,C); l.r=lay(9,C); l.u=lay(10,C); l.s=lay(11,CO);
  return S?go<FORMS,true>(q,B,l,o,X,Px,V,S,Y,P,over):go<FORM,false>(q,B,l,o,X,Px,V,S,Y,P,over); }
