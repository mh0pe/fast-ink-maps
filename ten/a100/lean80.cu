// Flat 3x3 layers of both ink readers for Ampere cards (A100: sm_80), one launch each, written for few joules: averages and bend on the way in, products on the matrix units, what is still to be added, one rounding, answers and their averages out.
// A block fills a compute unit and stays: eight warps, two on each quarter's matrix unit. Nearly all registers hold running answers (48 tiles of 16 places x 8 outputs a warp), so a region is large, its numbers are brought and bent seldom and its weights serve many places.
// A round is one run of 16 inputs. While it is multiplied, the raw numbers of the next run are bent where they lie in shared memory, and those of the run after that are on their way there from the card's memory, as are the next weights. One meeting a round.
// A tile of places (rows r and r+MR, 8 places each) is read once a column of neighbours and serves the answers above, at and below it: MR+2 reads for 3*MR uses, each for all the warp's outputs. Everything that isn't a matrix instruction happens between two columns, when no weights are held; the two warps of a quarter do it at different times.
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
// a picture of SZ x SZ places, K groups of 8 outputs in PT equal parts; a region has PY x PX patches, each 8 places wide and 2*MR high; WN warps share a patch, NB (even) groups of outputs each
template<int SZ_,int K_,int PT_,int PY_,int PX_,int MR_,int WN_,int NB_> struct Plan{ static const int SZ=SZ_,K=K_,PT=PT_,PY=PY_,PX=PX_,MR=MR_,WN=WN_,NB=NB_,TY=PY*2*MR,TX=PX*8,BW=TX+2,NP=(TY+2)*BW,NA=NP*32,NK=WN*NB,NW=9*NK*256,NX=SZ/TX,NY=SZ/TY,RG=NX*NY,JX=(NP+127)/128,JW=(9*NK*16+255)/256;
  static_assert(PY*PX*WN==8&&NK*PT==K&&SZ%TX==0&&SZ%TY==0&&NB%2==0,"plan"); };
template<class T,int ACT,bool BEND,bool RES,bool ADD,class G>
__global__ void __launch_bounds__(256,1) lean(Job l,Norm o,const uint4*__restrict__ X,const uint4*__restrict__ Rs,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,uint4*__restrict__ U,I8*__restrict__ P,int*over){
  static const int SZ=G::SZ,K=G::K,PT=G::PT,MR=G::MR,WN=G::WN,NB=G::NB,NP2=NB/2,TY=G::TY,TX=G::TX,BW=G::BW,NP=G::NP,NA=G::NA,NK=G::NK,NW=G::NW,RG=G::RG,NX=G::NX,JX=G::JX,JW=G::JW,JB=(JX+1)/2,GP=NB>4?8:NB>2?4:2; static const U4 W0=3*NA,R0=W0+2*NW,T0=R0+(RES?2*NA:0);
  SHM; const int t=threadIdx.x&255,w=t>>5,i=t&31,b_=blockIdx.x,it0=b_*l.per+min(b_,l.rem),it1=it0+l.per+(b_<l.rem); int ns=0; (void)ns; T_(0) SPAN_(0)
  const int pt=w/WN,wn=w%WN,c0=wn*NB,h=t&1; const U4 A0=sh_at(shm),lane=A0+((U4)(i>>4)*NP+(U4)(i>>3&1)*(MR*BW)+(U4)(i&7)+(U4)(pt/G::PX*2*MR)*BW+(U4)(pt%G::PX)*8)*16; const bool lag=w>>2&1;
  struct Rnd{ int it,r,g; };                                                   // item (picture, region, part of the outputs), which of its rounds, and which run of inputs that is
  auto first=[&](int it){ Rnd q; q.it=it; q.r=0; q.g=(it/PT%RG*3+it%PT)%l.CI; return q; };              // every region starts with another run, so that not all units want the same weights at once
  auto on=[&](Rnd q){ if(++q.r==l.CI) return first(q.it+1); if(++q.g==l.CI) q.g=0; return q; };
  // piece j of this thread is 8 channels (half h of the run) of one place of the region with its frame
  auto askx=[&](const Rnd&q,U4 to,U4 tr){ if(q.it>=it1) return; const int q_=q.it/PT,s=q_/RG,rg=q_%RG,c8=2*q.g+h,y0=rg/NX*TY-1,x0=rg%NX*TX-1; const uint4*const x_=X+at(l.x,s,c8),*const r_=RES?Rs+at(l.r,s,c8):nullptr;
    FOR(j,JX){ const int c=(t>>1)+j*128,yy=c/BW,y=y0+yy,x=x0+c-yy*BW; if(c<NP&&(unsigned)y<(unsigned)SZ&&(unsigned)x<(unsigned)SZ){ const U4 pp=(U4)(y*SZ+x),d=(U4)(h*NP+c)*16; ask16(to+d,x_+(size_t)(pp*l.x.place)); if(RES) ask16(tr+d,r_+(size_t)(pp*l.r.place)); } } };
  auto askw=[&](const Rnd&q,U4 to){ if(q.it>=it1) return; const uint4*const v_=V+((size_t)q.g*9*K+(q.it%PT)*NK)*16; FOR(j,JW){ const int c=t+j*256,d=c/(NK*16),e=c-d*(NK*16); if(c<9*NK*16) ask16(to+(U4)c*16,v_+(size_t)(d*K*16+e)); } };
  auto bends=[&](const Rnd&q,U4 a_,U4 tr,int j0,auto n_){ if(q.it>=it1) return; const int q_=q.it/PT,s=q_/RG,rg=q_%RG,c8=2*q.g+h,y0=rg/NX*TY-1,x0=rg%NX*TX-1; float4 f[4]; if(BEND&&!(SKIP&1)) FOR(e,4) sh_get(A0+T0+(U4)(c8*4+e)*16,(U4*)(f+e));
    FOR(k,decltype(n_)::v){ const int c=(t>>1)+(j0+k)*128,yy=c/BW,xx=c-yy*BW,y=y0+yy,x=x0+xx; const U4 d=(U4)(h*NP+c)*16; if(c<NP){ U4 z[4]={0,0,0,0},r[4]; if((unsigned)y<(unsigned)SZ&&(unsigned)x<(unsigned)SZ){ if(!BEND) continue; sh_get(a_+d,z); if(RES) sh_get(tr+d,r); if(!(SKIP&1)) bend8<T,ACT,RES>(z,r,f);
          if(RES&&q.it%PT==0&&yy>=1&&yy<=TY&&xx>=1&&xx<=TX) U[at(l.u,s,c8)+(size_t)((U4)(y*SZ+x)*l.u.place)]=make_uint4(z[0],z[1],z[2],z[3]); } sh_put(a_+d,z); } } };
  auto table=[&](int s){ for(int c=t;c<l.C;c+=256){ float r,m; finish(Px+((size_t)s*o.G+c/(l.C/o.G))*3,o.N,o.cv,o.cm,o.eps,r,m); const float q=r*o.g[c],k=ACT==1?KE:1.f; *(float2*)(shm+T0+c*8)=make_float2(k*q,k*__fmaf_rn(q,-m,o.b[c])); } };
  auto place=[&](int rg){ return (U4)(rg/NX*TY+pt/G::PX*2*MR)*SZ+(U4)(rg%NX*TX+pt%G::PX*8+(i>>2)); };                       // this lane's first place
  float C[MR][NB][4];
  auto adds=[&](int it){ uint2 raw[MR][2][NP2]; const int q_=it/PT; const char*const p0=(const char*)(S+(size_t)(at(l.s,q_/RG,it%PT*NK+c0)+place(q_%RG)*l.s.place))+(i&3)*8; const U4 down=SZ*l.s.place*16; FOR(j,NP2) FOR(k,MR) FOR(h_,2) raw[k][h_][j]=*(const uint2*)(p0+(size_t)((U4)j*l.s.block*16+(U4)(k+h_*MR)*down));
    FOR(j,NP2) FOR(k,MR) FOR(h_,2){ const uint2 q=raw[k][h_][j]; C[k][2*j][2*h_]=lo<T>(q.x); C[k][2*j][2*h_+1]=hi<T>(q.x); C[k][2*j+1][2*h_]=lo<T>(q.y); C[k][2*j+1][2*h_+1]=hi<T>(q.y); } };
  auto leave=[&](int it){ const int q_=it/PT,s=q_/RG,rg=q_%RG,cc=it%PT*NK+c0; const U4 pl=place(rg); float m[GP][4]; FOR(z,GP) FOR(v,4) m[z][v]=0.f; const U4 PLA=l.ylast?K:2,BLK=l.ylast?2:2u*SZ*SZ; char*const o0=(char*)(Y+(size_t)((U4)s*(SZ*SZ*K)+(U4)(cc/2)*BLK+pl*PLA))+(i&3)*8;
    FOR(j,NP2) FOR(h_,2) FOR(k,MR){ U4 d[2]; FOR(z,2){ const int n_=2*j+z; const float*f=C[k][n_]+2*h_; d[z]=pack<T>(f[0],f[1]); const float f0=lo<T>(d[z]),f1=hi<T>(d[z]); m[n_][0]+=f0; m[n_][1]+=f1; m[n_][2]=__fmaf_rn(f0,f0,m[n_][2]); m[n_][3]=__fmaf_rn(f1,f1,m[n_][3]); } *(uint2*)(o0+(size_t)(((U4)(k+h_*MR)*SZ*PLA+(U4)j*BLK)*16))=make_uint2(d[0],d[1]); }
    // the averages: eight rows of lanes hold partial sums of all groups, each exchange halves the groups a lane still looks after; then whole numbers
    auto exch=[&](auto e_){ static const int e=decltype(e_)::v,bit=16>>e,half=(GP>>e)/2,HF_=half?half:1; const bool up=i&bit; FOR(z,HF_) FOR(v,4){ if(half){ const float stay=up?m[(z+half)%GP][v]:m[z][v],away=up?m[z][v]:m[(z+half)%GP][v]; m[z][v]=stay+__shfl_xor_sync(0xffffffffu,away,bit); } else m[z][v]+=__shfl_xor_sync(0xffffffffu,m[z][v],bit); } };
    exch(Int<0>()); exch(Int<1>()); exch(Int<2>()); const int n_=i>>2>>(GP==8?0:GP==4?1:2);
    if(n_<NB&&!((i>>2)&(8/GP-1))){ if(!(m[0][2]<1073741824.f)||!(m[0][3]<1073741824.f)) atomicAdd(over+s,1); const int g_=cc+n_; FOR(v,2){ const U4 c=g_/2*16+(i&3)*4+(g_&1)*2+v; U8*const d=(U8*)(P+((size_t)s*l.Gb+((c*l.gi)>>16))*3); const U8 q=(U8)__float2ll_rn(m[0][2+v]*4294967296.f); atomicAdd(d,(U8)__float2ll_rn(m[0][v]*UP)); atomicAdd(d+1,q&0xffffffffull); atomicAdd(d+2,q>>32); } } };
  // ---- the first round: its numbers and weights, then its bend, beside it the numbers of the second
  Rnd cur=first(it0),nx=on(cur),nn=on(nx); U4 a0=A0,a1=A0+NA,a2=A0+2*NA,w0=A0+W0,w1=w0+NW,r0=A0+R0,r1=r0+NA; if(it0>=it1) return; int s_=it0/PT/RG; if(BEND) table(s_); auto turn=[&](){ { const U4 q=a0; a0=a1; a1=a2; a2=q; } { const U4 q=w0; w0=w1; w1=q; } { const U4 q=r0; r0=r1; r1=q; } };
  askx(cur,a0,r0); askw(cur,w0); asked(); arrived(); __syncthreads(); askx(nx,a1,r1); asked(); bends(cur,a0,r0,0,Int<JX>()); arrived(); __syncthreads(); int u=0; (void)u;
#pragma unroll 1
  for(int it=it0;it<it1;++it){ if(ADD) adds(it); else FOR(k,MR) FOR(n_,NB) FOR(v,4) C[k][n_][v]=0.f;
#pragma unroll 1
    for(int r_=0;r_<l.CI;++r_,++u){ const bool go=nx.it<it1,DX=!(SKIP&32)||u<1,DB=!(SKIP&32)||u<2,DW=!(SKIP&16)||u<1; (void)u; T_(1)
      if(BEND&&go&&nx.it/PT/RG!=s_){ s_=nx.it/PT/RG; table(s_); __syncthreads(); }
      if(!lag){ if(DW) askw(nx,w1); if(DX) askx(nn,a2,r0); asked(); }
      FOR(e,3){ T_(2) U4 a[2][4],b[3][NP2][4]; const U4 A=a0+(lane-A0)+(U4)e*16; const U4 B=w0+(U4)(e*NK+c0)*256+(U4)i*16;
        grid4(a[0],A); FOR(y,3) FOR(j,NP2) grid4(b[y][j],B+(U4)(y*3*NK+2*j)*256);
        FOR(r,MR+2){ if(r==MR/2+1){ T_(3) } if(r<MR+1) grid4(a[(r+1)&1],A+(U4)((r+1)*BW)*16); if(!(SKIP&4)) FOR(y,3){ const int k=r-y; if(k>=0&&k<MR) FOR(j,NP2){ mma<T>(C[k][2*j],a[r&1],b[y][j]); mma<T>(C[k][2*j+1],a[r&1],b[y][j]+2); } } }
        T_(4) if(e==0){ if(lag){ if(DW) askw(nx,w1); if(DX) askx(nn,a2,r0); asked(); } else if(DB) bends(nx,a1,r1,0,Int<JB>()); } else if(e==1){ if(DB) bends(nx,a1,r1,lag?0:JB,Int<JB>()); } else if(lag&&DB) bends(nx,a1,r1,JB,Int<JB>()); }
      T_(5) if(r_<l.CI-1){ arrived(); __syncthreads(); cur=nx; nx=nn; nn=on(nn); turn(); } }
    T_(6) if(SKIP&8){ float f=0; FOR(k,MR) FOR(n_,NB) FOR(v,4) f+=C[k][n_][v]; if(f==1.2345f) atomicAdd(over,1); } else leave(it);
    T_(7) arrived(); __syncthreads(); cur=nx; nx=nn; nn=on(nn); turn(); } SPAN_(1) }
// ---- handle, called as flowx in flow.cu (kd = 1, D = 1). -1: not a layer this step can do. With neither stream nor X: 6, the way the weights have to lie: [16 inputs][neighbour][16 outputs][two groups: outputs 0,1,4,5,8,9,12,13 and 2,3,6,7,10,11,14,15][half][output][8 inputs]
struct Args{ ST q; int B; Job l; Norm o; const void*X,*R,*V,*S; const I8*Px; void*Y,*U; I8*P; int*over; };
template<class T,int ACT,bool BEND,bool RES,bool ADD,class G> static int go(const Args&a){ Job l=a.l; const int items=a.B*G::RG*G::PT,nb=min(units(),items); l.per=items/nb; l.rem=items%nb; if(l.C%16) return -1; const size_t bytes=(size_t)(RES?5:3)*G::NA+2*G::NW+(size_t)l.C*8; if(bytes>163840) return -2; if(!a.q&&!a.X) return 6;
  return launch(lean<T,ACT,BEND,RES,ADD,G>,nb,256,bytes,a.q,l,a.o,(const uint4*)a.X,(const uint4*)a.R,a.Px,(const uint4*)a.V,(const uint4*)a.S,(uint4*)a.Y,(uint4*)a.U,a.P,a.over); }
#ifndef SHAPES
#define SHAPES 0x68
#endif
// ---- the forms: SZ,K,PT, PY,PX,MR, WN,NB
#ifdef EMU                                                                     // smaller pictures of the same kind
#define L256 Plan<32,32,2, 1,2,8, 4,4>
#define L128 Plan<32,16,1, 1,2,8, 4,4>
#define L96 Plan<32,12,1, 1,4,8, 2,6>
#define L64 Plan<64,8,1, 1,4,8, 2,4>
#define L48 Plan<64,6,1, 2,4,8, 1,6>
#endif
#ifndef L256
#define L256 Plan<48,32,2, 1,2,12, 4,4>
#endif
#ifndef L128
#define L128 Plan<96,16,1, 1,2,12, 4,4>
#endif
#ifndef L96
#define L96 Plan<96,12,1, 2,2,6, 2,6>
#endif
#ifndef L64
#define L64 Plan<192,8,1, 1,4,12, 2,4>
#endif
#ifndef L48
#define L48 Plan<192,6,1, 2,4,8, 1,6>
#endif
// kinds: bit 0 unbent, 1 SiLU, 2 SiLU and an addition, 3 LeakyReLU, 4 LeakyReLU with what goes past. ONLY: the kinds in this library
#ifndef ONLY
#define ONLY 31
#endif
template<int CO> constexpr int kinds(){ return ONLY&(CO==48||CO==96?6:CO==256?31:25); }
template<class T,int ACT,bool BEND,bool RES,bool ADD> static int shape(const Args&a,int CO,int W){ static const int KIND=ACT==0?0:ACT==1?(ADD?2:1):(RES?4:3); (void)KIND;
#define FORM(co,PL) if constexpr(kinds<co>()>>KIND&1) if(CO==co&&W==PL::SZ) return go<T,ACT,BEND,RES,ADD,PL>(a);
#if SHAPES&4
  FORM(48,L48)
#endif
#if SHAPES&8
  FORM(64,L64)
#endif
#if SHAPES&16
  FORM(96,L96)
#endif
#if SHAPES&32
  FORM(128,L128)
#endif
#if SHAPES&64
  FORM(256,L256)
#endif
  return -1; }
template<class T> static int pick(const Args&a,int act,bool bent,bool res,bool add,int CO,int W){
  if(!bent) return res||add?-1:shape<T,0,false,false,false>(a,CO,W);
  if(act==1) return res?-1:add?shape<T,1,true,false,true>(a,CO,W):shape<T,1,true,false,false>(a,CO,W);
  if(act==2) return add?-1:res?shape<T,2,true,true,false>(a,CO,W):shape<T,2,true,false,false>(a,CO,W); return -1; }
#ifndef NAME
#define NAME flowx
#endif
extern "C" int NAME(ST q,int half,int act,int way,int B,int H,int W,int D,int C,int CO,int kd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const void*R,const I8*Px,const void*V,const void*S,void*Y,void*U,I8*P,int*over){ if(!half||kd!=1||D!=1||H!=W||way>>13||C%16||CO%8||Gb<1||CO%Gb||(Ga>0&&C%Ga)||act<0||act>2) return -1; Args a; a.q=q; a.B=B; a.X=X; a.R=R; a.V=V; a.S=S; a.Px=Px; a.Y=Y; a.U=U; a.P=P; a.over=over; Job&l=a.l; l.C=C; l.CI=C/16; l.Gb=Gb; l.per=l.rem=0; l.ylast=!(way>>12&1); l.gi=(65536u+CO/Gb-1)/(CO/Gb);       // gi: a channel times this, 16 bits down, is its group (right for all channels here)
  a.o.G=Ga; a.o.N=(I8)H*W*(Ga>0?C/Ga:1); const double n=(double)a.o.N; a.o.cv=(float)(1./4294967296./n/n); a.o.cm=(float)(1./65536./n); a.o.eps=eps; a.o.g=g; a.o.b=b; a.o.cb=0;
  const U4 hw=(U4)H*W; auto lay=[&](int bit,int c){ Lay y; const U4 blocks=(c+15)/16; const bool last=!(way>>bit&1); y.place=last?c/8:2; y.block=last?2:2*hw; y.layer=last?hw*(c/8):hw*blocks*2; return y; }; l.x=lay(8,C); l.r=lay(9,C); l.u=lay(10,C); l.s=lay(11,CO);
  const bool ask=!q&&!X,bent=ask?act!=0:Px!=nullptr; return pick<HF>(a,act,bent,R!=nullptr,S!=nullptr,CO,W); }
