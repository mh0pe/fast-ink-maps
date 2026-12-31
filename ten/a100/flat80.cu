// All flat 3x3 layers of both ink readers (24 to 320 channels) as one launch each, for Ampere cards (A100: sm_80): averages and bend on the way in, products on the matrix units, what is still to be added, one rounding, answers and their averages out.
// A block fills a compute unit and stays: four warps multiply, one on each quarter's matrix unit, four feed them. The feeders bring everything from the card's memory into registers, one run of 16 inputs ahead, bend it and lay it into the unit's shared memory, a ring of Q runs (copies straight into shared memory cost its only port a clock for every 16 bytes).
// A multiplying warp keeps the running answers of its patch (8 places wide, 2*MR high) and its groups of 8 outputs in registers. Rows t and t+MR make a tile of 16 places; the same row pair serves the neighbours above, at and below, so of 3*MR reads only MR+2 are left. Everything a step needs is asked for one step ahead, into the registers that were just used for the last time.
// What is added comes through the same ring, as runs whose weights are ones: the sum happens in 32 bits, before the one rounding. The four warps don't wait for each other: a counter says how many runs have been laid down, four others how many each warp is through with.
#include "base.h"
#ifdef EMU
#define APART()
// the stand-in: shared memory starts every block full of numbers that aren't any
#define SHM char*const shm=emu_shm
#define PAUSE() emu::yield(5)
#define __threadfence_block()
static void junk(){ memset(emu_shm,0x7f,sizeof emu_shm); } static bool junk_=(emu::begin=junk,true); static int units_=5; extern "C" void set_units(int n){ units_=n; } static int units(){ return units_; }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ GOS(nb,th,bytes,q,f)(a...); return 0; }
static inline float __shfl_xor_sync(uint32_t,float v,int k){ memcpy(emu::lanebuf[emu::cur],&v,4); warp_meet(); float r; memcpy(&r,emu::lanebuf[emu::cur^k],4); warp_meet(); return r; }
static inline long long __float2ll_rn(float x){ return !(x<9.2233720368547758e18f)?(x!=x?(long long)0x8000000000000000ull:0x7fffffffffffffffll):x<=-9.2233720368547758e18f?(long long)0x8000000000000000ull:llrintf(x); }
#else
#define APART() asm volatile("":::"memory")                                 // keeps the compiler from turning what follows an if into choices worked out every time
#define SHM extern __shared__ __align__(128) char shm[]
#define PAUSE()
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
#endif
// how an array lies, in pieces of 16 bytes (8 channels): a place's channels side by side, or blocks of 16 channels, each a whole picture
struct Lay{ U4 layer,place,block; };
DEV U4 at(const Lay&a,int s,int c8){ return (U4)s*a.layer+(U4)(c8>>1)*a.block+(U4)(c8&1); }
struct Job{ int C,CI,per,rem,Gb,tab,ylast; U4 gi; Lay x,r,u,s; };
// one matrix instruction: d (16 places x 8 outputs) += a (16 places x 16 inputs) * b (16 inputs x 8 outputs). Lane l holds of d: places l/4 and l/4+8, outputs 2(l%4) and the next
#ifdef EMU
DEV U4 sh_at(const void*p){ return (U4)((const char*)p-emu_shm); }
template<class T> DEV void mma(float*d,const U4*a,const U4*b){ emu_mma<std::is_same<T,HF>::value>(d,a,b); }
template<int M> DEV void grids(U4*r,U4 a){ const int t=emu::cur,w=t/32*32,l=t%32; emu::lanebuf[t][0]=a; warp_meet(); for(int j=0;j<M;++j){ const U4 q=emu::lanebuf[w+8*j+l/4][0]; if(q%16||q+16>sizeof emu_shm){ fprintf(stderr,"emu: grid at %u\n",q); abort(); } memcpy(r+j,emu_shm+q+l%4*4,4); } warp_meet(); }
DEV void grid4(U4*r,U4 a){ grids<4>(r,a); }
DEV void grid2(U4*r,U4 a){ grids<2>(r,a); }
DEV void sh_put(U4 a,const U4*v){ if(a%16||a+16>sizeof emu_shm) abort(); memcpy(emu_shm+a,v,16); }
DEV void sh_get(U4 a,U4*v){ if(a%16||a+16>sizeof emu_shm) abort(); memcpy(v,emu_shm+a,16); }
DEV void tell(U4 a,U4 v){ memcpy(emu_shm+a,&v,4); emu::news=true; }
DEV U4 look(U4 a){ U4 v; memcpy(&v,emu_shm+a,4); return v; }
DEV void look4(U4 a,U4*v){ memcpy(v,emu_shm+a,16); }
DEV void put2(void*p,U4 a,U4 b){ if((size_t)p%8) abort(); ((U4*)p)[0]=a; ((U4*)p)[1]=b; }
DEV void put1(void*p,U4 a){ *(U4*)p=a; }
DEV void get2(const void*p,U4*r){ if((size_t)p%8) abort(); r[0]=((const U4*)p)[0]; r[1]=((const U4*)p)[1]; }
DEV void feeders(){ meet(1,128); }
static std::vector<std::pair<U4,uint4>> way_[emu::MAXT]; DEV void ask16(U4 to,const uint4*p){ way_[emu::cur].push_back({to,*p}); }
DEV void asked(){}
DEV void arrived(){ for(auto&c:way_[emu::cur]) memcpy(emu_shm+c.first,&c.second,16); way_[emu::cur].clear(); }
#else
DEV U4 sh_at(const void*p){ return (U4)__cvta_generic_to_shared(p); }
template<class T> DEV void mma(float*d,const U4*a,const U4*b);
#define MMA(K) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." K "." K ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]))
template<> DEVX void mma<HF>(float*d,const U4*a,const U4*b){ MMA("f16"); }
template<> DEVX void mma<BF>(float*d,const U4*a,const U4*b){ MMA("bf16"); }
// four (two) grids of 8x8 numbers from shared memory: lane 8j+r names row r of grid j
DEV void grid4(U4*r,U4 a){ asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a)); }
DEV void grid2(U4*r,U4 a){ asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(r[0]),"=r"(r[1]):"r"(a)); }
DEV void sh_put(U4 a,const U4*v){ asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"::"r"(a),"r"(v[0]),"r"(v[1]),"r"(v[2]),"r"(v[3]):"memory"); }
DEV void sh_get(U4 a,U4*v){ asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a)); }
DEV void tell(U4 a,U4 v){ asm volatile("st.volatile.shared.b32 [%0], %1;"::"r"(a),"r"(v):"memory"); }
DEV U4 look(U4 a){ U4 v; asm volatile("ld.volatile.shared.b32 %0, [%1];":"=r"(v):"r"(a):"memory"); return v; }      // volatile: otherwise the compiler takes a waiting loop for a loop without effect and drops it
DEV void look4(U4 a,U4*v){ asm volatile("ld.volatile.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a):"memory"); }
DEV void put2(void*p,U4 a,U4 b){ asm volatile("st.global.v2.b32 [%0], {%1,%2};"::"l"(p),"r"(a),"r"(b):"memory"); }
DEV void put1(void*p,U4 a){ asm volatile("st.global.b32 [%0], %1;"::"l"(p),"r"(a):"memory"); }
DEV void get2(const void*p,U4*r){ asm volatile("ld.global.v2.b32 {%0,%1}, [%2];":"=r"(r[0]),"=r"(r[1]):"l"(p)); }
DEV void feeders(){ asm volatile("bar.sync 1,128;":::"memory"); }
// copies from the card's memory straight into the unit's; whoever asked has to wait for them before the meeting after which others read them
DEV void ask16(U4 to,const uint4*p){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(to),"l"(p):"memory"); }
DEV void asked(){ asm volatile("cp.async.commit_group;":::"memory"); }
DEV void arrived(){ asm volatile("cp.async.wait_group 0;":::"memory"); }
#endif
template<int K_> struct Int{ static const int v=K_; };
#ifndef CARRY
#define CARRY 1                                                             // 1: the last step of a run already asks for the first numbers of the next one
#endif
#ifndef GT128
#define GT128 4
#endif
#ifndef SKIP
#define SKIP 0                                                              // only for measuring: 1 no bends, 2 no raw numbers, 4 no matrix instructions, 8 answers not written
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
// a picture of SZ x SZ places, K groups of 8 outputs, worked through in PT parts; RY x RX patches a region, each 8 places wide and 2*MR high; WN warps share a patch, each with up to NB groups of 8 outputs; GT tiles take turns with the same weights; a feeding thread brings J pieces of 16 bytes a run. STAY: all weights stay in shared memory
template<int SZ_,int K_,int PT_,int RY_,int RX_,int MR_,int WN_,int NB_,int GT_,bool STAY_,int Q_> struct Plan{
  static const int SZ=SZ_,K=K_,PT=PT_,RY=RY_,RX=RX_,MR=MR_,WN=WN_,NB=NB_,GT=GT_,Q=Q_; static const bool STAY=STAY_;
  static const int TY=RY*2*MR,TX=RX*8,BW=TX+2,NP=(TY+2)*BW,NA=NP*32,WM=RY*RX,NK=WN*NB,NW=9*NK*256,NX=SZ/TX,NY=SZ/TY,RG=NX*NY,J=(2*NP+127)/128,JW=STAY?0:(9*NK*16+127)/128,TH=256;
  static_assert(WM*WN==4&&SZ%TX==0&&SZ%TY==0&&MR%GT==0&&(K<4||(NB%2==0&&K%2==0))&&2*TY*TX<=J*128,"plan"); };
// the parts of the outputs, in pairs of groups: the first K/2%PT parts have one pair more; within a part the first warp has one more
template<class G> DEV int part0(int p){ static const int q=G::K/2/G::PT,r=G::K/2%G::PT; return G::PT==1?0:2*(p*q+(p<r?p:r)); }
template<class G> DEV int partn(int p){ return G::PT==1?G::K:part0<G>(p+1)-part0<G>(p); }
template<class T,int ACT,bool BEND,bool RES,bool ADD,class G>
__global__ void __launch_bounds__(G::TH,1) flat(Job l,Norm o,const uint4*__restrict__ X,const uint4*__restrict__ Rs,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,uint4*__restrict__ U,I8*__restrict__ P,int*over){
  static const int SZ=G::SZ,K=G::K,PT=G::PT,MR=G::MR,WN=G::WN,NB=G::NB,GT=G::GT,Q=G::Q,TY=G::TY,TX=G::TX,BW=G::BW,NP=G::NP,NA=G::NA,WM=G::WM,NK=G::NK,NW=G::NW,RG=G::RG,NX=G::NX,J=G::J,JW=G::JW,RY=G::RY,RX=G::RX; static const bool STAY=G::STAY;
  SHM; const int t=threadIdx.x,w=t/32,i=t%32,b_=blockIdx.x,it0=b_*l.per+min(b_,l.rem),it1=it0+l.per+(b_<l.rem);
  const U4 A0=sh_at(shm),W0=A0+Q*NA,FED=A0+l.tab,USED=FED+16,ONES=FED+32; float2*const ab=(float2*)(shm+l.tab+32+768); int ns=0; (void)ns; T_(0)
  if(t<8) tell(FED+t*4,0);
  if(ADD&&t<48){ const int h=t>>3&1,r=t&7,c=t<32?(r>>1)*4+(t>>4)*2+(r&1):r; U4 v[4]={0,0,0,0}; if(c>>3==h) v[(c&7)>>1]=c&1?0x3c000000u:0x3c00u; sh_put(ONES+t*16,v); }                      // weights that hand 16 numbers through, in the two orders of the outputs
  if(STAY) for(int c=t;c<l.CI*NW/16;c+=256){ const uint4 q=V[c]; const U4 v[4]={q.x,q.y,q.z,q.w}; sh_put(W0+c*16,v); }
  __syncthreads();
#define FOR(v,n) UNROLL \
  for(int v=0;v<(n);++v)
  if(w<4){ // -------- multiply
    const int wm=w%WM,wn=w/WM,py=RX==1?wm:wm/2,px=RX==1?0:wm%2; const U4 lane=((U4)(i>>4)*NP+(U4)(i>>3&1)*(MR*BW)+(U4)(i%8))*16+((U4)(py*2*MR)*BW+(U4)px*8)*16+A0; U4 u=0;
    auto rows=[&](U4*r,U4 A,int p,int e){ grid4(r,A+(U4)((p+1)*BW+e)*16); };        // row pair p, p+MR (p from -1) of the patch, moved by e-1 places
    auto slot=[&](U4 u){ return lane+(U4)(u%Q)*NA; };
    auto there=[&](U4 u){ while((int)(look(FED)-u)<=0) PAUSE(); };                       // run u lies in the ring
    auto item=[&](int it,int c0,auto n_){ static const int N=decltype(n_)::v,NP2=(N+1)/2; float C[MR][N][4]; U4 a[MR][4],b[NP2][4];                                                   // c0: this warp's first group of outputs within the part
      FOR(k,MR) FOR(n,N) FOR(v,4) C[k][n][v]=0.f;
      auto wts=[&](U4*r,U4 Wt,int d,int j){ const U4 f=Wt+(U4)(d*NK+2*j)*256; if(2*j+1<N) grid4(r,f); else grid2(r,f); };
      if(ADD){ if(N>1) grid4(b[0],ONES+(U4)i*16); if(N&1) grid2(b[NP2-1],ONES+512+(U4)(i%16)*16); const int nb=(partn<G>(it%PT)+1)/2; for(int k=0;k<nb;++k,++u){ there(u); const int j_=k-c0/2; const U4 A=slot(u);
          FOR(j,NP2) if(j==j_){ FOR(k_,MR) rows(a[k_],A,k_,1); FOR(k_,MR){ mma<T>(C[k_][2*j],a[k_],b[2*j+1<N?0:NP2-1]); if(2*j+1<N) mma<T>(C[k_][2*j+1<N?2*j+1:2*j],a[k_],b[0]+2); } } if(i==0) tell(USED+w*4,u+1); } }
      there(u); T_(2) U4 A=slot(u); const U4 wl=W0+(U4)c0*256+(U4)i*16; U4 Wt=wl+(STAY?0u:(u%Q)*NW);
      FOR(k,MR) rows(a[k],A,k-1,0); FOR(j,NP2) wts(b[j],Wt,0,j);
      for(int g=0;g<l.CI;++g){ const bool more=g+1<l.CI; const U4 A2=slot(u+1),W2=wl+(U4)(STAY?g+1:(u+1)%Q)*NW;
        if(!CARRY&&g>0){ there(u); FOR(k,MR) rows(a[k],A,k-1,0); FOR(j,NP2) wts(b[j],Wt,0,j); }
        if(!(SKIP&4))
          FOR(e,3) FOR(y,3){ const int ph=2*e; const bool last=e==2&&y==2; if(CARRY&&last&&more){ T_(3) there(u+1); T_(4) }
            FOR(q,MR/GT) FOR(j,NP2){ FOR(z,GT){ const int k=q*GT+z,v=(k+y+ph)%MR; mma<T>(C[k][2*j],a[v],b[j]); if(2*j+1<N) mma<T>(C[k][2*j+1<N?2*j+1:2*j],a[v],b[j]+2);
                if(j==NP2-1){ if(y<2){ if(k==0) rows(a[v],A,MR-1+y,e); } else if(e<2) rows(a[v],A,k-1,e+1); else if(CARRY&&more) rows(a[v],A2,v-1,0); } }
              if(q==MR/GT-1){ if(!last) wts(b[j],Wt,y<2?y*3+3+e:e+1,j); else if(CARRY&&more) wts(b[j],W2,0,j); } } }
        ++u; if(i==0) tell(USED+w*4,u); A=A2; Wt=W2; }
      // ---- the answers: round once, write, average
      T_(5) if(SKIP&8){ float f=0; FOR(k,MR) FOR(n,N) FOR(v,4) f+=C[k][n][v]; if(f==1.2345f) atomicAdd(over,1); return; }
      const int part=it%PT,r_=it/PT,s=r_/RG,rg=r_%RG,cc=part0<G>(part)+c0,y0=rg/NX*TY+py*2*MR,x0=rg%NX*TX+px*8+i/4; const U4 pl=(U4)y0*SZ+x0;
      auto leave=[&](auto last_){ static const bool LAST=decltype(last_)::v; static const U4 LAY=(U4)SZ*SZ*(LAST?K:(K+1)/2*2),PLA=LAST?K:2,BLK=LAST?2:2u*SZ*SZ; char*const o0=(char*)(Y+(U4)s*LAY+(U4)(cc/2)*BLK+pl*PLA)+(i%4)*8;
        FOR(j,NP2){ static const int H=2; const bool two=2*j+1<N; float m[2][4];
          FOR(z,2) FOR(v,4) m[z][v]=0.f;
          FOR(h,2) FOR(k,MR){ U4 d[2]={0,0};
            FOR(z,two?2:1){ const float*f=C[k][2*j+z]+2*h; d[z]=pack<T>(f[0],f[1]); const float g0_=lo<T>(d[z]),g1=hi<T>(d[z]); m[z][0]+=g0_; m[z][1]+=g1; m[z][2]=__fmaf_rn(g0_,g0_,m[z][2]); m[z][3]=__fmaf_rn(g1,g1,m[z][3]); }
            char*const p=o0+(size_t)((k+h*MR)*SZ*PLA+j*BLK)*16; if(two) put2(p,d[0],d[1]); else put1(p-(i%4)*4,d[0]); }
          FOR(z,two?2:1){
            FOR(v,4){ float f=m[z][v]; f+=__shfl_xor_sync(0xffffffffu,f,4); f+=__shfl_xor_sync(0xffffffffu,f,8); f+=__shfl_xor_sync(0xffffffffu,f,16); m[z][v]=f; }
            if(i<4) FOR(v,2){ if(!(m[z][2+v]<1073741824.f)) atomicAdd(over+s,1); const int c=(cc/2+j)*16+(two?i*4+z*2:i*2)+v; I8*const d=P+((size_t)s*l.Gb+(((U4)c*l.gi)>>16))*3; const U8 q=(U8)__float2ll_rn(m[z][2+v]*4294967296.f); atomicAdd((U8*)d,(U8)__float2ll_rn(m[z][v]*UP)); atomicAdd((U8*)d+1,q&0xffffffffull); atomicAdd((U8*)d+2,q>>32); } } } };
      if(l.ylast) leave(Int<1>()); else leave(Int<0>()); T_(6) };
    T_(1)
    for(int it=it0;it<it1;++it){ const int n=partn<G>(it%PT),n0=WN==1?n:(n/2+1)/2*2,c0=wn?n0:0,mine=WN==1?n:wn?n-n0:n0; if(mine==NB||PT*WN==1) item(it,c0,Int<NB>()); else item(it,c0,Int<(NB>2?NB-2:NB)>()); } }
  else{ // -------- feed
    const int f=t-128,pl=f&1; U4 n[J][4],nr[J][4],nw[JW+1][4],v[J][4],vr[J][4],vw[JW+1][4]; const int CI=l.CI;
    struct Run{ int it,k; };                                                    // run k of an item: first what is added, a pair of groups each, then the inputs
    auto adds=[&](const Run&r){ return ADD?(partn<G>(r.it%PT)+1)/2:0; };
    auto on=[&](Run r){ if(++r.k==adds(r)+CI){ r.k=0; ++r.it; } return r; };
    auto spot=[&](int j,int&yy,int&xx){ const int c=(f>>1)+j*64; yy=c/BW; xx=c%BW; return c<NP; };          // piece j of this thread: its place in the region with its frame
    auto inner=[&](int j,int&yy,int&xx){ const int c=(f>>1)+j*64; yy=c/TX+1; xx=c%TX+1; return c<TY*TX; };                                       // the same without the frame
    auto wpc=[&](int j,int nk,int&d,int&r){ const int c=f+j*128; d=c/(NK*16); r=c%(NK*16); return c<9*NK*16&&r<nk*16; };
    auto ask=[&](const Run&r){ const int part=r.it%PT,q=r.it/PT,s=q/RG,rg=q%RG,y0=rg/NX*TY-1,x0=rg%NX*TX-1,na=adds(r);
      if(ADD&&r.k<na){ const uint4*const s0=S+at(l.s,s,part0<G>(part)+2*r.k+pl); const bool have=part0<G>(part)+2*r.k+pl<K; FOR(j,(2*TY*TX+127)/128){ int yy,xx; if(inner(j,yy,xx)&&have){ const uint4 z=s0[(size_t)(((U4)(y0+yy)*SZ+(U4)(x0+xx))*l.s.place)]; n[j][0]=z.x; n[j][1]=z.y; n[j][2]=z.z; n[j][3]=z.w; } } return; }
      int g=r.k-na; if(!STAY){ g+=(rg*3+part)%CI; if(g>=CI) g-=CI; } const int c8=2*g+pl;
      if(!STAY){ const int c0=part0<G>(part),nk=partn<G>(part); const uint4*const w0=V+((size_t)g*9*K+c0)*16; FOR(j,JW){ int d,e; if(wpc(j,nk,d,e)){ const uint4 z=w0[(size_t)(d*K*16+e)]; nw[j][0]=z.x; nw[j][1]=z.y; nw[j][2]=z.z; nw[j][3]=z.w; } } }
      if(c8<l.C/8&&!(SKIP&2)){ const uint4*const x_=X+at(l.x,s,c8),*const q_=RES?Rs+at(l.r,s,c8):nullptr;
        FOR(j,J){ int yy,xx; if(spot(j,yy,xx)&&(unsigned)(y0+yy)<(unsigned)SZ&&(unsigned)(x0+xx)<(unsigned)SZ){ const U4 pp=(U4)(y0+yy)*SZ+(U4)(x0+xx); const uint4 z=x_[(size_t)(pp*l.x.place)]; n[j][0]=z.x; n[j][1]=z.y; n[j][2]=z.z; n[j][3]=z.w; if(RES){ const uint4 h=q_[(size_t)(pp*l.r.place)]; nr[j][0]=h.x; nr[j][1]=h.y; nr[j][2]=h.z; nr[j][3]=h.w; } } } } };
    auto table=[&](int s,int turn){ for(int c=f;c<l.C;c+=128){ float r,m; finish(Px+((size_t)s*o.G+c/(l.C/o.G))*3,o.N,o.cv,o.cm,o.eps,r,m); const float q=r*o.g[c]; ab[turn*l.C+c]=make_float2(q,__fmaf_rn(q,-m,o.b[c])); } feeders(); };
    FOR(j,J) FOR(k,4) n[j][k]=nr[j][k]=0; FOR(j,JW) FOR(k,4) nw[j][k]=0;
    Run now={it0,0}; ask(now); int turn=0,s_=-1; U4 u=0;
    while(now.it<it1){ const Run nx=on(now); T_(8) FOR(j,J) FOR(k,4){ v[j][k]=n[j][k]; if(RES) vr[j][k]=nr[j][k]; } FOR(j,JW) FOR(k,4) vw[j][k]=nw[j][k];
      if(nx.it<it1) ask(nx); const int part=now.it%PT,q=now.it/PT,s=q/RG,rg=q%RG,y0=rg/NX*TY-1,x0=rg%NX*TX-1,na=adds(now); T_(9)
      if(BEND&&s!=s_){ s_=s; turn^=1; table(s,turn); } T_(10)
      for(;;){ U4 d[4]; look4(USED,d); int most=0; FOR(k,4) most=max(most,(int)(u-d[k])); if(most<Q) break; PAUSE(); } T_(11) const U4 to=A0+(U4)(u%Q)*NA+(U4)(pl*NP)*16;
      if(ADD&&now.k<na){ const bool have=part0<G>(part)+2*now.k+pl<K; FOR(j,(2*TY*TX+127)/128){ int yy,xx; if(inner(j,yy,xx)){ const U4 z[4]={have?v[j][0]:0,have?v[j][1]:0,have?v[j][2]:0,have?v[j][3]:0}; sh_put(to+(U4)(yy*BW+xx)*16,z); } } }
      else{ int g=now.k-na; if(!STAY){ g+=(rg*3+part)%CI; if(g>=CI) g-=CI; } const int c8=2*g+pl; const bool have=c8<l.C/8;
        if(!STAY){ const int nk=partn<G>(part); FOR(j,JW){ int d,e; if(wpc(j,nk,d,e)) sh_put(W0+(U4)(u%Q)*NW+(U4)(f+j*128)*16,vw[j]); } }
        if(BEND&&have&&!(SKIP&1)){ U4 qd[4][4]; const U4 q0=sh_at(ab+turn*l.C+c8*8); FOR(k,4) sh_get(q0+k*16,qd[k]);
          FOR(j,J) FOR(k,4){ const float a0=__uint_as_float(qd[k][0]),e0=__uint_as_float(qd[k][1]),a1=__uint_as_float(qd[k][2]),e1=__uint_as_float(qd[k][3]); float g0=__fmaf_rn(a0,lo<T>(v[j][k]),e0),g1=__fmaf_rn(a1,hi<T>(v[j][k]),e1); if(RES) g0+=lo<T>(vr[j][k]),g1+=hi<T>(vr[j][k]); v[j][k]=pack<T>(bend<ACT>(g0),bend<ACT>(g1)); } }
        FOR(j,J){ int yy,xx; if(spot(j,yy,xx)){ const bool in=have&&(unsigned)(y0+yy)<(unsigned)SZ&&(unsigned)(x0+xx)<(unsigned)SZ; const U4 z[4]={in?v[j][0]:0,in?v[j][1]:0,in?v[j][2]:0,in?v[j][3]:0}; sh_put(to+(U4)(yy*BW+xx)*16,z);
            if(RES&&in&&part==0&&yy>=1&&yy<=TY&&xx>=1&&xx<=TX) U[at(l.u,s,c8)+(size_t)(((U4)(y0+yy)*SZ+(U4)(x0+xx))*l.u.place)]=make_uint4(v[j][0],v[j][1],v[j][2],v[j][3]); } } }
      T_(12) __threadfence_block(); feeders(); ++u; if(f==0) tell(FED,u); now=nx; } } }

// ==== the same layers with eight warps that all do the same (`even`), a form for each shape below
// A round is GR runs of 16 inputs. Three rounds are under way at once: one is multiplied; the next is bent, piece by piece between the matrix instructions (a matrix instruction keeps the unit busy for 8 clocks but takes one to start), and laid into the other buffer; the raw numbers of the one after that are asked for into the registers just emptied. One meeting a round.
// Weights come by copies straight into shared memory (or stay there from the start: STAY). What is to be added is the first value of the running answers. The averages of the answers are taken over a patch in registers (each lane ends up with two channels), then as whole numbers over all patches the block draws of one picture (KEEP), and only then go to the card's memory: the 100,000 separate additions a picture were what everybody waited for.
static const float KE=-1.44269504f;
// a picture of SZ x SZ places, K groups of 8 outputs in PT equal parts; RY x RX patches a region, WD (8 or 4) places wide and 16/WD*MR high: a tile is 16/WD rows MR apart; WN warps share a patch, NB groups of outputs each; GT tiles take turns with the same weights. HALF: the last run has only 8 inputs
template<int SZ_,int K_,int PT_,int RY_,int RX_,int MR_,int WN_,int NB_,int GT_,int GR_,bool STAY_,bool KEEP_,bool HALF_=false,int WD_=8> struct Even{
  static const int SZ=SZ_,K=K_,PT=PT_,RY=RY_,RX=RX_,MR=MR_,WN=WN_,NB=NB_,GT=GT_,GR=GR_,WD=WD_,PH=16/WD*MR; static const bool STAY=STAY_,KEEP=KEEP_,HALF=HALF_,FULL=RY*PH==SZ,SPLIT=WN>1&&NB%2;
  static const int TY=RY*PH,TX=RX*WD,BW=TX+2,NP=(TY+2)*BW,NA=NP*32,WM=RY*RX,WS=WM*WN,TH=WS*32,NK=WN*NB,NW=9*NK*256,NX=SZ/TX,NY=SZ/TY,RG=NX*NY,PC=FULL?TY*BW:NP,JR=(2*PC+TH-1)/TH,JH=(PC+TH-1)/TH,J=HALF?(GR-1)*JR+JH:GR*JR,JW=STAY?0:(9*NK*16*GR+TH-1)/TH,ACC=(KEEP?PT:0)*TH*40;
  static_assert(SZ%TX==0&&SZ%TY==0&&MR%GT==0&&NK*PT==K&&TH<=1024&&JR<=9,"plan"); };
template<class T,int ACT,bool BEND,bool RES,bool ADD,class G>
__global__ void __launch_bounds__(G::TH,1) even(Job l,Norm o,const uint4*__restrict__ X,const uint4*__restrict__ Rs,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,uint4*__restrict__ U,I8*__restrict__ P,int*over){
  static const int SZ=G::SZ,K=G::K,PT=G::PT,MR=G::MR,WN=G::WN,NB=G::NB,GT=G::GT,GR=G::GR,TY=G::TY,TX=G::TX,BW=G::BW,NP=G::NP,NA=G::NA,WM=G::WM,TH=G::TH,NK=G::NK,NW=G::NW,RG=G::RG,NX=G::NX,PC=G::PC,JR=G::JR,JH=G::JH,J=G::J,JW=G::JW,RX=G::RX,WD=G::WD,PH=G::PH,HS=WD==8?MR:2*MR,NP2=(NB+1)/2,FR=G::HALF?G::GR-1:G::GR,GP=NB>4?8:NB>2?4:NB; static const bool STAY=G::STAY,HALF=G::HALF,FULL=G::FULL,KEEP=G::KEEP;
  SHM; const int t=TH&(TH-1)?threadIdx.x:threadIdx.x&(TH-1),w=t/32,i=t%32,hf=t&1,b_=blockIdx.x,it0=b_*l.per+min(b_,l.rem),it1=it0+l.per+(b_<l.rem),RD=l.CI/GR;
  const U4 A0=sh_at(shm),W0=2*GR*NA; float4*const ab=(float4*)(shm+l.tab); int ns=0; (void)ns; T_(0) SPAN_(0)
  const int pt=w/WN,wn=w%WN,c0=wn*NB; const U4 lane=A0+((U4)(i>>4)*NP+(U4)(i%16/WD)*(MR*BW)+(U4)(i%WD))*16+((U4)(pt/RX*PH)*BW+(U4)(pt%RX)*WD)*16;
  struct Raw{ uint4 x,r; }; Raw n[J]; U4 mask=0,next=0;                         // raw numbers of the round after the next; bit j of the mask: place j of this thread lies in the picture (from bit JR on: those of the run with only 8 inputs)
  struct Rnd{ int it,r; };
  auto on=[&](Rnd q){ if(++q.r==RD){ q.r=0; ++q.it; } return q; };
  auto run0=[&](const Rnd&q){ if(STAY) return q.r*GR; const int part=q.it%PT,rg=q.it/PT%RG; int r=q.r+(rg*3+part)%RD; if(r>=RD) r-=RD; return r*GR; };                      // where the round's inputs begin: every region starts somewhere else, so that not all units want the same weights at once
  const int f2=FULL?BW:0;                                                      // the frame's first and last row are zeros for good when a region is as high as the picture
  auto spot=[&](U4 at_)->uint4&{ return *(uint4*)(shm+at_); }; const uint4 zero=make_uint4(0,0,0,0);
  struct From{ const uint4*x,*r; int y0,x0; bool is; }; From fa; fa.is=false; fa.x=fa.r=nullptr; fa.y0=fa.x0=0;       // where the round to be asked for lies
  auto from=[&](const Rnd&q){ fa.is=q.it<it1; if(!fa.is) return; const int q_=q.it/PT,s=q_/RG,rg=q_%RG,c=2*run0(q); fa.x=X+at(l.x,s,c); if(RES) fa.r=Rs+at(l.r,s,c); fa.y0=rg/NX*TY; fa.x0=rg%NX*TX; };                       // (c is even: the halves of a run lie side by side)
  struct To{ int g,y0,x0,s; bool first; U4 at_; }; To tb;                      // the round to be bent: its first run, its region, where to lay it
  auto to=[&](const Rnd&q,U4 b){ const int q_=q.it/PT,rg=q_%RG; tb.g=run0(q); tb.s=q_/RG; tb.y0=rg/NX*TY; tb.x0=rg%NX*TX; tb.first=q.it%PT==0; tb.at_=(b&1)*(U4)(GR*NA); };
  // one piece: 8 numbers of one place. Bend those of round tb, lay them down, ask for those of round fa
  auto piece=[&](int k,int j,bool half,bool old){ const int m=half?FR*JR+j:k*JR+j,bit=half?JR+j:j,c=half?t+j*TH:(t>>1)+j*(TH/2),h=half?0:hf; Raw&v=n[m];
    if(old){ uint4 z=v.x; if(!(mask>>bit&1)) z=zero; else if(BEND&&!(SKIP&1)){ const float4*const q0=ab+(2*(tb.g+k)+h)*4; U4*const p=(U4*)&z,*const p2=(U4*)&v.r;
        if(ACT==1){ float y[8],d[8]; FOR(e,4){ const float4 q=q0[e]; y[2*e]=__fmaf_rn(q.x,lo<T>(p[e]),q.y); y[2*e+1]=__fmaf_rn(q.z,hi<T>(p[e]),q.w); } FOR(e,8) d[e]=over1(__fmaf_rn(KE,two(y[e]),KE)); FOR(e,4) p[e]=pack<T>(y[2*e]*d[2*e],y[2*e+1]*d[2*e+1]); }          // the scales already hold -1/ln 2: e^-y is 2^y' and the answer y'/(-1/ln 2 (1+2^y'))
        else FOR(e,4){ const float4 q=q0[e]; float g0=__fmaf_rn(q.x,lo<T>(p[e]),q.y),g1=__fmaf_rn(q.z,hi<T>(p[e]),q.w); if(RES) g0+=lo<T>(p2[e]),g1+=hi<T>(p2[e]); p[e]=pack<T>(bend<ACT>(g0),bend<ACT>(g1)); } }
      if(c<PC) spot(tb.at_+(U4)k*NA+(U4)(h*NP+c+f2)*16)=z;
      if(RES&&tb.first){ const int cf=c+f2,yy=cf/BW,xx=cf-yy*BW; if(yy>=1&&yy<=TY&&xx>=1&&xx<=TX) U[at(l.u,tb.s,2*(tb.g+k)+h)+(size_t)(((U4)(tb.y0+yy-1)*SZ+(U4)(tb.x0+xx-1))*l.u.place)]=z; } }
    if(fa.is){ const int cf=c+f2,yy=cf/BW,xx=cf-yy*BW,y=fa.y0+yy-1,x=fa.x0+xx-1; if(cf<PC+f2&&(FULL||(unsigned)y<(unsigned)SZ)&&(unsigned)x<(unsigned)SZ){ next|=1u<<bit; const U4 pp=(U4)y*SZ+(U4)x; v.x=fa.x[(size_t)((U4)k*l.x.block+(U4)h+pp*l.x.place)]; if(RES) v.r=fa.r[(size_t)((U4)k*l.r.block+(U4)h+pp*l.r.place)]; } } };
  auto pieces=[&](bool old){ next=0; FOR(k,FR) FOR(j,JR) piece(k,j,false,old); if(HALF) FOR(j,JH) piece(FR,j,true,old); mask=next; };
  auto askw=[&](const Rnd&q,U4 b){ if(!STAY&&q.it<it1){ const uint4*const w0=V+((size_t)run0(q)*9*K+(q.it%PT)*NK)*16; const U4 d0=A0+W0+(b&1)*(U4)(GR*NW); FOR(j,JW){ const int c=t+j*TH,d=c/(NK*16),e=c-d*(NK*16); if(c<9*NK*16*GR) ask16(d0+(U4)c*16,w0+(size_t)(d*K*16+e)); } asked(); } };
  auto table=[&](int s){ for(int c=t;c<l.C;c+=TH){ float r,m; finish(Px+((size_t)s*o.G+c/(l.C/o.G))*3,o.N,o.cv,o.cm,o.eps,r,m); const float q=r*o.g[c],k=ACT==1?KE:1.f; ((float2*)ab)[c]=make_float2(k*q,k*__fmaf_rn(q,-m,o.b[c])); } };
  // what is to be added at this warp's places
  uint2 raw[ADD?MR:1][2][NP2];
  auto place=[&](int rg){ return (U4)(rg/NX*TY+pt/RX*PH+i/4/WD*MR)*SZ+(U4)(rg%NX*TX+pt%RX*WD+i/4%WD); };
  auto adds=[&](int it){ if(ADD&&it<it1){ const int q_=it/PT,cc=it%PT*NK+c0; const char*const p0=(const char*)(S+(size_t)(at(l.s,q_/RG,cc)+place(q_%RG)*l.s.place)); const U4 down=SZ*l.s.place*16; FOR(j,NP2){ const bool two=2*j+1<NB; const char*const pj=p0+(size_t)((U4)j*l.s.block*16)+(i%4)*(two?8:4); FOR(k,MR) FOR(h,2){ const char*const p=pj+(size_t)((U4)(k+h*HS)*down); if(two) raw[k][h][j]=*(const uint2*)p; else raw[k][h][j].x=*(const U4*)p; } } } };
  // ---- the averages: whole numbers of all patches of one picture. Every lane has a slot of 40 bytes for each part: sums of its two channels, upper and lower halves of the squares'
  U8*const acc=(U8*)(shm+l.tab+l.C*8); 
  auto slot=[&](int part,int th)->U8*{ return acc+(size_t)(part*TH+th)*4; }; auto low=[&](int part,int th)->U4*{ return (U4*)(acc+(size_t)PT*TH*4)+(part*TH+th)*2; };
  auto channel=[&](int part,int wn_,int i_,int v){ const int n_=i_>>2>>(GP==8?0:GP==4?1:GP==2?2:3),g_=part*NK+wn_*NB+n_,a=i_%4; return K%2&&g_==K-1?g_*8+a*2+v:g_/2*16+a*4+g_%2*2+v; };
  auto hand=[&](int s,int c,U8 a0,U8 q0,U8 q1){ U8*const d=(U8*)(P+((size_t)s*l.Gb+(((U4)c*l.gi)>>16))*3); atomicAdd(d,a0); atomicAdd(d+1,q0); atomicAdd(d+2,q1); };
  auto own=[&](int i_){ const int n_=i_>>2>>(GP==8?0:GP==4?1:GP==2?2:3); return n_<NB&&!((i_>>2)&(8/GP-1)); };
  auto wipe=[&](){ FOR(p,PT){ U8*const d=slot(p,t); d[0]=d[1]=d[2]=d[3]=0; U4*const e=low(p,t); e[0]=e[1]=0; } };
  auto flush=[&](int s){ if(!KEEP) return; __syncthreads(); if(w<WN&&own(i)) FOR(p,PT) FOR(v,2){ U8 a0=0,q0=0,q1=0; FOR(k,WM){ const int th=t+k*WN*32; a0+=slot(p,th)[v]; q1+=slot(p,th)[2+v]; q0+=low(p,th)[v]; } hand(s,channel(p,wn,i,v),a0,q0,q1); } __syncthreads(); wipe(); };
  if(KEEP) wipe();
  // ---- the first round
  Rnd cur={it0,0},nx=on(cur),nn=on(nx); FOR(m,J){ n[m].x=zero; if(RES) n[m].r=zero; } from(cur); pieces(false); askw(cur,0); adds(it0);
  if(STAY){ const int n_=l.CI*NW/16,o_=(int)((U4)b_*(U4)n_/108u)&~7; for(int c=t;c<n_;c+=TH){ int d=c+o_; if(d>=n_) d-=n_; ask16(A0+W0+(U4)d*16,V+d); } asked(); }
  if(HALF) FOR(b,2) for(int c=t;c<NP;c+=TH) spot((U4)((b*GR+GR-1)*NA+(NP+c)*16))=zero; if(FULL) FOR(b,4*GR) for(int c=t;c<2*BW;c+=TH) spot((U4)(b*NP+(c<BW?c:NP-2*BW+c))*16)=zero;   // what no piece ever writes
  int s_=it0/PT/RG; if(BEND){ table(s_); __syncthreads(); } to(cur,0); from(nx); pieces(true); arrived(); __syncthreads();
  float C[MR][NB][4]; U4 u=0;
  for(;;){ const int part=cur.it%PT,q_=cur.it/PT,s=q_/RG,rg=q_%RG,cc=part*NK+c0; const bool go=nx.it<it1; T_(1)
    if(!cur.r){ APART(); if(ADD) FOR(k,MR) FOR(j,NP2) FOR(h,2){ C[k][2*j][2*h]=lo<T>(raw[k][h][j].x); C[k][2*j][2*h+1]=hi<T>(raw[k][h][j].x); if(2*j+1<NB){ const int j1=2*j+1<NB?2*j+1:0; C[k][j1][2*h]=lo<T>(raw[k][h][j].y); C[k][j1][2*h+1]=hi<T>(raw[k][h][j].y); } } else FOR(k,MR) FOR(n_,NB) FOR(v,4) C[k][n_][v]=0.f; }
    askw(nx,u+1); if(go){ if(BEND&&nx.it/PT/RG!=s_){ s_=nx.it/PT/RG; table(s_); __syncthreads(); } to(nx,u+1); from(nn); next=0; }
    // ---- multiply, and between the matrix instructions bend the next round
    { U4 a[MR][4],b[NP2][4]; const int g0=run0(cur); U4 A=(u&1)*(U4)(GR*NA)+lane,Wt=A0+W0+(STAY?(U4)g0*NW:(u&1)*(U4)(GR*NW))+(U4)c0*256+(U4)i*16; auto rows=[&](U4*r,U4 A,int p,int e){ grid4(r,A+(U4)((p+1)*BW+e)*16); }; auto wts=[&](U4*r,U4 Wt,int d,int j){ const U4 f=Wt+(U4)(d*NK+2*j)*256; if(2*j+1<NB) grid4(r,f); else grid2(r,f); };
      FOR(k,MR) rows(a[k],A,k-1,0); FOR(j,NP2) wts(b[j],Wt,0,j);
      auto run=[&](int g,bool half){ const bool more=g+1<GR; const U4 A2=A+NA,W2=Wt+NW;
        FOR(e,3) FOR(y,3){ const int ph=2*e; const bool last=e==2&&y==2;
          if(!(SKIP&4)) FOR(q,MR/GT) FOR(j,NP2){ FOR(z,GT){ const int k=q*GT+z,v=(k+y+ph)%MR; mma<T>(C[k][2*j],a[v],b[j]); if(2*j+1<NB) mma<T>(C[k][2*j+1<NB?2*j+1:2*j],a[v],b[j]+2);
                if(j==NP2-1){ if(y<2){ if(k==0) rows(a[v],A,MR-1+y,e); } else if(e<2) rows(a[v],A,k-1,e+1); else if(more) rows(a[v],A2,v-1,0); } }
              if(q==MR/GT-1){ if(!last) wts(b[j],Wt,y<2?y*3+3+e:e+1,j); else if(more) wts(b[j],W2,0,j); } }
          FOR(j,(half?JH:JR)) if((j*9+4)/(half?JH:JR)==e*3+y) if(go) piece(g,j,half,true); }
        A=A2; Wt=W2; };
      FOR(g,FR) run(g,false); if(HALF) run(FR,true); }
    if(go) mask=next; T_(2)
    // ---- the answers: round once, write, average
    if(cur.r==RD-1&&!(SKIP&8)){ adds(cur.it+1); const U4 pl=place(rg); float m[GP][4]; FOR(z,GP) FOR(v,4) m[z][v]=0.f;
      auto leave=[&](auto last_){ static const bool LAST=decltype(last_)::v; static const U4 LAY=(U4)SZ*SZ*(LAST?K:(K+1)/2*2),PLA=LAST?K:2,BLK=LAST?2:2u*SZ*SZ; char*const o0=(char*)(Y+(U4)s*LAY+(U4)(cc/2)*BLK+pl*PLA)+(i%4)*8;
        if(G::SPLIT) FOR(n_,NB){ const int g_=cc+n_; char*const p0=(char*)(Y+(U4)s*LAY+(U4)(g_/2)*BLK+pl*PLA)+(i%4)*8+(g_&1)*4;          // groups one by one: this warp's first may be the second of a pair
          FOR(h,2) FOR(k,MR){ const float*f=C[k][n_]+2*h; const U4 d=pack<T>(f[0],f[1]); const float f0=lo<T>(d),f1=hi<T>(d); m[n_][0]+=f0; m[n_][1]+=f1; m[n_][2]=__fmaf_rn(f0,f0,m[n_][2]); m[n_][3]=__fmaf_rn(f1,f1,m[n_][3]); *(U4*)(p0+(size_t)((k+h*HS)*SZ*PLA)*16)=d; } }
        else FOR(j,NP2){ const bool two=2*j+1<NB; const int j1=two?2*j+1:2*j;
          FOR(h,2) FOR(k,MR){ U4 d[2]={0,0}; FOR(z,two?2:1){ const int n_=z?j1:2*j; const float*f=C[k][n_]+2*h; d[z]=pack<T>(f[0],f[1]); const float f0=lo<T>(d[z]),f1=hi<T>(d[z]); m[n_][0]+=f0; m[n_][1]+=f1; m[n_][2]=__fmaf_rn(f0,f0,m[n_][2]); m[n_][3]=__fmaf_rn(f1,f1,m[n_][3]); }
            char*const p=o0+(size_t)((k+h*HS)*SZ*PLA+j*BLK)*16; if(two) *(uint2*)p=make_uint2(d[0],d[1]); else ((U4*)(o0-(i%4)*4+(size_t)((k+h*HS)*SZ*PLA+j*BLK)*16))[0]=d[0]; } } };
      if(l.ylast) leave(Int<1>()); else leave(Int<0>());
      // eight rows of lanes hold partial sums of all groups: each exchange halves the groups a lane still looks after
      auto exch=[&](auto e_){ static const int e=decltype(e_)::v,bit=16>>e,half=(GP>>e)/2,HF_=half?half:1; const bool up=i&bit; FOR(z,HF_) FOR(v,4){ if(half){ const float stay=up?m[(z+half)%GP][v]:m[z][v],away=up?m[z][v]:m[(z+half)%GP][v]; m[z][v]=stay+__shfl_xor_sync(0xffffffffu,away,bit); } else m[z][v]+=__shfl_xor_sync(0xffffffffu,m[z][v],bit); } };
      exch(Int<0>()); exch(Int<1>()); exch(Int<2>());
      if(own(i)){ if(!(m[0][2]<1073741824.f)||!(m[0][3]<1073741824.f)) atomicAdd(over+s,1); U8*const d=slot(part,t); U4*const e=low(part,t);
        FOR(v,2){ const U8 a0=(U8)__float2ll_rn(m[0][v]*UP),q0=(U8)__float2ll_rn(m[0][2+v]*4294967296.f); if(KEEP){ const U4 o_=e[v],n_=o_+(U4)q0; e[v]=n_; d[2+v]+=(q0>>32)+(n_<o_); d[v]+=a0; } else hand(s,channel(part,wn,i,v),a0,q0&0xffffffffull,q0>>32); } }
      if(cur.it+1>=it1||(cur.it+1)/PT/RG!=s) flush(s); }
    T_(3) if(!go) break; if(!STAY) arrived(); __syncthreads(); cur=nx; nx=nn; nn=on(nn); ++u; } SPAN_(1) }
// ---- handle, called as flowx in flow.cu (kd = 1, D = 1). -1: not a layer this step can do. With neither stream nor X: 6, the way the weights have to lie: [16 inputs][neighbour][16 outputs][two groups: outputs 0,1,4,5,8,9,12,13 and 2,3,6,7,10,11,14,15][half][output][8 inputs]; a last single group of 8 outputs in its own order
struct Args{ ST q; int B; Job l; Norm o; const void*X,*R,*V,*S; const I8*Px; void*Y,*U; I8*P; int*over; };
template<class T,int ACT,bool BEND,bool RES,bool ADD,class G> static int go(const Args&a){ Job l=a.l; const int items=a.B*G::RG*G::PT,nb=min(units(),items); l.per=items/nb; l.rem=items%nb; const size_t n=(size_t)G::Q*G::NA+(size_t)(G::STAY?l.CI:G::Q)*G::NW; l.tab=(int)n; const size_t all=n+32+768+2*(size_t)l.C*8; if(all>163840) return -2; if(!a.q&&!a.X) return 6;
  return launch(flat<T,ACT,BEND,RES,ADD,G>,nb,G::TH,all,a.q,l,a.o,(const uint4*)a.X,(const uint4*)a.R,a.Px,(const uint4*)a.V,(const uint4*)a.S,(uint4*)a.Y,(uint4*)a.U,a.P,a.over); }
template<class T,int ACT,bool BEND,bool RES,bool ADD,class G> static int all(const Args&a){ Job l=a.l; const int items=a.B*G::RG*G::PT,nb=min(units(),items); l.per=items/nb; l.rem=items%nb; if(l.CI%G::GR||(l.C%16!=0)!=G::HALF) return -1; const size_t n=(size_t)2*G::GR*G::NA+(size_t)(G::STAY?l.CI:2*G::GR)*G::NW; l.tab=(int)n; const size_t bytes=n+(size_t)l.C*8+G::ACC; if(bytes>163840) return -2; if(!a.q&&!a.X) return 6;
  return launch(even<T,ACT,BEND,RES,ADD,G>,nb,G::TH,bytes,a.q,l,a.o,(const uint4*)a.X,(const uint4*)a.R,a.Px,(const uint4*)a.V,(const uint4*)a.S,(uint4*)a.Y,(uint4*)a.U,a.P,a.over); }
#ifndef SHAPES
#define SHAPES 255
#endif
#ifdef EMU                                                                     // smaller pictures of the same kind
#define S384 64
#define S192 64
#define S96 32
#define S48 32
#define MR256 4
#else
#define S384 384
#define S192 192
#define S96 96
#define S48 48
#define MR256 6
#endif
// ---- the forms. Four feed, four multiply: SZ,K,PT, RY,RX,MR, WN,NB,GT, STAY,Q
#ifndef P24
#define P24 Plan<S384,3,1, 2,2,8, 1,3,4, true,4>
#define P32 Plan<S384,4,1, 2,2,8, 1,4,4, true,4>
#define P48 Plan<S192,6,1, 2,2,8, 1,6,4, true,4>
#define P64 Plan<S192,8,1, 2,2,4, 1,8,4, true,4>
#define P64S Plan<S192,8,1, 2,2,4, 1,8,4, false,4>
#define P96 Plan<S96,12,3, 2,2,8, 1,4,4, false,4>
#define P128 Plan<S96,16,3, 2,2,8, 1,6,GT128, false,4>
#define P256 Plan<S48,32,3, 1,2,8, 2,6,4, false,4>
#define P320 Plan<24,40,4, 4,1,3, 1,10,3, false,4>
#endif
// all eight the same: SZ,K,PT, RY,RX,MR, WN,NB,GT, GR,STAY,KEEP,HALF,WD
#ifndef E24
#define E24 Even<S384,3,1, 4,2,4, 1,3,4, 2,true,true,true>
#endif
#ifndef E32
#define E32 Even<S384,4,1, 4,2,4, 1,4,4, 2,true,true>
#endif
#ifndef E48
#define E48 Even<S192,6,1, 4,2,4, 1,6,4, 1,true,true>
#endif
#ifndef E64
#define E64 Even<S192,8,1, 4,2,4, 1,8,4, 1,true,true>
#endif
#ifndef E64R
#define E64R E64
#endif
#ifndef E64S
#define E64S Even<S192,8,1, 4,2,4, 1,8,4, 1,false,true>
#endif
#ifndef E96
#define E96 Even<S96,12,2, 4,2,4, 1,6,4, 1,false,true>
#endif
#ifndef E128
#define E128 Even<S96,16,2, 2,2,8, 2,4,4, 1,false,true>
#endif
#ifndef E128R                                                                   // with what goes past: fewer registers
#define E128R Even<S96,16,2, 4,2,4, 1,8,4, 1,false,true>
#endif
#ifndef E256
#define E256 Even<S48,32,4, 2,2,MR256, 2,4,2, 1,false,true>
#endif
#ifndef E320
#define E320 Even<24,40,4, 4,1,3, 2,5,3, 2,false,false>
#endif
#ifndef E12
#define E12 Even<12,40,10, 1,3,3, 4,1,3, 4,false,false,false,4>
#endif
// kinds: bit 0 unbent, 1 SiLU, 2 SiLU and an addition, 3 LeakyReLU, 4 LeakyReLU with what goes past. ONLY: the kinds in this library; EVEN: those that go the even way
#ifndef ONLY
#define ONLY 31
#endif
#ifndef EVEN
#define EVEN 31
#endif
template<int CO> constexpr int kinds(){ return ONLY&(CO==24||CO==48||CO==96?6:CO==256?31:25); }
template<class T,int ACT,bool BEND,bool RES,bool ADD> static int shape(const Args&a,int CO,int W){ static const int KIND=ACT==0?0:ACT==1?(ADD?2:1):(RES?4:3); (void)KIND;
#define FORM(co,sz,PL,EV) if constexpr(kinds<co>()>>KIND&1) if(CO==co&&W==sz){ if constexpr(EVEN>>KIND&1) return all<T,ACT,BEND,RES,ADD,EV>(a); else return go<T,ACT,BEND,RES,ADD,PL>(a); }
#if SHAPES&1
  FORM(24,S384,P24,E24)
#endif
#if SHAPES&2
  FORM(32,S384,P32,E32)
#endif
#if SHAPES&4
  FORM(48,S192,P48,E48)
#endif
#if SHAPES&8
  if constexpr(KIND==4){ FORM(64,S192,P64,E64R) } else if(a.l.C<=64){ FORM(64,S192,P64,E64) } else if constexpr(KIND==0){ FORM(64,S192,P64S,E64S) }
#endif
#if SHAPES&16
  FORM(96,S96,P96,E96)
#endif
#if SHAPES&32
  if constexpr(KIND==4){ FORM(128,S96,P128,E128R) } else{ FORM(128,S96,P128,E128) }
#endif
#if SHAPES&64
  FORM(256,S48,P256,E256)
#endif
#if SHAPES&128
  FORM(320,24,P320,E320)
  if constexpr((kinds<320>()>>KIND&1)&&(EVEN>>KIND&1)) if(CO==320&&W==12) return all<T,ACT,BEND,RES,ADD,E12>(a);
#endif
  return -1; }
template<class T> static int pick(const Args&a,int act,bool bent,bool res,bool add,int CO,int W){
  if(!bent) return res||add?-1:shape<T,0,false,false,false>(a,CO,W);
  if(act==1) return res?-1:add?shape<T,1,true,false,true>(a,CO,W):shape<T,1,true,false,false>(a,CO,W);
  if(act==2) return add?-1:res?shape<T,2,true,true,false>(a,CO,W):shape<T,2,true,false,false>(a,CO,W); return -1; }
#ifndef NAME
#define NAME flowx
#endif
extern "C" int NAME(ST q,int half,int act,int way,int B,int H,int W,int D,int C,int CO,int kd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const void*R,const I8*Px,const void*V,const void*S,void*Y,void*U,I8*P,int*over){ if(!half||kd!=1||D!=1||H!=W||way>>13||C%8||CO%8||Gb<1||CO%Gb||(Ga>0&&C%Ga)||act<0||act>2) return -1; Args a; a.q=q; a.B=B; a.X=X; a.R=R; a.V=V; a.S=S; a.Px=Px; a.Y=Y; a.U=U; a.P=P; a.over=over; Job&l=a.l; l.C=C; l.CI=(C+15)/16; l.Gb=Gb; l.per=l.rem=l.tab=0; l.ylast=!(way>>12&1); l.gi=(65536u+CO/Gb-1)/(CO/Gb);                                                     // gi: a channel times this, 16 bits down, is its group (right for all channels here)
 
  a.o.G=Ga; a.o.N=(I8)H*W*(Ga>0?C/Ga:1); const double n=(double)a.o.N; a.o.cv=(float)(1./4294967296./n/n); a.o.cm=(float)(1./65536./n); a.o.eps=eps; a.o.g=g; a.o.b=b; a.o.cb=0;
  const U4 hw=(U4)H*W; auto lay=[&](int bit,int c){ Lay y; const U4 blocks=(c+15)/16; const bool last=!(way>>bit&1); y.place=last?c/8:2; y.block=last?2:2*hw; y.layer=last?hw*(c/8):hw*blocks*2; return y; }; l.x=lay(8,C); l.r=lay(9,C); l.u=lay(10,C); l.s=lay(11,CO);
  const bool ask=!q&&!X,bent=ask?act!=0:Px!=nullptr; return pick<HF>(a,act,bent,R!=nullptr,S!=nullptr,CO,W); }
