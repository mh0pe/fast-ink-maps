// The volume network's 3x3x3 layers with 96 channels (4 layers deep) and 256 (2 deep), for Blackwell cards. The same step and the same call as flowx in flow.cu: average and bend the numbers on the way in, multiply, add what is still to be added, round once, write, take the averages of the answer.
// One block a compute unit stays and goes from region to region (a tile or two of 16 lines x 8 places, all layers). Four kinds of threads work at the same time: loaders lay down 16 inputs of every place of the region and its neighbours, one brings the weights, one does nothing but start matrix instructions,
// and readers take the answers out of the unit's memory, add, round and write them straight from their registers. The unit's columns are used in turn, a set for each layer and tile, so the next region begins while the last one is read.
// One place's inputs are used for two or three layers of answers one after the other: the unit keeps them in its own buffer (collector), which saves reading them again.
#include "base.h"
#include "unit.h"
#ifdef EMU
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST,A...a){ if(bytes>sizeof emu_shm) abort(); emu::go(nb,th,f)(a...); return 0; }
static int units(){ return 3; }
static U8 emu_kept=~0ull; static int emu_kn=-1;                                   // the stand-in checks that the inputs used again are those of the instruction before
DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ emu_kept=a; unit(c,a,b,id,keep); }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ if(emu_kept!=a){ fprintf(stderr,"emu: other inputs than the ones kept\n"); abort(); } unit(c,a,b,id,keep); }
#define SHM(n) char*const n=emu_shm;
#else
static int fail_(){ return (int)cudaGetLastError(); }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes)!=cudaSuccess) return fail_(); f<<<nb,th,bytes,q>>>(a...); return fail_(); }
static int units(){ static int n=0; if(!n){ cudaDeviceProp p; int d=0; cudaGetDevice(&d); cudaGetDeviceProperties(&p,d); n=p.multiProcessorCount; } return n; }
DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::fill [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::use [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
#define SHM(n) extern __shared__ __align__(128) char n[];
#endif
// for measuring: where each kind of threads spends its time (one thread of each warp counts)
#ifdef CLOCKS
#define CLOCK(n) U4 tick_[n]={}; U4 last_=clock();
#define TICK(i) { const U4 n_=clock(); tick_[i]+=n_-last_; last_=n_; }
#define TELL(role) for(int i_=0;i_<8;++i_) atomicAdd(((unsigned long long*)over)+64+role*8+i_,(unsigned long long)tick_[i_]);
#else
#define CLOCK(n)
#define TICK(i)
#define TELL(role)
#endif
// how an array lies: `last`: a place's channels side by side; otherwise in blocks of 16 channels, each a whole picture. In pieces of 16 bytes: a layer, a place, a block; `m` layers side by side in a picture, `side` pieces each
struct Lay{ U4 layer,place,block; bool last; int m; U4 side; };
DEV U4 layers(const Lay&a,int z){ return (U4)(z/a.m)*a.layer+(U4)(z%a.m)*a.side; }
struct Deep{ int H,W,B,C,CI,parts,Gb,rx,ry,items,skip; Lay x,s,y; U4 xs,ss,ys; };          // CI runs of 16 inputs; outputs in `parts` parts; ry x rx regions; xs, ss, ys: from one square to the next in X, S, Y, in pieces of 16 bytes
struct Spot{ int part,s,y0,x0; };
template<int V_> struct Int{ static const int v=V_; };
// totals: a sum in 64 bits (* 2^16) or a sum of squares in 96 (* 2^32)
struct One{ I8 m; U4 c,bad; };
#ifdef EMU
DEV I8 fix16(float u){ return (I8)llrintf(u*65536.f); }
DEV U8 fix32(float q){ return (U8)llrintf(q*4294967296.f); }
DEV void add96(U4&a,U4&b,U4&c,U8 z){ const unsigned __int128 v=(((unsigned __int128)c<<64)|((U8)b<<32)|a)+z; a=(U4)v; b=(U4)(v>>32); c=(U4)(v>>64); }
static float emu_give[1024][32];
template<int S_> DEV void fold_(float*v){ const int t=threadIdx.x; const bool up=t&S_; for(int k=0;k<S_;++k) emu_give[t][k]=up?v[k]:v[k+S_]; emu::yield(2); for(int k=0;k<S_;++k) v[k]=(up?v[k+S_]:v[k])+emu_give[t^S_][k]; emu::yield(2); }
DEV float from_other(float v,int s){ const int t=threadIdx.x; emu_give[t][0]=v; emu::yield(2); const float r=emu_give[t^s][0]; emu::yield(2); return r; }
#else
DEV I8 fix16(float u){ const float h=rintf(u); return ((I8)__float2int_rn(h)<<16)+__float2int_rn((u-h)*65536.f); }          // |u| below 2^31
DEV U8 fix32(float q){ const float h=floorf(q); return ((U8)__float2uint_rn(h)<<32)|__float2uint_rn((q-h)*4294967296.f); }     // 0 <= q < 2^32
DEV void add96(U4&a,U4&b,U4&c,U8 z){ asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, %4;\n\taddc.u32 %2, %2, 0;":"+r"(a),"+r"(b),"+r"(c):"r"((U4)z),"r"((U4)(z>>32))); }
template<int S_> DEV void fold_(float*v){ const bool up=threadIdx.x&S_;          // lanes with bit S_ keep the upper half of their numbers, the others the lower: afterwards half as many, each with two lanes' sum
  UNROLL
  for(int k=0;k<S_;++k){ const float give=up?v[k]:v[k+S_]; v[k]=(up?v[k+S_]:v[k])+__shfl_xor_sync(0xffffffffu,give,S_); } }
DEV float from_other(float v,int s){ return __shfl_xor_sync(0xffffffffu,v,s); }
#endif
template<int NV> DEV float fold(float*v){ if(NV>=32) fold_<16>(v); if(NV>=16) fold_<8>(v); if(NV>=8) fold_<4>(v); fold_<2>(v); fold_<1>(v); float r=v[0];           // NV numbers in every lane -> lane i holds the warp's sum of number i % NV
  UNROLL
  for(int s=NV;s<32;s*=2) r+=from_other(r,s);
  return r; }
static const size_t MOST=232448;                                                // bytes of shared memory a block can get
// N outputs of a part, Z layers (the whole depth), KX tiles side by side, SETS sets of columns in turn, PER channels a group of the answer's averages
template<int N,int Z,int KX> struct Plan{ static const int AW=8,LW=9,AT=AW*32,LT=LW*32,TH=AT+LT+64,BN=3,BW=8*KX+2,BOX=BW*18,NP=Z*BOX,NA=NP*32,NB=9*N*32,SL=KX*Z; static const size_t FIX=(size_t)BN*NA+3*(size_t)NB; };
template<class T,int ACT,bool ADD,int N,int Z,int KX,int SETS,int PER> __global__ void __launch_bounds__(Plan<N,Z,KX>::TH,1) deep(Deep l,Norm o,const uint4*__restrict__ X,const I8*__restrict__ Px,const uint4*__restrict__ V,const uint4*__restrict__ S,uint4*__restrict__ Y,I8*__restrict__ P,int*over){
  SHM(shm) typedef Plan<N,Z,KX> G; static const int AW=G::AW,LW=G::LW,AT=G::AT,LT=G::LT,BN=G::BN,BW=G::BW,BOX=G::BOX,NP=G::NP,NA=G::NA,NB=G::NB,SL=G::SL,TX=8*KX;
  const int t=threadIdx.x,w=t/32,i0=(int)((I8)blockIdx.x*l.items/gridDim.x),i1=(int)((I8)(blockIdx.x+1)*l.items/gridDim.x);
  char*const B=shm+BN*NA; I8*const sc=(I8*)(B+3*NB); U8*const full=(U8*)(sc+AT*2),*const empty=full+BN,*const got=empty+BN,*const used=got+3,*const done=used+3,*const freed=done+SETS; U4*const tmp=(U4*)(full+30); float2*const sh=(float2*)(full+32),*const ab=sh+64;
#ifdef CLOCKS
  const int skip=l.skip;
#else
  static const int skip=0;
#endif
  auto spot=[&](int i){ Spot p; p.x0=i%l.rx*TX; i/=l.rx; p.y0=i%l.ry*16; i/=l.ry; p.s=i%l.B; p.part=i/l.B; return p; };
  auto next=[&](Spot&p){ if((p.x0+=TX)<l.W) return; p.x0=0; if((p.y0+=16)<l.H) return; p.y0=0; if(++p.s<l.B) return; p.s=0; ++p.part; };
  CLOCK(8)
  if(w==AW+LW){ tm_take(tmp,512); tm_permit(); if(elect()){ for(int k=0;k<BN;++k) bar_new(full+k,LW),bar_new(empty+k); for(int k=0;k<3;++k) bar_new(got+k),bar_new(used+k); for(int k=0;k<SETS;++k) bar_new(done+k),bar_new(freed+k,AW); } }
  __syncthreads();
  if(w<AW){                                                                     // ---- readers: 4 warps see the 128 places, two teams share the channels. What will be added is asked for two sets ahead
    static const int CH=N/2,NC=CH/16,NG=CH/PER,NV=2*NG,PF=NC<=3?2:1; const int g=w/4,row=w%4*32+t%32,idx=t%NV; const U4 yx=(U4)(row/8*l.W+row%8),cb=*tmp+g*CH+((U4)(w%4*32)<<16); U4 r[PF][NC*8],yo[SL],so[SL]; float u[NV]; One a={0,0,0};
    auto off=[&](const Lay&a_,int q){ return layers(a_,q%Z)+(yx+(U4)(q/Z*8))*a_.place+(U4)(g*NC)*a_.block; };
    auto base=[&](const Lay&a_,U4 sq,const Spot&p){ return (U4)p.s*sq+(U4)(p.y0*l.W+p.x0)*a_.place+(U4)(p.part*(N/16))*a_.block; };
    UNROLL
    for(int q=0;q<SL;++q) yo[q]=off(l.y,q),so[q]=ADD?off(l.s,q):0;
    auto ask=[&](int q,U4 b){
      UNROLL
      for(int n=0;n<NC;++n) get32(r[q%PF]+n*8,S+b+so[q]+n*l.s.block); };
    Spot p=spot(i0),nx=p; next(nx); U4 yb=base(l.y,l.ys,p),sb=ADD?base(l.s,l.ss,p):0; if(ADD&&i0<i1&&!(skip&2))
      UNROLL
      for(int q=0;q<PF;++q) ask(q,sb);
    UNROLL
    for(int k=0;k<NV;++k) u[k]=0;
    int st=0; U4 ph=0;
    for(int it=i0;it<i1;++it){ const bool more=it+1<i1; const U4 sn=ADD&&more?base(l.s,l.ss,nx):0;
      UNROLL
      for(int q=0;q<SL;++q){ U4*const v=r[q%PF]; TICK(0) bar_wait(done+st,ph); unit_seen(); TICK(1) if(!(skip&2)){ const U4 c=cb+st*N;
          UNROLL
          for(int n=0;n<NC;++n){ float f[16]; tm_read<16>(f,c+n*16); tm_ready(); if(ADD)
              UNROLL
              for(int k=0;k<8;++k){ const U4 z=v[n*8+k]; f[2*k]+=lo<T>(z); f[2*k+1]+=hi<T>(z); }
            UNROLL
            for(int k=0;k<8;++k) v[n*8+k]=pack<T>(f[2*k],f[2*k+1]); } }
        unit_free(); warp_meet(); if(t%32==0) bar_arrive(freed+st); if(++st==SETS){ st=0; ph^=1; } TICK(2) if(skip&2) continue;
        UNROLL
        for(int n=0;n<NC;++n) put32(Y+yb+yo[q]+n*l.y.block,v+n*8);
        TICK(3)
        UNROLL
        for(int c=0;c<CH;++c){ const U4 z=v[c/2]; const float e=c&1?hi<T>(z):lo<T>(z); u[c/PER]+=e; u[NG+c/PER]=__fmaf_rn(e,e,u[NG+c/PER]); }
        if(ADD){ if(q+PF<SL) ask((q+PF)%SL,sb); else if(more) ask((q+PF)%SL,sn); } TICK(4) }
      if(skip&2) continue;
      { const float z=fold<NV>(u); if(t%32<NV){ if(idx<NG) a.m+=fix16(z); else{ U4 x=(U4)a.m,y=(U4)((U8)a.m>>32); add96(x,y,a.c,fix32(z)); a.m=(I8)(((U8)y<<32)|x); a.bad|=!(z<1073741824.f); } }          // a region's sum is rounded once; squares of 2^30 and more (or none): this square is counted
        UNROLL
        for(int k=0;k<NV;++k) u[k]=0; }
      if(!more||nx.s!=p.s||nx.part!=p.part){                                     // the next region belongs to another square: hand in the totals of the team's 4 warps
        meet(2,AT); sc[t*2]=a.m; sc[t*2+1]=a.c; meet(2,AT); if(w%4==0&&t<g*128+NV){ I8 s=0; U8 q0=0,q1=0; for(int e=0;e<4;++e){ const int f=((g*4+e)*32+t%32)*2; const I8 m=sc[f]; s+=m; q0+=(U4)m; q1+=((U8)sc[f+1]<<32)|((U8)m>>32); }
          I8*const d=P+((size_t)p.s*l.Gb+p.part*(l.Gb/l.parts)+g*NG+idx%NG)*3; if(idx<NG) atomicAdd((U8*)d,(U8)s); else{ atomicAdd((U8*)d+1,q0); atomicAdd((U8*)d+2,q1); } }
        if(a.bad) atomicAdd(over+p.s,1); a={0,0,0}; meet(2,AT); }
      TICK(5) p=nx; next(nx); yb=base(l.y,l.ys,p); sb=sn; }
    if(t%32==0){ TELL(1) } }
  else if(w<AW+LW){ const int tl=t-AT,h=tl&1;                                   // ---- loaders: 16 inputs of every place of the region and its neighbours, averaged and bent; zeros outside the picture. A thread does 8 of the 16 inputs of KL places; what it needs for the next 16 is asked for as soon as these are laid down
    static const int ST=LT/2,KL=(NP+ST-1)/ST; const U4 to=fixed_at(shm)+(h*NP+(tl>>1))*16,abf=fixed_at(ab)+h*64; int loc[KL]; U4 there=0,up=0,down=0,left=0,right=0; uint4 v[KL];
    UNROLL
    for(int k=0;k<KL;++k){ const int i=(tl>>1)+k*ST,p=i%BOX,ly=p/BW-1,lx=p%BW-1; loc[k]=(int)layers(l.x,i/BOX)+(ly*l.W+lx)*(int)l.x.place; there|=(U4)(i<NP)<<k; up|=(U4)(ly<0)<<k; down|=(U4)(ly>=16)<<k; left|=(U4)(lx<0)<<k; right|=(U4)(lx>=TX)<<k; }
    auto look=[&](const Spot&p,U4&b,U4&in){ b=(U4)p.s*l.xs+(U4)(p.y0*l.W+p.x0)*l.x.place+h; in=skip&1?0:there; if(p.y0==0) in&=~up; if(p.x0==0) in&=~left; if(p.y0+16>=l.H) in&=~down; if(p.x0+TX>=l.W) in&=~right; };
    auto ask=[&](U4 b,U4 in,int c){ b+=c*l.x.block;
      UNROLL
      for(int k=0;k<KL;++k) if(in>>k&1) v[k]=X[b+loc[k]]; };
    if(!Px){ for(int c=tl;c<l.C;c+=LT) ab[c]=make_float2(1,0); meet(1,LT); }
    Spot p=spot(i0),nx=p; next(nx); U4 b=0,in=0,nb=0,ni=0,ph=1; int sq=-1,bf=0,n=0; if(i0<i1){ look(p,b,in); ask(b,in,0); }
    for(int it=i0;it<i1;++it){ const bool more=it+1<i1; if(more) look(nx,nb,ni);
      if(Px&&p.s!=sq){ meet(1,LT); for(int g=tl;g<o.G;g+=LT){ float q,m; finish(Px+((size_t)p.s*o.G+g)*3,o.N,o.cv,o.cm,o.eps,q,m); sh[g]=make_float2(q,m); } meet(1,LT);
        for(int c=tl;c<l.C;c+=LT){ const float2 q=sh[c/(l.C/o.G)]; const float a=q.x*o.g[c]; ab[c]=make_float2(a,__fmaf_rn(a,-q.y,o.b[c])); } meet(1,LT); sq=p.s; }
      for(int c=0;c<l.CI;++c,++n){ float a[8],e[8]; TICK(0)
        UNROLL
        for(int k=0;k<4;++k){ const uint4 q=sh_get(abf+c*128,k*16); a[2*k]=__uint_as_float(q.x); e[2*k]=__uint_as_float(q.y); a[2*k+1]=__uint_as_float(q.z); e[2*k+1]=__uint_as_float(q.w); }
        const U4 A=to+bf*NA; TICK(1) if(n>=BN) bar_wait(empty+bf,ph); TICK(2)
        UNROLL
        for(int k=0;k<KL;++k){ const uint4 x=v[k]; const U4 x4[4]={x.x,x.y,x.z,x.w}; U4 d[4]; float f[8],s[8];
          UNROLL
          for(int i=0;i<4;++i) f[2*i]=__fmaf_rn(a[2*i],lo<T>(x4[i]),e[2*i]),f[2*i+1]=__fmaf_rn(a[2*i+1],hi<T>(x4[i]),e[2*i+1]);
          if(ACT==1){                                                            // all e^x first, then all divisions: so they overlap
            UNROLL
            for(int i=0;i<8;++i) s[i]=two(f[i]*-1.44269504f);
            UNROLL
            for(int i=0;i<8;++i) s[i]=over1(1.f+s[i]);
            UNROLL
            for(int i=0;i<8;++i) f[i]=f[i]*s[i]; }
          UNROLL
          for(int i=0;i<4;++i) d[i]=pack<T>(f[2*i],f[2*i+1]);
          if(in>>k&1) sh_put(A,k*ST*16,make_uint4(d[0],d[1],d[2],d[3])); else if(there>>k&1) sh_put(A,k*ST*16,make_uint4(0,0,0,0)); }
        TICK(3) to_unit(); warp_meet(); if(t%32==0) bar_arrive(full+bf); if(++bf==BN) bf=0,ph^=1;
        if(c+1<l.CI) ask(b,in,c+1); else if(more) ask(nb,ni,0); TICK(4) }
      p=nx; next(nx); b=nb; in=ni; }
    if(t%32==0){ TELL(0) } }
  else if(w==AW+LW){ if(elect()){                                               // ---- one thread starts the matrix instructions and does nothing else
      const U4 col=*tmp,id=order<T>(N); const U8 A00=matrix(shm,NP*16,BW*16),B0=matrix(B,N*16,128); int bf=0,cs=0,cu=0,left=(i1-i0)*l.CI; U4 fp=0,gp=0; U4 D[SL]; U8*dn[SL],*fr[SL]; int us[SL]; const bool mul=!(skip&4);
      auto room=[&](int q){ if(us[q]>0){ bar_wait(fr[q],(us[q]-1)&1); unit_seen(); } };                    // the columns of set q have been read
      // 16 inputs for the whole region: three pieces of weights (3 of the 9 neighbours each, for all three steps in depth)
      auto run=[&](auto m){ static const bool FIRST=decltype(m)::v&1,LAST=decltype(m)::v&2; const U8 A0=A00+(U8)(bf*(NA/16)); int nf=bf+1; U4 np=fp; if(nf==BN) nf=0,np^=1; --left;
        UNROLL
        for(int p=0;p<3;++p){ const U8 Bp=B0+(U8)(p*(NB/16));
          UNROLL
          for(int k=0;k<KX;++k)
            UNROLL
            for(int zi=0;zi<Z;++zi){
              if(k==KX-1&&zi==Z-1){ if(p<2){ if(!(skip&8)) bar_wait(got+p+1,gp); } else if(left>0){ if(!(skip&8)) bar_wait(got,gp^1); bar_wait(full+nf,np); } }          // what comes next is waited for while there is still work in the queue
              if(FIRST&&p==0){ if(zi==0) room(k*Z); if(zi+1<Z) room(k*Z+zi+1); }
              UNROLL
              for(int q=0;q<3;++q){ const int e=p*3+q; const U8 at=A0+(U8)(k*8+zi*BOX+e/3*BW+e%3); bool some=false;
                UNROLL
                for(int kd=2;kd>=0;--kd){ const int out=zi+1-kd; if(out>=0&&out<Z){ const U8 b=Bp+(U8)((q*3+kd)*2*N); const bool keep=!(FIRST&&e==0&&zi==(out>0?out-1:0)); if(mul){ if(some) unit_again(D[k*Z+out],at,b,id,keep); else unit_first(D[k*Z+out],at,b,id,keep); } some=true; } } }
              if(LAST&&p==2){ if(zi>0) bar_after(dn[k*Z+zi-1]); if(zi==Z-1) bar_after(dn[k*Z+Z-1]); } }
          bar_after(used+p); }
        bar_after(empty+bf); bf=nf; fp=np; gp^=1; };
      if(left>0){ bar_wait(full,0); if(!(skip&8)) bar_wait(got,0); }
      for(int it=i0;it<i1;++it){
        UNROLL
        for(int q=0;q<SL;++q){ const int v=cs+q,s=v>=SETS?v-SETS:v; us[q]=cu+(v>=SETS); D[q]=col+s*N; dn[q]=done+s; fr[q]=freed+s; }
        TICK(0) run(Int<1>()); TICK(1) for(int c=1;c+1<l.CI;++c) run(Int<0>()); TICK(2) run(Int<2>()); TICK(3)
        cs+=SL; if(cs>=SETS) cs-=SETS,++cu; }
      { const int all=(i1-i0)*SL; for(int k=max(all-SETS,0);k<all;++k) bar_wait(freed+k%SETS,(k/SETS)&1); } TICK(4) TELL(2) }
    warp_meet(); tm_give(*tmp,512); }
  else if(elect()&&!(skip&8)){ Spot p=spot(i0); int n=0;                        // ---- one thread brings the weights, a piece as soon as the unit is through with the one that lay there
    for(int it=i0;it<i1;++it){ const char*from=(const char*)V+(size_t)(p.part*l.CI*3)*NB; for(int c=0;c<l.CI;++c,++n)
        UNROLL
        for(int q=0;q<3;++q){ if(n>0) bar_wait(used+q,(n-1)&1); bring_expect(got+q,NB); bring(B+q*(size_t)NB,from,NB,got+q); from+=NB; }
      next(p); } } }
// ---- handle: as flowx in flow.cu. half: 0; act: 1 (SiLU); way: +16*skip; +256 X, +2048 S, +4096 Y lie in blocks of 16 channels; +8192 X, +16384 S: two layers side by side in a picture. -1: not a layer this step can do (then use flowx). V: weights as deep.py lays them
static int ce2(size_t a,size_t b){ return (int)((a+b-1)/b); }
template<class T,int ACT,bool ADD,int N,int Z,int KX,int SETS,int PER> static int deep_(ST q,Deep l,const Norm&o,const void*X,const I8*Px,const void*V,const void*S,void*Y,I8*P,int*over){ typedef Plan<N,Z,KX> G; static_assert(SETS*N<=512&&SETS>=G::SL&&N/2%PER==0,"unit"); const int CO=N*l.parts; if(l.H%16||l.W%(8*KX)||CO%l.Gb||CO/l.Gb!=PER||Z%l.x.m||Z%l.s.m) return -1; if(!q&&!X) return 1;
  l.rx=l.W/(8*KX); l.ry=l.H/16; l.items=l.parts*l.B*l.ry*l.rx; l.xs=Z/l.x.m*l.x.layer; l.ss=Z/l.s.m*l.s.layer; l.ys=Z/l.y.m*l.y.layer; const size_t n=G::FIX+(G::AT*2+32+64+l.C)*8; if(n>MOST||o.G>64) return -1;
  return launch(deep<T,ACT,ADD,N,Z,KX,SETS,PER>,min(units(),l.items),G::TH,n,q,l,o,(const uint4*)X,Px,(const uint4*)V,(const uint4*)S,(uint4*)Y,P,over); }
extern "C" int deepx(ST q,int half,int act,int way,int B,int H,int W,int D,int C,int CO,int kd,int Ga,int Gb,float eps,const float*g,const float*b,const void*X,const void*R,const I8*Px,const void*V,const void*S,void*Y,void*U,I8*P,int*over){
  if(act!=1||kd!=3||R||C!=CO||C%16||Ga<1||C%Ga||Ga>64) return -1; Deep l; l.H=H; l.W=W; l.B=B; l.C=C; l.CI=C/16; l.Gb=Gb; l.skip=(way>>4)&15; Norm o; o.G=Ga; o.N=(I8)H*W*D*(C/Ga); const double n=(double)o.N; o.cv=(float)(1./4294967296./n/n); o.cm=(float)(1./65536./n); o.eps=eps; o.g=g; o.b=b; o.cb=0;
  const U4 hw=(U4)H*W; auto lay=[&](int bit){ Lay a; a.last=!(way>>bit&1); a.m=a.last&&((bit==8&&(way>>13&1))||(bit==11&&(way>>14&1)))?2:1; a.side=C/8; a.place=a.last?a.m*(C/8):2; a.block=a.last?2:2*hw; a.layer=a.last?hw*a.m*(C/8):hw*(C/16)*2; return a; }; l.x=lay(8); l.s=lay(11); l.y=lay(12);
#ifndef ONLY
#define ONLY 3
#endif
#if ONLY&1
  if(C==96&&D==4){ l.parts=1; return half?(S?deep_<HF,1,true,96,4,1,5,6>(q,l,o,X,Px,V,S,Y,P,over):deep_<HF,1,false,96,4,1,5,6>(q,l,o,X,Px,V,S,Y,P,over)):(S?deep_<BF,1,true,96,4,1,5,6>(q,l,o,X,Px,V,S,Y,P,over):deep_<BF,1,false,96,4,1,5,6>(q,l,o,X,Px,V,S,Y,P,over)); }
#endif
#if ONLY&2
  if(C==256&&D==2){ l.parts=2; return half?(S?deep_<HF,1,true,128,2,2,4,16>(q,l,o,X,Px,V,S,Y,P,over):deep_<HF,1,false,128,2,2,4,16>(q,l,o,X,Px,V,S,Y,P,over)):(S?deep_<BF,1,true,128,2,2,4,16>(q,l,o,X,Px,V,S,Y,P,over):deep_<BF,1,false,128,2,2,4,16>(q,l,o,X,Px,V,S,Y,P,over)); }
#endif
  return -1; }
