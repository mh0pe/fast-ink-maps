// the A100's instructions for the stand-in, with every access to shared memory checked. Needs base.h (EMU) and the author's ampere.h, whose assembler functions mk80.py replaces by these
#pragma once
#include <map>
#include <string>
#include <vector>
#include <functional>
static std::map<std::string,long> s8_err; static void s8_say(const std::string&s){ ++s8_err[s]; }
extern "C" int st_report(char*out,int n){ std::string s; for(auto&e:s8_err) s+=std::to_string(e.second)+" x "+e.first+"\n"; s8_err.clear(); snprintf(out,n,"%s",s.c_str()); return (int)s.size(); }
// a word (4 bytes) of shared memory: who wrote it last and at which count of his own, who read it since, whose copy into it is under way. What a thread may rely on is worked out with a clock for every pair of threads: a barrier, a meeting of a warp or a named bell hands on what those who came to it knew
struct Word8{ int wt,we,pend; std::vector<std::pair<short,int>> r,a; };          // a: who has added to it with an atomic since it was written
static Word8 s8_w[(1<<18)/4]; static size_t s8_bytes=0; static const int M8=640; static int s8_ck[M8],s8_vc[M8][M8];
static bool s8_sees(int t,int u,int e){ return t==u||s8_vc[t][u]>=e; }
struct Meet8{ int round=-1; std::vector<int> v,f; }; static int s8_fen[M8][M8]; static bool s8_wrote[M8]; static Meet8 s8_all[2],s8_wrp[M8/32][2],s8_bv[16][2]; static int s8_rall[M8],s8_rwrp[M8];
static void s8_give(Meet8&m,int round){ const int t=emu::cur,n=emu::nth; if(m.round!=round){ m.round=round; m.v.assign(n,-1); m.f.assign(n,-1); } for(int u=0;u<n;++u) m.v[u]=std::max(m.v[u],s8_vc[t][u]),m.f[u]=std::max(m.f[u],s8_fen[t][u]); m.v[t]=std::max(m.v[t],s8_ck[t]); ++s8_ck[t]; }
static void s8_take(const Meet8&m,int round){ const int t=emu::cur,n=emu::nth; if(m.round!=round){ s8_say("(the stand-in itself: a meeting has moved on)"); return; } for(int u=0;u<n;++u) s8_vc[t][u]=std::max(s8_vc[t][u],m.v[u]),s8_fen[t][u]=std::max(s8_fen[t][u],m.f[u]); }
 static long s8_ops[emu::MAXT]; static int s8_kind[emu::MAXT];
struct Copy8{ U4 to; int n; const void*from; }; static std::vector<Copy8> s8_open[emu::MAXT]; static std::vector<std::vector<Copy8>> s8_asked[emu::MAXT];
static std::string s8_who(int a,int b){ return a/32==b/32?" (another lane of the same warp)":" (another warp)"; }
static void s8_room(U4 at,int n,int al,const char*w){ if((size_t)at+n>s8_bytes) s8_say(std::string("outside the block's shared memory: ")+w); if(at%al) s8_say(std::string("address not a multiple of its size: ")+w); }
static void s8_rd(U4 at,int n,const char*w){ s8_room(at,n,n<16?n:16,w); const int t=emu::cur; for(U4 q=at/4;q<(at+n+3)/4;++q){ Word8&k=s8_w[q]; if(k.pend) s8_say(std::string("reads where a copy is still under way: ")+w); else if(k.wt<0) s8_say(std::string("reads what nobody wrote in this block: ")+w); else if(!s8_sees(t,k.wt,k.we)) s8_say(std::string("reads what nothing says has been written yet")+s8_who(k.wt,t)+": "+w);
  for(auto&x:k.a) if(!s8_sees(t,x.first,x.second)){ s8_say(std::string("reads a sum others may still be adding to: ")+w); break; }
  bool in=false; for(auto&r:k.r) if(r.first==t){ r.second=s8_ck[t]; in=true; break; } if(!in) k.r.push_back({(short)t,s8_ck[t]}); } }
static void s8_hit(Word8&k,int t,const char*w){ if(k.pend) s8_say(std::string("writes where a copy is still under way: ")+w); if(k.wt>=0&&!s8_sees(t,k.wt,k.we)) s8_say(std::string("two threads write the same word and nothing says who comes first")+s8_who(k.wt,t)+": "+w); for(auto&r:k.r) if(!s8_sees(t,r.first,r.second)){ s8_say(std::string("writes over what another thread may still be reading: ")+w); break; } for(auto&r:k.a) if(!s8_sees(t,r.first,r.second)){ s8_say(std::string("writes over a sum others may still be adding to: ")+w); break; } }
static void s8_wr(U4 at,int n,const char*w){ s8_room(at,n,n<16?n:16,w); const int t=emu::cur; for(U4 q=at/4;q<(at+n+3)/4;++q){ Word8&k=s8_w[q]; s8_hit(k,t,w); k.wt=t; k.we=s8_ck[t]; k.pend=0; k.r.clear(); k.a.clear(); } s8_wrote[t]=true; }
// an addition no other can come between (atom.shared): in any order among each other, but not beside plain reads and writes
static U4 sh_add(U4 at,U4 v){ s8_room(at,4,4,"atom.shared.add"); const int t=emu::cur; Word8&k=s8_w[at/4]; if(k.pend) s8_say("adds where a copy is still under way"); if(k.wt<0) s8_say("adds to what nobody wrote in this block"); else if(!s8_sees(t,k.wt,k.we)) s8_say(std::string("adds to what nothing says has been written yet")+s8_who(k.wt,t)); for(auto&r:k.r) if(!s8_sees(t,r.first,r.second)){ s8_say("adds to what another thread may still be reading"); break; } bool in=false; for(auto&r:k.a) if(r.first==t){ r.second=s8_ck[t]; in=true; break; } if(!in) k.a.push_back({(short)t,s8_ck[t]}); s8_wrote[t]=true; U4 o; memcpy(&o,emu_shm+at,4); const U4 n=o+v; memcpy(emu_shm+at,&n,4); return o; }
// copies in groups. They reach shared memory when they are waited for (as late as the card may), and nobody may touch their place meanwhile
static void s8_ask(U4 to,const void*from,int n){ s8_room(to,n,n,"cp.async to"); if((uint64_t)from%n) s8_say("address not a multiple of its size: cp.async from"); const int t=emu::cur; for(U4 q=to/4;q<(to+n)/4;++q){ Word8&k=s8_w[q]; s8_hit(k,t,"cp.async"); k.pend=1+t; } s8_open[t].push_back({to,n,from}); }
static void s8_come(int t,const Copy8&c){ memcpy(emu_shm+c.to,c.from,c.n); for(U4 q=c.to/4;q<(c.to+c.n)/4;++q){ Word8&k=s8_w[q]; k.pend=0; k.wt=t; k.we=s8_ck[t]; k.r.clear(); k.a.clear(); } }
static void s8_left(){ for(int t=0;t<emu::MAXT;++t){ bool any=s8_open[t].size()>0; for(auto&g:s8_asked[t]) any|=g.size()>0; if(any) s8_say("a thread ends while copies into shared memory are under way"); s8_open[t].clear(); s8_asked[t].clear(); } }
static std::map<U4,std::vector<int>> s8_told;
static int s8_came[16],s8_round[16],s8_want[16]; static std::vector<int> s8_who_[16];
static void s8_begin(){ s8_left(); for(auto&k:s8_w) { k.wt=k.we=-1; k.pend=0; k.r.clear(); k.a.clear(); } memset(s8_ck,0,sizeof s8_ck); memset(s8_vc,-1,sizeof s8_vc); memset(s8_fen,-1,sizeof s8_fen); memset(s8_wrote,0,sizeof s8_wrote); s8_told.clear(); memset(s8_rall,0,sizeof s8_rall); memset(s8_rwrp,0,sizeof s8_rwrp); for(auto&m:s8_all) m.round=-1; for(auto&a:s8_wrp) for(auto&m:a) m.round=-1; for(auto&a:s8_bv) for(auto&m:a) m.round=-1; for(int k=0;k<16;++k) s8_came[k]=s8_round[k]=0,s8_who_[k].clear(); memset(s8_ops,0,sizeof s8_ops); memset(s8_kind,0,sizeof s8_kind); memset(emu_shm,0x7f,sizeof emu_shm); }
static struct S80{ S80(){ emu::begin=s8_begin; } } s80_;
static void s8_sync(int site){ const int t=emu::cur,k=s8_rall[t]++; s8_give(s8_all[k&1],k); emu_sync(site); s8_take(s8_all[k&1],k); }
#undef __syncthreads
#define __syncthreads() s8_sync(__LINE__*64+__COUNTER__%64)
static int my_units=3; extern "C" void set_units(int n){ my_units=n; } static int units(){ return my_units; } static int fail_(){ return 0; }
template<class...P,class...A> static int launch(void(*f)(P...),int nb,int th,size_t bytes,ST q,A...a){ if(bytes>163840||th>1024){ fprintf(stderr,"emu: %zu bytes, %d threads\n",bytes,th); return -9; } if(nb<1) return 0; s8_bytes=bytes; emu::go(nb,th,f)(a...); s8_left(); return 0; }
static U4 where(const volatile void*p){ return (U4)((const char*)p-emu_shm); }
// what all 32 lanes of a warp do together: every lane counts, and where they meet the counts and the kinds must agree
static void s8_together(int kind){ const int t=emu::cur,w=t/32*32; ++s8_ops[t]; s8_kind[t]=kind; emu::yield(2); if(t%32==0) for(int k=0;k<32;++k) if(w+k>=emu::nth||emu::co[w+k].done||s8_ops[w+k]!=s8_ops[t]||s8_kind[w+k]!=kind){ s8_say("an instruction that needs all 32 lanes is reached by some of them only (on the card this hangs)"); break; } }
template<class T> struct IsHF{ static const bool v=false; }; template<> struct IsHF<HF>{ static const bool v=true; };
template<class T> static void mma(float*d,const U4*a,const U4*b){ s8_together(1); emu_mma<IsHF<T>::v>(d,a,b); }
template<class T> static void mma0(float*d,const U4*a,const U4*b){ for(int k=0;k<4;++k) d[k]=0; s8_together(2); emu_mma<IsHF<T>::v>(d,a,b); }
template<class T> static void mma_from(float*d,const float*c,const U4*a,const U4*b){ for(int k=0;k<4;++k) d[k]=c[k]; s8_together(7); emu_mma<IsHF<T>::v>(d,a,b); }
template<class T> static void mmaf(float*d,const U4*a,const U4*b,const float*c){ mma_from<T>(d,c,a,b); }
static void __syncwarp(){ const int t=emu::cur,w=t/32,k=s8_rwrp[t]++; s8_give(s8_wrp[w][k&1],k); s8_together(8); s8_take(s8_wrp[w][k&1],k); emu::yield(2); }
// named bells: bar.arrive (announces and goes on) and bar.sync (waits till n threads have come). Nobody may come twice in a round
static int s8_bell(int id,int n,int kind){ s8_together(kind); const int t=emu::cur,k=s8_round[id&15]; if(id<1||id>15) s8_say("a bell's number is not 1 to 15"); id&=15; if(n%32||n>emu::nth||n<=0) s8_say("a bell for an odd number of threads"); if(s8_came[id]&&s8_want[id]!=n) s8_say("a bell is used with two different numbers of threads"); s8_want[id]=n; for(int u:s8_who_[id]) if(u==t){ s8_say("a warp comes twice to a bell before the others have come (unpredictable on the card)"); break; }
  s8_who_[id].push_back(t); s8_give(s8_bv[id][k&1],k); if(++s8_came[id]==n){ s8_came[id]=0; s8_who_[id].clear(); ++s8_round[id]; emu::news=true; } emu::yield(2); return k; }
static void bell_ring(int id,int n){ s8_bell(id,n,9); }
static void bell_wait(int id,int n){ const int k=s8_bell(id,n,10); while(s8_round[id]==k) emu::yield(5); s8_take(s8_bv[id][k&1],k); }
static void settled(){}
// counters in shared memory (volatile). A fence (membar.cta) says that everything the thread has written can be seen; who then changes a counter hands on what he knows to be fenced, and the reads of his warp (they are over: a matrix instruction has used what they brought); who sees the counter knows it
static void __threadfence_block(){ const int t=emu::cur; for(int u=0;u<emu::nth;++u) s8_fen[t][u]=std::max(s8_fen[t][u],s8_vc[t][u]); s8_fen[t][t]=s8_ck[t]; ++s8_ck[t]; s8_wrote[t]=false; }
static void tell(U4 a,U4 v){ const int t=emu::cur; auto&m=s8_told[a]; if(m.empty()) m.assign(emu::nth,-1); for(int u=0;u<emu::nth;++u) m[u]=std::max(m[u],s8_fen[t][u]); for(int k=t/32*32;k<t/32*32+32&&k<emu::nth;++k) if(!s8_wrote[k]){ m[k]=std::max(m[k],s8_ck[k]); ++s8_ck[k]; } memcpy(emu_shm+a,&v,4); emu::news=true; }
static U4 look(U4 a){ const int t=emu::cur; auto q=s8_told.find(a); if(q==s8_told.end()) s8_say("looks at a counter nobody has set"); else for(int u=0;u<emu::nth;++u) s8_vc[t][u]=std::max(s8_vc[t][u],q->second[u]); U4 v; memcpy(&v,emu_shm+a,4); return v; }
static void look4(U4 a,U4*v){ for(int k=0;k<4;++k) v[k]=look(a+4*k); }
static void feeders(){ bell_wait(1,128); }
static U4 sh_at(const volatile void*p){ return (U4)((const char*)p-emu_shm); }
static void put2(void*p,U4 a,U4 b){ if((size_t)p%8) s8_say("st.global.v2 at an address that is no multiple of 8"); ((U4*)p)[0]=a; ((U4*)p)[1]=b; } static void put1(void*p,U4 a){ if((size_t)p%4) s8_say("st.global at an address that is no multiple of 4"); *(U4*)p=a; }
static void get2(const void*p,U4*r){ if((size_t)p%8) s8_say("ld.global.v2 at an address that is no multiple of 8"); r[0]=((const U4*)p)[0]; r[1]=((const U4*)p)[1]; }
template<int N> static void together(){ bell_wait(1,N); }
template<class T> static U4 pair(float a,float b){ return pack<T>(a,b); }
static void add96(U4&a,U4&b,U4&c,U8 z){ const unsigned __int128 v=(((unsigned __int128)c<<64)|((U8)b<<32)|a)+z; a=(U4)v; b=(U4)(v>>32); c=(U4)(v>>64); }
template<class T> static U4 max2(U4 a,U4 b){ return pack<T>(fmaxf(lo<T>(a),lo<T>(b)),fmaxf(hi<T>(a),hi<T>(b))); }
// 32-bit floats of which the matrix unit takes the first 11 digits (tf32): x as a matrix instruction leaves its answers (rows r and r+8, numbers 2g and 2g+1), b: answer r, numbers 2g and 2g+1 (PTX, figures 75, 78 and 80, with the eight inner numbers in another order on both sides)
static void s8_mmat(float*d,const float*x,const float*b){ const int t=emu::cur,w=t/32*32,l=t%32; for(int k=0;k<4;++k) emu::lanebuf[t][k]=__float_as_uint(x[k])&0xffffe000u; for(int k=0;k<2;++k) emu::lanebuf[t][4+k]=__float_as_uint(b[k])&0xffffe000u; s8_together(12); for(int f=0;f<4;++f){ const int r=l/4,h=f>>1,c=l%4*2+(f&1); double s=d[f]; for(int k=0;k<8;++k) s+=(double)__uint_as_float(emu::lanebuf[w+r*4+k/2][h*2+k%2])*__uint_as_float(emu::lanebuf[w+c*4+k/2][4+k%2]); d[f]=(float)s; } emu::yield(2); }
static void mma_t(float*d,const float*x,const float*b){ s8_mmat(d,x,b); } static void mma_t_from(float*d,const float*c,const float*x,const float*b){ for(int k=0;k<4;++k) d[k]=c[k]; s8_mmat(d,x,b); }
static bool any_lane(bool b);
static void grid4(U4*r,U4 at){ const int t=emu::cur,w=t/32*32,l=t%32; if(at%16) s8_say("ldmatrix at an address that is no multiple of 16"); s8_rd(at&~15u,16,"ldmatrix"); memcpy(emu::lanebuf[t],emu_shm+(at&~15u),16); s8_together(3); for(int j=0;j<4;++j) r[j]=emu::lanebuf[w+8*j+l/4][l%4]; emu::yield(2); }
// every grid turned: lane 8j+c names 8 numbers that are column c of grid j (one for every row)
static void grid4t(U4*r,U4 at){ const int t=emu::cur,w=t/32*32,l=t%32; if(at%16) s8_say("ldmatrix at an address that is no multiple of 16"); s8_rd(at&~15u,16,"ldmatrix"); memcpy(emu::lanebuf[t],emu_shm+(at&~15u),16); s8_together(13); for(int j=0;j<4;++j){ const int row=l/4,c=l%4*2; auto get=[&](int c_)->U4{ const U4 v=emu::lanebuf[w+8*j+c_][row/2]; return row&1?v>>16:v&0xffff; }; r[j]=get(c)|get(c+1)<<16; } emu::yield(2); }
static float from_lane(float x,int k){ const int t=emu::cur,w=t/32*32; memcpy(&emu::lanebuf[t][0],&x,4); s8_together(14); float r; memcpy(&r,&emu::lanebuf[w+(k&31)][0],4); emu::yield(2); return r; }
static void grid2(U4*r,U4 at){ const int t=emu::cur,w=t/32*32,l=t%32; if(l<16){ if(at%16) s8_say("ldmatrix at an address that is no multiple of 16"); s8_rd(at&~15u,16,"ldmatrix"); memcpy(emu::lanebuf[t],emu_shm+(at&~15u),16); } s8_together(11); for(int j=0;j<2;++j) r[j]=emu::lanebuf[w+8*j+l/4][l%4]; emu::yield(2); }
static void ask16(U4 to,const uint4*from){ s8_ask(to,from,16); } static void ask4(U4 to,const U4*from){ s8_ask(to,from,4); } static void ask8(U4 to,const void*from){ s8_ask(to,from,8); }
static void asked(){ s8_asked[emu::cur].push_back(s8_open[emu::cur]); s8_open[emu::cur].clear(); }
static void s8_here(int n){ const int t=emu::cur; auto&q=s8_asked[t]; while((int)q.size()>n){ for(auto&c:q.front()) s8_come(t,c); q.erase(q.begin()); } }
template<int N> static void here(){ s8_here(N); }
static void arrived(){ s8_here(0); } static void arrived1(){ s8_here(1); }
static void sh_put(U4 at,uint4 v){ s8_wr(at,16,"st.shared 16"); memcpy(emu_shm+at,&v,16); } static uint4 sh_get(U4 at){ s8_rd(at,16,"ld.shared 16"); uint4 v; memcpy(&v,emu_shm+at,16); return v; }
static void sh_put(U4 at,const U4*v){ sh_put(at,make_uint4(v[0],v[1],v[2],v[3])); } static void sh_get(U4 at,U4*v){ const uint4 q=sh_get(at); v[0]=q.x; v[1]=q.y; v[2]=q.z; v[3]=q.w; }
static void sh_put(U4 at,int off,uint4 v){ sh_put(at+off,v); } static uint4 sh_get(U4 at,int off){ return sh_get(at+off); }
static U4 sh_4(U4 at){ s8_rd(at,4,"ld.shared 4"); U4 v; memcpy(&v,emu_shm+at,4); return v; } static void put_4(U4 at,U4 v){ s8_wr(at,4,"st.shared 4"); memcpy(emu_shm+at,&v,4); }
static uint2 sh_8(U4 at){ s8_rd(at,8,"ld.shared 8"); uint2 v; memcpy(&v,emu_shm+at,8); return v; } static void put_8(U4 at,uint2 v){ s8_wr(at,8,"st.shared 8"); memcpy(emu_shm+at,&v,8); }
static void put_8(U4 at,float a,float b){ put_8(at,uint2{__float_as_uint(a),__float_as_uint(b)}); } static float root(float x){ return sqrtf(x); }
static void sh_put2(U4 at,U4 a,U4 b){ put_8(at,uint2{a,b}); } static void sh_get2(U4 at,U4&a,U4&b){ const uint2 v=sh_8(at); a=v.x; b=v.y; }
static float two_(float x){ return exp2f(x); } static float over_(float x){ return 1.f/x; }
static U4 pick_(U4 a,U4 b,U4 how){ const uint64_t z=(uint64_t)b<<32|a; U4 r=0; for(int k=0;k<4;++k) r|=(U4)(z>>((how>>(4*k)&7)*8)&255)<<(8*k); return r; }
static U4 fresh(U4 x){ return x; }
static float s8_shfl(float v,int k){ const int t=emu::cur; memcpy(&emu::lanebuf[t][0],&v,4); s8_together(4); float r; memcpy(&r,&emu::lanebuf[t^k][0],4); emu::yield(2); return r; }
static U4 s8_shfl(U4 v,int k){ const int t=emu::cur; emu::lanebuf[t][0]=v; s8_together(4); const U4 r=emu::lanebuf[t^k][0]; emu::yield(2); return r; }
#define __shfl_xor_sync(mask,v,k) s8_shfl(v,k)
static int __any_sync(U4,int p){ const int t=emu::cur,w=t/32*32; emu::lanebuf[t][0]=p!=0; s8_together(5); int r=0; for(int k=0;k<32;++k) r|=emu::lanebuf[w+k][0]; emu::yield(2); return r; }
static void s8_warp(){ s8_together(6); }
static bool any_lane(bool b){ return __any_sync(0xffffffffu,b)!=0; }
static uint2 sh_2(U4 at){ return sh_8(at); }
#ifndef EMU_LL
static long long __float2ll_rn(float x){ if(x!=x) return 0; if(x>=9223372036854775808.f) return 0x7fffffffffffffffll; if(x<-9223372036854775808.f) return (long long)0x8000000000000000ull; return (long long)rint((double)x); }
#endif
static unsigned __float2uint_rn(float x){ if(!(x>0)) return 0; if(x>=4294967296.f) return 4294967295u; return (unsigned)rint((double)x); }
template<class T> static U4 slope2(U4 y); template<> U4 slope2<HF>(U4 y){ const float s=lo<HF>(0x211F); const U4 z=pack<HF>(lo<HF>(y)*s,hi<HF>(y)*s); return pack<HF>(fmaxf(lo<HF>(y),lo<HF>(z)),fmaxf(hi<HF>(y),hi<HF>(z))); }
template<> U4 slope2<BF>(U4 y){ const float a=lo<BF>(y),b=hi<BF>(y); return pack<BF>(fmaxf(a,a*lo<BF>(0x3C24)),fmaxf(b,b*lo<BF>(0x3C24))); }
// pointers into shared memory whose reads and writes are noted
static bool s8_in(const volatile void*p){ return (const char*)p>=emu_shm&&(const char*)p<emu_shm+sizeof emu_shm; }
template<class T> struct Ref{ T*p; typedef typename std::remove_const<T>::type V; operator V()const{ if(s8_in(p)) s8_rd(where(p),sizeof(T),"through a pointer"); return *p; } const Ref&operator=(const V&v)const{ if(s8_in(p)) s8_wr(where(p),sizeof(T),"through a pointer"); *(V*)p=v; return *this; } const Ref&operator=(const Ref&o)const{ const V v=o; return *this=v; } template<class Q> const Ref&operator+=(const Q&v)const{ V x=*this; x+=v; return *this=x; } };
template<class T> struct Shp{ T*p; Shp(const volatile void*q=0):p((T*)q){} template<class Q> Shp(const Shp<Q>&o):p((T*)o.p){} Ref<T> operator[](long i)const{ return {p+i}; } Ref<T> operator*()const{ return {p}; } Shp operator+(long i)const{ return Shp(p+i); } operator T*()const{ return p; } template<class Q> explicit operator Q*()const{ return (Q*)p; } };
template<class T> static T&wr(const Shp<T>&a,long i){ if(s8_in(a.p+i)) s8_wr(where(a.p+i),sizeof(T),"through a pointer"); return a.p[i]; } template<class T> static T&wr(T*a,long i){ return a[i]; }
#define SHM(name) char*const name=emu_shm;
