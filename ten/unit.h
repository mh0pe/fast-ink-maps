// The matrix unit of Blackwell cards (tcgen05): 128 places x N outputs x 16 inputs in one instruction, both matrices in shared memory, answers added up in the unit's own memory.
// How a matrix lies: 8 rows of 16 bytes (8 numbers) are one piece; pieces follow each other every `down` bytes along the rows, the second half of the 16 numbers lies `half` bytes further. Start and distances only need to be multiples of 16 bytes (PTX ISA 9.7.18.4.1),
// so one tile of a picture serves all nine neighbours of a 3x3 convolution: only the start moves.
#pragma once
#ifdef EMU
// what a warp knows to be finished: it learns it from a bell the unit rang, and hands it on by the bells it rings itself
struct Did{ long n; int c,w; }; static std::vector<Did> emu_did; static long emu_n=0,emu_knows[emu::MAXT/32+1]; static std::vector<std::pair<Bell*,long>> emu_said; static int emu_block=-1;
DEV U4 where(const void*p){ return (U4)((const char*)p-emu_shm); }
DEV void tm_take(U4*dst,int n){ if(n<32||n>512||(n&(n-1))){ fprintf(stderr,"emu: %d columns can't be taken: only 32, 64, 128, 256 or 512\n",n); abort(); } *dst=0; emu_did.clear(); } DEV void tm_permit(){} DEV void tm_give(U4,int){}
DEV long&emu_bell(Bell*b){ for(auto&x:emu_said) if(x.first==b) return x.second; emu_said.push_back({b,0}); return emu_said.back().second; }
DEV void emu_order(int c,int w){ const long k=emu_knows[emu::cur/32]; std::vector<Did> left; for(auto&x:emu_did) if(x.n>k){ left.push_back(x); if(c<x.c+x.w&&x.c<c+w&&(c!=x.c||w!=x.w)){ fprintf(stderr,"emu: columns %d+%d and %d+%d overlap, and nobody waited between them\n",x.c,x.w,c,w); abort(); } } emu_did=left; emu_did.push_back({++emu_n,c,w}); }
DEV void unit(U4 c,U8 a,U8 b,U4 id,bool keep){ emu_order((int)(c&0xffff),(int)((id>>17)&63)*8); emu_do([=]{ emu_unit(c,a,b,id,keep); }); }
DEV void bar_new(U8*b,int n=1){ *(Bell*)b={(uint32_t)n,(uint32_t)n,0,0,0}; if(emu_bells.size()>40) emu_bells.clear(); emu_bells.push_back((Bell*)b); emu::tell=emu_tell; } DEV void bar_after(U8*b){ const long n=emu_n; emu_do([=]{ long&s=emu_bell((Bell*)b); s=max(s,n); bell_arrive((Bell*)b); }); } DEV void bar_arrive(U8*b){ long&s=emu_bell((Bell*)b); s=max(s,emu_knows[emu::cur/32]); bell_arrive((Bell*)b); } DEV void bar_wait(U8*b,U4 phase){ const int t=emu::cur,w=t/32; for(;;){ emu::yield(2); if(t%32==0) emu_rang[w]=((Bell*)b)->phase!=(phase&1); emu::yield(2); if(emu_rang[w]){ emu_knows[w]=max(emu_knows[w],emu_bell((Bell*)b)); return; } emu::yield(5); } } DEV void to_unit(){} DEV void unit_seen(){} DEV void unit_free(){}
// reading or filling columns the unit may still be working on is a mistake too
DEV void emu_finished(int c,int w){ const long k=emu_knows[emu::cur/32]; for(auto&x:emu_did) if(x.n>k&&c<x.c+x.w&&x.c<c+w){ fprintf(stderr,"emu: columns %d+%d are used before the unit is known to be done with them\n",c,w); abort(); } }
template<int N> DEV void tm_read(float*f,U4 at){ const int r=(at>>16)+threadIdx.x%32,c=at&0xffff; emu_finished(c,N); if((int)(at>>21)!=(int)(threadIdx.x/32%4)){ fprintf(stderr,"emu: a warp reads rows it can't see\n"); abort(); } for(int i=0;i<N;++i) f[i]=emu_tm[r][c+i]; } DEV void tm_ready(){}
DEV void tm_zero(U4 at){ const int r=(at>>16)+threadIdx.x%32,c=at&0xffff; if((int)(at>>21)!=(int)(threadIdx.x/32%4)){ fprintf(stderr,"emu: a warp fills rows it can't see\n"); abort(); } emu_finished(c,16); for(int i=0;i<16;++i) emu_tm[r][c+i]=0; } DEV void tm_zero8(U4 at){ const int r=(at>>16)+threadIdx.x%32,c=at&0xffff; if((int)(at>>21)!=(int)(threadIdx.x/32%4)){ fprintf(stderr,"emu: a warp fills rows it can't see\n"); abort(); } emu_finished(c,8); for(int i=0;i<8;++i) emu_tm[r][c+i]=0; } DEV void tm_zeroed(){}
DEV bool elect(){ return threadIdx.x%32==0; }
DEV float other(float v,int h){ const int t=emu::cur; memcpy(&emu::lanebuf[t][0],&v,4); emu::yield(2); float r; memcpy(&r,&emu::lanebuf[t^h][0],4); emu::yield(2); return r; }
DEV U4 fixed_at(const void*p){ return where(p); } DEV void sh_put(U4 at,int off,uint4 v){ memcpy(emu_shm+at+off,&v,16); } DEV uint4 sh_get(U4 at,int off){ uint4 v; memcpy(&v,emu_shm+at+off,16); return v; }
DEV void bring16(void*to,const void*from){ emu_mine[emu::cur].push_back([=]{ memcpy(to,from,16); }); } DEV void brought(){ for(auto&g:emu_mine[emu::cur]) g(); emu_mine[emu::cur].clear(); }
// copies in groups: ask16 asks, asked() ends a group, here<n>(): all but the last n groups have arrived. In the ways where the unit works as late as possible they arrive at once, otherwise as late as possible
static std::vector<std::vector<std::function<void()>>> emu_asked[emu::MAXT]; static std::vector<std::function<void()>> emu_open[emu::MAXT];
DEV void ask16(U4 to,const uint4*from){ auto g=[=]{ memcpy(emu_shm+to,from,16); }; if(emu::lazy==1||emu::lazy==2) g(); else emu_open[emu::cur].push_back(g); }
DEV void asked(){ emu_asked[emu::cur].push_back(emu_open[emu::cur]); emu_open[emu::cur].clear(); }
template<int N> DEV void here(){ auto&q=emu_asked[emu::cur]; while((int)q.size()>N){ for(auto&g:q.front()) g(); q.erase(q.begin()); } }
DEV uint4 get16(const uint4*p){ return *p; } DEV void get32(U4*r,const uint4*p){ memcpy(r,p,32); } DEV void put32(uint4*p,const U4*r){ memcpy(p,r,32); }
DEV void put(void*to,const void*from,int n){ emu_mine[emu::cur].push_back([=]{ memcpy(to,from,n); }); } DEV void put_read(){ for(auto&g:emu_mine[emu::cur]) g(); emu_mine[emu::cur].clear(); } DEV void put_done(){ put_read(); }
DEV void bring_expect(U8*b,int n){ Bell*e=(Bell*)b; e->bytes+=n; bell_arrive(e); } DEV void bring(void*to,const void*from,int n,U8*b){ emu_do([=]{ memcpy(to,from,n); ((Bell*)b)->bytes-=n; bell_step((Bell*)b); },true); }
#else
DEV U4 where(const void*p){ return (U4)__cvta_generic_to_shared(p); }
DEV void tm_take(U4*dst,int cols){ asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"::"r"(where(dst)),"r"(cols):"memory"); }     // a whole warp; waits until there is room
DEV void tm_permit(){ asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"); }                 // lets the next block take its part
DEV void tm_give(U4 at,int cols){ asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"::"r"(at),"r"(cols)); }
DEV void unit(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }   // one thread starts it; keep: added to what is there
DEV void bar_new(U8*b,int n=1){ asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n\tfence.mbarrier_init.release.cluster;"::"r"(where(b)),"r"(n):"memory"); }                 // a bell: rings after n arrivals, then waits for the next n
DEV void bar_arrive(U8*b){ asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(where(b)):"memory"); }
DEV void warp_meet(){ __syncwarp(); }
DEV float other(float v,int h){ return __shfl_xor_sync(0xffffffffu,v,h); }                                      // the number of the lane whose place differs in bit h
DEV void meet(int k,int n){ asm volatile("barrier.cta.sync.aligned %0, %1;"::"r"(k),"r"(n):"memory"); }                  // n threads (whole warps) wait for each other at place k
DEV void bar_after(U8*b){ asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"::"r"(where(b)):"memory"); }           // rings when everything started so far is done
DEV void bar_wait(U8*b,U4 phase){ U4 ok; do{ asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 20000;\n\tselp.b32 %0, 1, 0, p;\n\t}":"=r"(ok):"r"(where(b)),"r"(phase):"memory"); }while(!ok); }
DEV void to_unit(){ asm volatile("fence.proxy.async.shared::cta;":::"memory"); }                                          // what this thread wrote to shared memory is there for the unit
DEV void unit_seen(){ asm volatile("tcgen05.fence::after_thread_sync;":::"memory"); }
DEV void unit_free(){ asm volatile("tcgen05.fence::before_thread_sync;":::"memory"); }
DEV void tm_ready(){ asm volatile("tcgen05.wait::ld.sync.aligned;":::"memory"); }
// zeros into 16 columns of the rows a warp sees; tm_zeroed(): they are there
DEV void tm_zero(U4 at){ asm volatile("{\n\t.reg .b32 z;\n\tmov.b32 z, 0;\n\ttcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {z,z,z,z,z,z,z,z,z,z,z,z,z,z,z,z};\n\t}"::"r"(at):"memory"); }
DEV void tm_zero8(U4 at){ asm volatile("{\n\t.reg .b32 z;\n\tmov.b32 z, 0;\n\ttcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {z,z,z,z,z,z,z,z};\n\t}"::"r"(at):"memory"); }
DEV void tm_zeroed(){ asm volatile("tcgen05.wait::st.sync.aligned;":::"memory"); }
template<int N> DEV void tm_read(float*f,U4 at);                               // a whole warp: lane i reads N columns of row i (warp w of four sees rows 32w..32w+31)
#define O4(i) "=f"(f[i]),"=f"(f[i+1]),"=f"(f[i+2]),"=f"(f[i+3])
template<> DEVX void tm_read<8>(float*f,U4 at){ asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];":O4(0),O4(4):"r"(at)); }
template<> DEVX void tm_read<16>(float*f,U4 at){ asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];":O4(0),O4(4),O4(8),O4(12):"r"(at)); }
template<> DEVX void tm_read<32>(float*f,U4 at){ asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];":O4(0),O4(4),O4(8),O4(12),O4(16),O4(20),O4(24),O4(28):"r"(at)); }
#undef O4
template<> DEVX void tm_read<24>(float*f,U4 at){ tm_read<16>(f,at); tm_read<8>(f+16,at+16); }
template<> DEVX void tm_read<48>(float*f,U4 at){ tm_read<32>(f,at); tm_read<16>(f+32,at+32); }
// one lane of the warp, in a way the compiler understands: only then does it start the unit's instructions without a guard loop around each
DEV bool elect(){ U4 y=0; asm volatile("{\n\t.reg .b32 r;\n\t.reg .pred p;\n\telect.sync r|p, 0xffffffff;\n\tmov.s32 %0, 0;\n\t@p mov.s32 %0, 1;\n\t}":"=r"(y)); return y!=0; }
// shared memory by its 32-bit address. fixed_at: the address in a register of its own, so the compiler doesn't work it out again at every use
DEV U4 fixed_at(const void*p){ U4 r; asm volatile("mov.u32 %0, %1;":"=r"(r):"r"(where(p))); return r; }
DEV void sh_put(U4 at,int off,uint4 v){ asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"::"r"(at+off),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory"); }
DEV uint4 sh_get(U4 at,int off){ uint4 v; asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(at+off)); return v; }
// 16 or 32 bytes from the card's memory, asked for where it is written (the compiler may otherwise move the request), and 32 bytes to it at once
DEV uint4 get16(const uint4*p){ uint4 v; asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p)); return v; }
DEV void get32(U4*r,const uint4*p){ asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]):"l"(p)); }
DEV void put32(uint4*p,const U4*r){ asm volatile("st.global.v8.b32 [%8], {%0,%1,%2,%3,%4,%5,%6,%7};"::"r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]),"l"(p):"memory"); }
// 16 bytes from the card's memory straight into shared memory, without waiting; brought(): wait for all of this thread's
DEV void bring16(void*to,const void*from){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(where(to)),"l"(from):"memory"); }
DEV void brought(){ asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;":::"memory"); }
// the same in groups, to a 32-bit address: ask16 asks, asked() ends a group, here<n>(): all but the last n groups of this thread have arrived
DEV void ask16(U4 to,const uint4*from){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(to),"l"(from):"memory"); }
DEV void asked(){ asm volatile("cp.async.commit_group;":::"memory"); }
template<int N> DEV void here(){ asm volatile("cp.async.wait_group %0;"::"n"(N):"memory"); }
// from shared memory to the card's memory, without waiting; put_read(): everything this thread sent has been read, its place may be used again; put_done(): and written
DEV void put(void*to,const void*from,int n){ asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"::"l"(to),"r"(where(from)),"r"(n):"memory"); }
DEV void put_read(){ asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;":::"memory"); }
DEV void put_done(){ asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;":::"memory"); }
// a whole piece at once: one thread says how many bytes will come and starts the copies; the bell rings when all are there
DEV void bring_expect(U8*b,int n){ asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %0;"::"r"(n),"r"(where(b)):"memory"); }
DEV void bring(void*to,const void*from,int n,U8*b){ asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(where(to)),"l"(from),"r"(n),"r"(where(b)):"memory"); }
#endif
// a matrix in shared memory: start, bytes to the second half of the 16 numbers, bytes from 8 rows to the next 8
DEV U8 matrix(const void*p,int half,int down){ return (U8)((where(p)&0x3FFFF)>>4)|((U8)(half>>4)<<16)|((U8)(down>>4)<<32)|(1ull<<46); }
template<class T> struct Kind{ static const U4 F=1; }; template<> struct Kind<HF>{ static const U4 F=0; };
template<class T> DEV U4 order(int N){ return (1u<<4)|(Kind<T>::F<<7)|(Kind<T>::F<<10)|((U4)(N>>3)<<17)|((U4)(128>>4)<<24); }       // 128 places, N outputs, 16-bit in, 32-bit out
