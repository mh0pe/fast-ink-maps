"""Reader V5 with the numbers kept in the convolutions' own order (channels last) and the averages joined with the SiLU and the rounding after them. Same bytes as v5_graphs2_t.py, which it builds on.
    import v5_graphs2_t as S, v5_last;  m = S.load(weights);  v5_last.use(m)      # True: the quickest way that passes is in place. False: the model is as S.load left it
use() proves itself on the machine it runs on: every norm against PyTorch's own, every kind of convolution in both orders (a kind that differs keeps the old order), then whole pairs of squares. One bit off anywhere: nothing is changed.
Switches: ways=[dict(order=0, spread=8)] tries only that one; join=False keeps averages, SiLU and rounding apart."""
import ctypes, json, os, subprocess, tempfile, time, zlib, torch, torch.nn as nn, torch.nn.functional as F
import v5_graphs2_t as S
CU = r"""
// The averages are those of v5_graphs2_t.py (PyTorch's own order of adding). New: LAST reads and writes channels-last memory, ACT joins SiLU and the rounding to bfloat16.
#include <cuda_runtime.h>
#include <cstdint>
struct W{float mean,m2,nf;};
#ifndef SPREAD
#define SPREAD 8
#endif
static const int SB=SPREAD,Q=512/SB,NT=8000;
static __device__ __forceinline__ W combine(W a,W b){ if(a.nf==0) return b; if(b.nf==0) return a; float d=b.mean-a.mean,n=a.nf+b.nf,r=b.nf/n; return {__fmaf_rn(d,r,a.mean), __fmaf_rn(d*d*a.nf,r,a.m2+b.m2), n}; }
static __device__ __forceinline__ W shfl(W a,int o){ return {__shfl_down_sync(0xffffffff,a.mean,o),__shfl_down_sync(0xffffffff,a.m2,o),__shfl_down_sync(0xffffffff,a.nf,o)}; }
static __device__ __forceinline__ W warp(W v){ for(int o=16;o>0;o>>=1) v=combine(v,shfl(v,o)); return v; }
static __device__ __forceinline__ float rd(float v){return v;}
static __device__ __forceinline__ float rd(uint16_t v){ return __uint_as_float((unsigned)v<<16); }
static __device__ __forceinline__ uint16_t wr(float f){ if(f!=f) return 0x7FC0; unsigned u=__float_as_uint(f); return (uint16_t)((u+(((u>>16)&1)+0x7FFF))>>16); }
// A running mean needs d/n rounded exactly. n is a small whole number, so 1/n as two floats (h+l) gives it in two steps: d/n is never nearer to a rounding edge than 2^-38 of itself,
// and h*d+l*d is off by 2^-47 at most. Only where l*d would get too small (or a sum is no longer finite) that fails: such a thread notes it and does its row again with real divisions.
__constant__ float RH[NT],RL[NT];
#include <vector>
static void table(){ std::vector<float> a(NT),b(NT); for(int i=0;i<NT;++i){ double r=1.0/(i+1.0); a[i]=(float)r; b[i]=(float)(r-(double)a[i]); } cudaMemcpyToSymbol(RH,a.data(),NT*4); cudaMemcpyToSymbol(RL,b.data(),NT*4); }
// value i of a row (one group of one square) is channel i/D, place i%D. GV groups are followed side by side, because in channels-last memory they lie beside each other
template<class T,bool LAST,int GV> struct Row{ const T*p; unsigned D,C,k,o,d; 
  __device__ __forceinline__ void at(unsigned i){ if(LAST){ unsigned c=i/D; d=i-c*D; o=d*C+c; } else o=i; }
  __device__ __forceinline__ void step(unsigned s){ if(!LAST) o+=s; else { d+=s; o+=s*C; while(d>=D){ d-=D; o+=1-D*C; } } }
  __device__ __forceinline__ void get(float*x)const{
    #pragma unroll
    for(int g=0;g<GV;++g) x[g]=rd(p[(size_t)o+g*k]); } };
template<class T,bool V,bool LAST,int GV,bool EXACT> __device__ __forceinline__ bool follow(Row<T,LAST,GV> R,unsigned b,int n,float*mean,float*m2){
  bool bad=false; const int U=GV==1?16:8/GV*2; float x[U][GV]; R.at(b);
  #pragma unroll
  for(int g=0;g<GV;++g) mean[g]=m2[g]=0;
  int j=0;
  #define NEXT(u) R.step(V?(((u)&3)==3?2045u:1u):512u)
  #define STEP(q,h,l,nf) { float d=(q)-mean[g]; float e=EXACT?d/(nf):__fmaf_rn(d,h,__fmul_rn(d,l)); if(!EXACT) bad|=(__float_as_uint(d)*2u-1u)<(47u<<24)-1u; float nm=mean[g]+e; m2[g]=__fmaf_rn(d,(q)-nm,m2[g]); mean[g]=nm; }
  if(n>=U){
    #pragma unroll
    for(int u=0;u<U;++u){ R.get(x[u]); NEXT(u); }
    for(;j+U<=n;j+=U){ float y[U][GV],h[U],l[U]; bool more=j+2*U<=n;
      if(more){
        #pragma unroll
        for(int u=0;u<U;++u){ R.get(y[u]); NEXT(u); } }
      #pragma unroll
      for(int u=0;u<U;++u){ h[u]=RH[j+u]; l[u]=RL[j+u]; }
      #pragma unroll
      for(int u=0;u<U;++u){
        #pragma unroll
        for(int g=0;g<GV;++g) STEP(x[u][g],h[u],l[u],(float)(j+u+1)) }
      if(more){
        #pragma unroll
        for(int u=0;u<U;++u)
          #pragma unroll
          for(int g=0;g<GV;++g) x[u][g]=y[u][g]; } } }
  for(int u=0;j<n;++j,++u){ float q[GV]; R.get(q); NEXT(u);
    #pragma unroll
    for(int g=0;g<GV;++g) STEP(q[g],RH[j],RL[j],(float)(j+1)) }
  #pragma unroll
  for(int g=0;g<GV;++g) bad|=!(m2[g]<0x1p127f);
  return bad; }
template<class T,bool V,bool LAST,int GV> __global__ void chains(int64_t N,unsigned D,unsigned C,int G,const T*__restrict__ X,W*__restrict__ st){
  int w=blockIdx.x/SB,c=(blockIdx.x%SB)*Q+threadIdx.x,row=w*GV; Row<T,LAST,GV> R; R.D=D; R.C=C; R.k=C/G; R.p=LAST?X+(size_t)(row/G)*C*D+(size_t)(row%G)*(C/G):X+(size_t)row*N;
  int64_t M=V?N/4:N; int n=M>c?(int)((M-c+511)/512)*(V?4:1):0; unsigned b=V?4*c:c; float mean[GV],m2[GV];
  if(n>NT||follow<T,V,LAST,GV,false>(R,b,n,mean,m2)) follow<T,V,LAST,GV,true>(R,b,n,mean,m2);
  #pragma unroll
  for(int g=0;g<GV;++g) st[(int64_t)(row+g)*512+c]={mean[g],m2[g],(float)n}; }
template<class T,bool V,bool LAST> void run_chains(cudaStream_t q_,int gv,int64_t R,int64_t N,unsigned D,unsigned C,int G,const T*X,W*st){
  #define RC(K) chains<T,V,LAST,K><<<(int)(R/K*SB),Q,0,q_>>>(N,D,C,G,X,st)
  if(LAST&&gv==4&&G%4==0) RC(4); else if(LAST&&gv>=2&&G%2==0) RC(2); else RC(1); }
__global__ void finish(int mode,float eps,int CpG,int G,const W*__restrict__ st,const float*gamma,const float*beta,float*a,float*b){
  int i=blockIdx.x,t=threadIdx.x,l=t%32,w=t/32; __shared__ W sh[16]; W v=warp(st[(int64_t)i*512+t]); if(l==0) sh[w]=v; __syncthreads(); v=(t<16)?sh[l]:W{0,0,0}; if(w==0) v=warp(v);
  if(t==0){ float var=v.m2/(v.nf>0?v.nf-0.f:0.f), r=rsqrtf(var+eps); int g=i%G; for(int k=0;k<CpG;++k){ int c=g*CpG+k; float s=r*gamma[c]; a[(int64_t)i*CpG+k]=s; b[(int64_t)i*CpG+k]=(mode&2)?__fmaf_rn(-s,v.mean,beta[c]):__fadd_rn(__fmul_rn(-s,v.mean),beta[c]); } } }
template<class T> struct V4; template<> struct V4<float>{ typedef float4 t; }; template<> struct V4<uint16_t>{ typedef ushort4 t; };
static __device__ __forceinline__ void put4(float4*Y,unsigned i,const float*y){ Y[i]=make_float4(y[0],y[1],y[2],y[3]); }
static __device__ __forceinline__ void put4(ushort4*Y,unsigned i,const float*y){ Y[i]=make_ushort4(wr(y[0]),wr(y[1]),wr(y[2]),wr(y[3])); }
static __device__ __forceinline__ void put(float*Y,unsigned i,float y){Y[i]=y;}
static __device__ __forceinline__ void put(uint16_t*Y,unsigned i,float y){Y[i]=wr(y);}
template<bool ACT> static __device__ __forceinline__ float one(int mode,float a,float x,float b){ float y=(mode&4)?__fadd_rn(__fmul_rn(a,x),b):__fmaf_rn(a,x,b); if(ACT) y=y/(1.f+expf(-y)); return y; }
template<class T,class O,bool LAST,bool ACT> __global__ void apply(int mode,unsigned d,unsigned C,unsigned m,const T*__restrict__ X,const float*__restrict__ a,const float*__restrict__ b,O*__restrict__ Y){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x,q=gridDim.x*blockDim.x;
  if((LAST?C:d)%4==0){ const typename V4<T>::t*X4=(const typename V4<T>::t*)X; typename V4<O>::t*Y4=(typename V4<O>::t*)Y; m/=4;
    for(;i<m;i+=q){ typename V4<T>::t v=X4[i]; float x[4]={rd(v.x),rd(v.y),rd(v.z),rd(v.w)},y[4]; unsigned r; if(LAST){ unsigned K=C/4,e=i/K; r=(e/d)*C+(i-e*K)*4; } else r=i/(d/4);
      if(LAST){
        #pragma unroll
        for(int u=0;u<4;++u) y[u]=one<ACT>(mode,a[r+u],x[u],b[r+u]); }
      else { float s=a[r],t=b[r];
        #pragma unroll
        for(int u=0;u<4;++u) y[u]=one<ACT>(mode,s,x[u],t); }
      put4(Y4,i,y); } return; }
  for(;i<m;i+=q){ unsigned r; if(LAST){ unsigned e=i/C; r=(e/d)*C+(i-e*C); } else r=i/d; put(Y,i,one<ACT>(mode,a[r],rd(X[i]),b[r])); } }
template<class T,bool LAST> int gn2(cudaStream_t q_,int gv,int mode,int act,int half_out,int64_t B,int64_t C,int64_t D,int64_t G,float eps,const T*X,const float*gamma,const float*beta,void*Y,float*tmp){
  int64_t R=B*G,N=C/G*D,n=B*C*D; W*st=(W*)tmp; float*a=tmp+R*1536,*b=a+B*C; if(N<512||n>=(1LL<<31)) return 1;
  if((mode&1)&&N%4==0) run_chains<T,true,LAST>(q_,gv,R,N,(unsigned)D,(unsigned)C,(int)G,X,st); else run_chains<T,false,LAST>(q_,gv,R,N,(unsigned)D,(unsigned)C,(int)G,X,st);
  finish<<<(int)R,512,0,q_>>>(mode,eps,(int)(C/G),(int)G,st,gamma,beta,a,b); int64_t g=((LAST?C:D)%4==0?(n/4+511)/512:(n+511)/512);
  #define A(O,K) apply<T,O,LAST,K><<<(int)g,512,0,q_>>>(mode,(unsigned)D,(unsigned)C,(unsigned)n,X,a,b,(O*)Y);
  if(half_out){ if(act) A(uint16_t,true) else A(uint16_t,false) } else { if(act) A(float,true) else A(float,false) } return (int)cudaGetLastError(); }
extern "C" void start(){ table(); cudaDeviceSynchronize(); }
extern "C" int gnl(cudaStream_t q_,int gv,int mode,int last,int act,int half_out,int64_t B,int64_t C,int64_t D,int64_t G,float eps,const void*X,int half,const float*g,const float*b,void*Y,float*tmp){
  if(half) return last?gn2<uint16_t,true>(q_,gv,mode,act,half_out,B,C,D,G,eps,(const uint16_t*)X,g,b,Y,tmp):gn2<uint16_t,false>(q_,gv,mode,act,half_out,B,C,D,G,eps,(const uint16_t*)X,g,b,Y,tmp);
  return last?gn2<float,true>(q_,gv,mode,act,half_out,B,C,D,G,eps,(const float*)X,g,b,Y,tmp):gn2<float,false>(q_,gv,mode,act,half_out,B,C,D,G,eps,(const float*)X,g,b,Y,tmp); }

__global__ void finish_in(float eps,int64_t N,const W*__restrict__ st,float*mean,float*inv){
  int i=blockIdx.x,t=threadIdx.x; __shared__ W sh[16]; W q=st[(int64_t)i*512+t]; float avg=q.mean,v=q.m2; int n=(int)q.nf;
  for(int r=0;r<2;++r){ if(r==1){ __syncthreads(); if(t%32==0) sh[t/32]={avg,v,(float)n}; __syncthreads(); if(t<32){ n=t<16?(int)sh[t].nf:0; avg=t<16?sh[t].mean:0.f; v=t<16?sh[t].m2:0.f; } }
    for(int k=0;k<5;++k){ float oa=__shfl_xor_sync(0xffffffff,avg,1<<k); int on=__shfl_xor_sync(0xffffffff,n,1<<k); float f=1.0/fmaxf(1.0,n+on); v+=__shfl_xor_sync(0xffffffff,v,1<<k)+(avg-oa)*(avg-oa)*n*on*f; avg=(n*avg+on*oa)*f; n+=on; } }
  if(t==0){ mean[i]=avg; float var=v/(int)N; inv[i]=rsqrtf(var+eps); } }
template<bool LAST,bool ACT> __global__ void apply_in(unsigned d,unsigned e,unsigned C,const uint16_t*__restrict__ X,const float*__restrict__ mean,const float*__restrict__ inv,const float*__restrict__ gamma,const float*__restrict__ beta,uint16_t*__restrict__ Y){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x,q=gridDim.x*blockDim.x; for(;i<e;i+=q){ unsigned r,c; if(LAST){ unsigned k=i/C; c=i-k*C; r=(k/d)*C+c; } else { r=i/d; c=r%C; } uint16_t y=wr(gamma[c]*(rd(X[i])-mean[r])*inv[r]+beta[c]); if(ACT){ float z=rd(y); y=wr(z>0.f?z:z*0.01f); } Y[i]=y; } }
extern "C" int inl(cudaStream_t q_,int gv,int last,int act,int64_t B,int64_t C,int64_t D,float eps,const uint16_t*X,const float*gamma,const float*beta,uint16_t*Y,float*tmp){
  int64_t R=B*C,n=R*D; W*st=(W*)tmp; float*m=tmp+R*1536,*v=m+R; if(D<=256||n>=(1LL<<31)) return 1;
  if(last) run_chains<uint16_t,false,true>(q_,gv,R,D,(unsigned)D,(unsigned)C,(int)C,X,st); else run_chains<uint16_t,false,false>(q_,gv,R,D,(unsigned)D,(unsigned)C,(int)C,X,st);
  finish_in<<<(int)R,512,0,q_>>>(eps,D,st,m,v); int64_t g=(n+511)/512; if(g>65535) g=65535;
  #define I(L,K) apply_in<L,K><<<(int)g,512,0,q_>>>((unsigned)D,(unsigned)n,(unsigned)C,X,m,v,gamma,beta,Y);
  if(last){ if(act) I(true,true) else I(true,false) } else { if(act) I(false,true) else I(false,false) } return (int)cudaGetLastError(); }
"""
L = None; GV = 2; bf = torch.bfloat16; said = {}
def lib(spread=8):
    global L
    nvcc = next(p for p in (os.environ.get('NVCC', ''), '/usr/local/cuda/bin/nvcc') if p and os.path.exists(p)); c = torch.cuda.get_device_capability(); a = f'{c[0]}{c[1]}'; so = os.path.join(os.environ.get('NORMS_DIR', tempfile.gettempdir()), f'v5last_{os.getuid()}_{a}_{spread}_{zlib.crc32(CU.encode())}.so')
    if not os.path.exists(so):
        t = f'{so}.{os.getpid()}'; open(t + '.cu', 'w').write(CU); r = subprocess.run([nvcc, '-O3', '-std=c++17', f'-DSPREAD={spread}', '-shared', '-Xcompiler', '-fPIC', '-gencode', f'arch=compute_{a},code=sm_{a}', t + '.cu', '-o', t + '.so'], capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr[-900:])
        os.replace(t + '.so', so)
    l = ctypes.CDLL(so); P, i, I = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64; l.start(); l.gnl.argtypes = [P, i, i, i, i, i, I, I, I, I, ctypes.c_float, P, i, P, P, P, P]; l.inl.argtypes = [P, i, i, i, I, I, I, ctypes.c_float, P, P, P, P, P]; L = l; return l
CL = lambda x: torch.channels_last_3d if x.dim() == 5 else torch.channels_last
def last(x): return not x.is_contiguous() and x.is_contiguous(memory_format=CL(x))
def gn(x, G, w, b, eps, act=False, half=False):
    """group norm, then SiLU (act), then bfloat16 (half); keeps the order of the numbers"""
    B, C = x.shape[:2]; D = x[0, 0].numel(); l = last(x)
    if C // G * D < 512 or x.numel() >= 2 ** 31:
        y = F.group_norm(x.contiguous().float(), G, w, b, eps); y = F.silu(y) if act else y; return y.to(bf) if half else y
    if x.dtype != bf: x = x.float()
    if not l: x = x.contiguous()
    y = torch.empty(x.shape, device=x.device, dtype=bf if half else torch.float32, memory_format=CL(x) if l else torch.contiguous_format); t = torch.empty(B * G * 1536 + 2 * B * C, device=x.device)
    e = L.gnl(torch.cuda.current_stream().cuda_stream, GV, S.MODE, l, act, half, B, C, D, G, eps, x.data_ptr(), x.dtype == bf, w.data_ptr(), b.data_ptr(), y.data_ptr(), t.data_ptr()); assert e == 0, e; return y
def inorm(x, w, b, eps, act=False):
    B, C = x.shape[:2]; D = x[0, 0].numel(); l = last(x)
    if D <= 256 or x.dtype != bf or x.numel() >= 2 ** 31: y = F.instance_norm(x.contiguous(), weight=w, bias=b, eps=eps); return F.leaky_relu(y, .01) if act else y
    if not l: x = x.contiguous()
    y = torch.empty(x.shape, device=x.device, dtype=bf, memory_format=CL(x) if l else torch.contiguous_format); t = torch.empty(B * C * 1538, device=x.device)
    e = L.inl(torch.cuda.current_stream().cuda_stream, GV, l, act, B, C, D, eps, x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(), t.data_ptr()); assert e == 0, e; return y
eq = lambda a, b: torch.equal(a.contiguous().view(torch.int16 if a.dtype == bf else torch.int32), b.contiguous().view(torch.int16 if b.dtype == bf else torch.int32))
@torch.inference_mode()
def test():
    """every norm, both orders, with and without what follows, bit for bit: ordinary numbers, empty squares, single values, very large and very small ones"""
    g = torch.Generator('cuda').manual_seed(1); r = lambda *s: torch.randn(s, device='cuda', generator=g); bad = []
    for B, C, G, sh in ((2, 16, 16, (16, 128, 128)), (2, 48, 16, (8, 96, 96)), (1, 24, 12, (128, 128)), (2, 64, 8, (21, 24, 24)), (2, 512, 16, (12, 12)), (2, 48, 16, (7, 33, 35)), (2, 16, 4, (21, 96, 96))):
        x = r(B, C, *sh) * 3 + r(B, C, *[1] * len(sh)); e = x.clone(); e[0] = 0; o = torch.zeros_like(x); o[:, 0] = 5
        for k, y in enumerate((x, e, o, x * 1e4, x * 1e-5, x * 1e-28, x * 1e18)):
            y = y.to(bf); w, b = r(C), r(C); z = F.group_norm(y.float(), G, w, b, 1e-5); s = F.silu(z)
            for q in (y, y.to(memory_format=CL(y)), y.float().to(memory_format=CL(y))):
                for act in (0, 1):
                    for half in (0, 1):
                        a = gn(q, G, w, b, 1e-5, act, half); t = s if act else z
                        if not eq(a, t.to(bf) if half else t): bad.append(('group', C, sh, k, act, half, last(q)))
    for B, C, sh in ((2, 16, (17, 128, 128)), (2, 64, (96, 96)), (1, 128, (17, 31)), (2, 320, (24, 24))):
        x = r(B, C, *sh) * 3 + r(B, C, *[1] * len(sh)); e = x.clone(); e[0] = 0
        for k, y in enumerate((x, e, x * 1e4, x * 1e-5, x * 1e-28, x * 1e12)):
            y = y.to(bf); w, b = r(C), r(C); z = F.instance_norm(y, weight=w, bias=b, eps=1e-5); s = F.leaky_relu(z, .01)
            for q in (y, y.to(memory_format=CL(y))):
                for act in (0, 1):
                    if not eq(inorm(q, w, b, 1e-5, act), s if act else z): bad.append(('instance', C, sh, k, act, last(q)))
    said['norms that differ'] = bad[:8]; return not bad
def convs(m, x, order=True, strict=True):
    """which convolutions give the same bits in both orders: {module: True/False}"""
    K = {}; H = [q.register_forward_pre_hook(lambda q, a: K.setdefault(q, set()).add(tuple(a[0].shape))) for q in m.modules() if isinstance(q, (nn.Conv2d, nn.Conv3d))]
    with S.I._amp('cuda'): m(x); m(x[:1])                 # a side with an odd number of squares ends with one alone: its shapes count too
    [h.remove() for h in H]; g = torch.Generator('cuda').manual_seed(2); out = {}; seen = {}
    if not order: return {q: False for q in K}
    for q, shapes in K.items():
        ok = True
        for s in shapes:
            k = (s, tuple(q.weight.shape), q.stride, q.padding, q.dilation, q.groups, q.bias is None)
            if k not in seen:
                f = F.conv3d if len(s) == 5 else F.conv2d; w = q.weight.data.to(bf); b = None if q.bias is None else q.bias.data.to(bf); mf = torch.channels_last_3d if len(s) == 5 else torch.channels_last; a = (b, q.stride, q.padding, q.dilation, q.groups); seen[k] = True; left = 3e7; turn = 0; most = 80
                while left > 0 and turn < most and seen[k]:            # many numbers, because a rare last digit hides in a small square
                    z = (torch.randn(s, device='cuda', generator=g) * (1 + turn % 3) + (turn % 2)).to(bf); y = f(z, w.contiguous(), *a); seen[k] = eq(y, f(z.to(memory_format=mf), w.to(memory_format=mf), *a)); left -= y.numel(); turn += 1
                    if strict and y.numel() * most < 3e7: seen[k] = False        # too few numbers to prove it, and nothing to gain from it
            ok &= seen[k]
        out[q] = ok
    said['kinds of convolution'] = len(seen); said['that keep the old order'] = [str(k)[:70] for k, v in seen.items() if not v]; return out
def patch(m, good, join=True):
    """changes the forwards; returns what undoes it"""
    undo = []; done = set()
    def put(q, f): undo.append((q, q.__dict__.get('forward'), q.weight.data if hasattr(q, 'weight') and isinstance(q.weight, nn.Parameter) else None)); q.forward = f
    for q, ok in good.items():
        old = q.__class__.forward; mf = torch.channels_last_3d if isinstance(q, nn.Conv3d) else torch.channels_last
        if ok: put(q, lambda x, q=q, old=old, mf=mf: old(q, x.to(memory_format=mf))); q.weight.data = q.weight.data.to(memory_format=mf)
        else: put(q, lambda x, q=q, old=old: old(q, x.contiguous()))
    norm = lambda a, act, half: put(a, lambda x, a=a: gn(x, a.num_groups, a.weight, a.bias, a.eps, act, half)); same = lambda a: put(a, lambda x: x)
    for s in m.modules():
        if isinstance(s, nn.Sequential) and join:
            C = [c for c in s if not isinstance(c, nn.Identity)]
            for i, a in enumerate(C):
                if isinstance(a, nn.GroupNorm):
                    act = i + 1 < len(C) and isinstance(C[i + 1], nn.SiLU); j = i + 1 + act; half = j < len(C) and isinstance(C[j], (nn.Conv2d, nn.Conv3d)); norm(a, act, half); done.add(a)
                    if act: same(C[i + 1])
        n = type(s).__name__
        if n == '_Wide2D': norm(s.norm, False, join); done.add(s.norm)                       # goes straight into a convolution
        if n == '_Conv2D':
            act = join and isinstance(s.nonlin, nn.LeakyReLU); a = s.norm; put(a, lambda x, a=a, act=act: inorm(x, a.weight, a.bias, a.eps, act))
            if act: same(s.nonlin)
            done.add(a)
        if n == '_DepthFusion':
            f = list(s.features)
            for a, l in ((f[1], f[2]), (f[4], f[5])):
                put(a, lambda x, a=a: inorm(x, a.weight, a.bias, a.eps, join)); done.add(a)
                if join: same(l)
    for a in m.modules():
        if isinstance(a, nn.GroupNorm) and a not in done: norm(a, False, False)
    # sums over layers, enlarging and pooling stay in the old order, because theirs may depend on it
    H = []; flat = lambda t: t.contiguous() if torch.is_tensor(t) else t
    for s in m.modules():
        n = type(s).__name__
        if n in ('DepthPool', 'AvgPool2d', 'ConvTranspose2d'): H.append(s.register_forward_pre_hook(lambda q, a: tuple(flat(t) for t in a)))
        if n == '_Up2D': H.append(s.register_forward_pre_hook(lambda q, a: (flat(a[0]), a[1])))
        if n == 'DepthPool': H.append(s.attn_conv.register_forward_hook(lambda q, a, y: flat(y)))
        if n == 'AutoFocus': H += [s.act.register_forward_hook(lambda q, a, y: flat(y)), s.depth_logits.register_forward_hook(lambda q, a, y: flat(y)), s.dz_refine.register_forward_hook(lambda q, a, y: flat(y))]
        if n == '_DepthFusion': H += [s.features.register_forward_hook(lambda q, a, y: flat(y)), s.attention_logits.register_forward_hook(lambda q, a, y: flat(y))]
    def back():
        [h.remove() for h in H]
        for q, f, w in reversed(undo):
            if f is None: q.__dict__.pop('forward', None)
            else: q.forward = f
            if w is not None: q.weight.data = w
    return back
TRY = [dict(order=0, spread=8), dict(order=0, spread=16)]      # orders 1, 2 and 4 are off: 37 to 45 ms a pair on a B300 against 32.7, and a lone last square may come out different there
@torch.inference_mode()
def use(m, squares=(), ways=None, join=True):
    """squares: real pairs (2, 1, 21, 384, 384) for the check, beside made-up ones. Each way is checked bit for bit, the quickest that passes stays.
    order 0: numbers stay as PyTorch lays them; 1, 2, 4: channels last, with that many groups averaged side by side. spread: blocks a row's 512 sums are laid over"""
    global GV; said.clear(); back = None; said['ways'] = []
    known = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v5_ways.json')        # {card: way} found quickest before; without it all are tried
    if ways is None: k = json.load(open(known)).get(torch.cuda.get_device_name()) if os.path.exists(known) else None; ways = [k] if k else TRY
    try:
        g = torch.Generator('cuda').manual_seed(4); X = [torch.randn((2, 1, 21, 384, 384), device='cuda', generator=g)]; y = X[0].clone(); y[..., :200] = 0; X += [y, X[0][:1], y[1:], *squares]; good = {}; best = None
        def run():
            with S.I._amp('cuda'): return [tuple(t.clone() for t in m(x)) for x in X]
        def clock(n=4):
            with S.I._amp('cuda'):
                m(X[0]); torch.cuda.synchronize(); t = time.perf_counter(); [m(X[0]) for _ in range(n)]; torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1000
        A = run(); clock(); said['before'] = round(clock(), 2)
        for k in ways:
            GV = max(1, k['order']); lib(k['spread']); ok = test(); n = None; ms = None
            if ok:
                o = bool(k['order'])
                if o not in good: good[o] = convs(m, X[0], o)
                back = patch(m, good[o], join); B = run(); n = sum(int((p.float() != q.float()).sum()) for a, b in zip(A, B) for p, q in zip(a, b)); clock(); ms = round(clock(), 2); back(); back = None
                if n == 0 and (best is None or ms < best[0]): best = (ms, k)
            said['ways'].append((k['order'], k['spread'], 'norms ' + ('same' if ok else 'DIFFER'), n, ms))
        if best is None or best[0] >= said['before']: print('v5_last: not used,', said, flush=True); return False
        k = best[1]; GV = max(1, k['order']); lib(k['spread']); use.back = patch(m, good[bool(k['order'])], join); said['chosen'] = best; return True
    except Exception as e:
        print('v5_last: not used,', type(e).__name__, str(e)[:1500], flush=True); said['error'] = str(e)[:1500]
        if back: back()
        return False
use.back = None
