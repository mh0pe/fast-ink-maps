"""TEST VERSION of v5_graphs2.py: 300 to 400 fewer number format changes a pair (weights kept in half precision, normalisation reads half precision directly).
One file, no weights: the fast normalisation and the map loop of Reader V5. The author's code (reader_v5) must be on the path.
   import v5_graphs2;  m = v5_graphs2.load('/path/reader-v5.pt');  ink, focus = v5_graphs2.read(m, layers, ns=4)
Always 2 squares at a time (bs=2). ns pairs are under way at once, each on a stream of its own, and added up in the old order: same numbers for ns 1 to 4 on an A100.
With recorded calls (try this second): g = v5_graphs2.Graphs(m, ns=4); ink, focus = g.read(layers)
Meant for a card that one pair doesn't fill (B200, B300). Time ns 1, 2, 3, 4 and 6. v5_graphs2.MODE says which way of rounding fits the card."""
import numpy as np, torch.nn as nn
from reader_v5 import infer as I
from reader_v5.network import load_reader
CU = r'''
// GroupNorm forward for float32, same arithmetic as PyTorch 2.14's group_norm_kernel.cu + WelfordOps + BlockReduce with 512 threads a row.
// PyTorch gives a whole row (one group of one square) to a single 512-thread block. Here its 512 running sums are spread over 8 blocks,
// then combined in the same order. Formulas follow PyTorch (BSD-3), https://github.com/pytorch/pytorch
#include <cuda_runtime.h>
#include <cstdint>
struct W{float mean,m2,nf;};
static __device__ __forceinline__ W combine(W a,W b){ if(a.nf==0) return b; if(b.nf==0) return a; float d=b.mean-a.mean,n=a.nf+b.nf,r=b.nf/n; return {__fmaf_rn(d,r,a.mean), __fmaf_rn(d*d*a.nf,r,a.m2+b.m2), n}; }
static __device__ __forceinline__ W shfl(W a,int o){ return {__shfl_down_sync(0xffffffff,a.mean,o),__shfl_down_sync(0xffffffff,a.m2,o),__shfl_down_sync(0xffffffff,a.nf,o)}; }
static __device__ __forceinline__ W warp(W v){ for(int o=16;o>0;o>>=1) v=combine(v,shfl(v,o)); return v; }
static const int S=8,Q=512/S;
static __device__ __forceinline__ float rd(float v){return v;}
static __device__ __forceinline__ float rd(uint16_t v){ return __uint_as_float((unsigned)v<<16); }   // bfloat16
// V=false: PyTorch up to 2.15, each thread takes every 512th value. V=true: PyTorch 2.16, each thread takes 4 neighbours, then jumps 2048
template<class T,bool V> __global__ void chains(int64_t N,const T*__restrict__ X,W*__restrict__ st){
  int row=blockIdx.x/S,c=(blockIdx.x%S)*Q+threadIdx.x; const T*p=X+row*N+(V?4*c:c); int64_t M=V?N/4:N; float mean=0,m2=0,nf=0; int n=M>c?(int)((M-c+511)/512)*(V?4:1):0;
  int j=0; const int U=16;
  #define AT(u) (V?((u)>>2)*2048+((u)&3):512*(u))
  #define STEP(x) { nf+=1.f; float d=(x)-mean; float nm=mean+d/nf; m2=__fmaf_rn(d,(x)-nm,m2); mean=nm; }
  if(n>=U){ float x[U],y[U];                          // values for the next round are asked for before this round is summed: the running sum hardly waits for memory
    #pragma unroll
    for(int u=0;u<U;++u) x[u]=rd(p[AT(u)]);
    for(;j+2*U<=n;j+=U,p+=512*U){
      #pragma unroll
      for(int u=0;u<U;++u) y[u]=rd(p[512*U+AT(u)]);
      #pragma unroll
      for(int u=0;u<U;++u) STEP(x[u])
      #pragma unroll
      for(int u=0;u<U;++u) x[u]=y[u]; }
    #pragma unroll
    for(int u=0;u<U;++u) STEP(x[u])
    j+=U; p+=512*U; }
  for(int u=0;j<n;++j,++u){ float x=rd(p[AT(u)]); STEP(x) }
  st[(int64_t)row*512+c]={mean,m2,nf}; }
__global__ void finish(int mode,float eps,int CpG,int G,const W*__restrict__ st,const float*gamma,const float*beta,float*a,float*b){   // mode 2: b in one rounding
  int i=blockIdx.x,t=threadIdx.x,l=t%32,w=t/32; __shared__ W sh[16]; W v=warp(st[(int64_t)i*512+t]); if(l==0) sh[w]=v; __syncthreads(); v=(t<16)?sh[l]:W{0,0,0}; if(w==0) v=warp(v);
  if(t==0){ float var=v.m2/(v.nf>0?v.nf-0.f:0.f), r=rsqrtf(var+eps); int g=i%G; for(int k=0;k<CpG;++k){ int c=g*CpG+k; float s=r*gamma[c]; a[(int64_t)i*CpG+k]=s; b[(int64_t)i*CpG+k]=(mode&2)?__fmaf_rn(-s,v.mean,beta[c]):__fadd_rn(__fmul_rn(-s,v.mean),beta[c]); } } }
template<class T> __global__ void apply(int mode,int64_t D,int64_t n,const T*__restrict__ X,const float*__restrict__ a,const float*__restrict__ b,float*__restrict__ Y){   // mode 4: two roundings
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x,q=gridDim.x*blockDim.x,m=(unsigned)n,d=(unsigned)D; for(;i<m;i+=q){ unsigned r=i/d; float x=rd(X[i]); Y[i]=(mode&4)?__fadd_rn(__fmul_rn(a[r],x),b[r]):__fmaf_rn(a[r],x,b[r]); } }
// T: float, or uint16_t for bfloat16 input, which saves turning it into float first (exact either way)
template<class T> int gn_(cudaStream_t q_,int mode,int64_t B,int64_t C,int64_t D,int64_t G,float eps,const T*X,const float*gamma,const float*beta,float*Y,float*tmp){
  int64_t R=B*G,N=C/G*D; W*st=(W*)tmp; float*a=tmp+R*512*3,*b=a+B*C; if(N<512||B*C*D>=(1LL<<31)) return 1;
  if((mode&1)&&N%4==0) chains<T,true><<<(int)(R*S),Q,0,q_>>>(N,X,st); else chains<T,false><<<(int)(R*S),Q,0,q_>>>(N,X,st);
  finish<<<(int)R,512,0,q_>>>(mode,eps,(int)(C/G),(int)G,st,gamma,beta,a,b);
  int64_t n=B*C*D; int64_t g=(n+511)/512; if(g>65535) g=65535; apply<T><<<(int)g,512,0,q_>>>(mode,D,n,X,a,b,Y); return (int)cudaGetLastError(); }
extern "C" int gn(cudaStream_t q_,int mode,int64_t B,int64_t C,int64_t D,int64_t G,float eps,const void*X,int half,const float*gamma,const float*beta,float*Y,float*tmp){
  return half?gn_(q_,mode,B,C,D,G,eps,(const uint16_t*)X,gamma,beta,Y,tmp):gn_(q_,mode,B,C,D,G,eps,(const float*)X,gamma,beta,Y,tmp); }

// InstanceNorm forward for bfloat16 input, more than 256 values a channel: batch_norm_collect_statistics_kernel (512 x 1 threads) and batch_norm_transform_input_kernel
__global__ void finish_in(float eps,int64_t N,const W*__restrict__ st,float*mean,float*inv){
  int i=blockIdx.x,t=threadIdx.x; __shared__ W sh[16]; W q=st[(int64_t)i*512+t]; float avg=q.mean,v=q.m2; int n=(int)q.nf;
  for(int r=0;r<2;++r){ if(r==1){ __syncthreads(); if(t%32==0) sh[t/32]={avg,v,(float)n}; __syncthreads(); if(t<32){ n=t<16?(int)sh[t].nf:0; avg=t<16?sh[t].mean:0.f; v=t<16?sh[t].m2:0.f; } }
    for(int k=0;k<5;++k){ float oa=__shfl_xor_sync(0xffffffff,avg,1<<k); int on=__shfl_xor_sync(0xffffffff,n,1<<k); float f=1.0/fmaxf(1.0,n+on); v+=__shfl_xor_sync(0xffffffff,v,1<<k)+(avg-oa)*(avg-oa)*n*on*f; avg=(n*avg+on*oa)*f; n+=on; } }
  if(t==0){ mean[i]=avg; float var=v/(int)N; inv[i]=rsqrtf(var+eps); } }
static __device__ __forceinline__ uint16_t wr(float f){ if(f!=f) return 0x7FC0; unsigned u=__float_as_uint(f); return (uint16_t)((u+(((u>>16)&1)+0x7FFF))>>16); }   // round to nearest even
__global__ void apply_in(int64_t D,int64_t n,int C,const uint16_t*__restrict__ X,const float*__restrict__ mean,const float*__restrict__ inv,const float*__restrict__ gamma,const float*__restrict__ beta,uint16_t*__restrict__ Y){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x,q=gridDim.x*blockDim.x,e=(unsigned)n,d=(unsigned)D; for(;i<e;i+=q){ int r=(int)(i/d),c=r%C; Y[i]=wr(gamma[c]*(rd(X[i])-mean[r])*inv[r]+beta[c]); } }
extern "C" int in16(cudaStream_t q_,int64_t B,int64_t C,int64_t D,float eps,const uint16_t*X,const float*gamma,const float*beta,uint16_t*Y,float*tmp){
  int64_t R=B*C; W*st=(W*)tmp; float*m=tmp+R*512*3,*v=m+R; if(D<=256||B*C*D>=(1LL<<31)) return 1;
  chains<uint16_t,false><<<(int)(R*S),Q,0,q_>>>(D,X,st); finish_in<<<(int)R,512,0,q_>>>(eps,D,st,m,v); int64_t n=R*D,g=(n+511)/512; if(g>65535) g=65535; apply_in<<<(int)g,512,0,q_>>>(D,n,(int)C,X,m,v,gamma,beta,Y); return (int)cudaGetLastError(); }
'''
import ctypes, os, subprocess, tempfile, time, zlib, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); L = None; MODE = 0      # which of PyTorch's ways to round this machine needs, found by test()

def whole(f):
    """f() again until the card refused no memory while it ran: a refused request makes NVIDIA's library quietly take another way, and the numbers change"""
    while True:
        n = torch.cuda.memory_stats().get('num_ooms', 0)
        try: r = f()
        except RuntimeError as e:
            if 'memory' not in str(e).lower(): raise
            r = None
        if r is not None and torch.cuda.memory_stats().get('num_ooms', 0) == n: return r
        r = None; torch.cuda.empty_cache(); whole.again += 1; time.sleep(4)
whole.again = 0

def _lib():
    global L
    if L is not None: return L
    nvcc = next((p for p in (os.environ.get('NVCC', ''), '/usr/local/cuda/bin/nvcc') if p and os.path.exists(p)), None)
    if nvcc is None: raise RuntimeError('no nvcc')
    c = torch.cuda.get_device_capability(); arch = f'{c[0]}{c[1]}'; so = os.path.join(os.environ.get('NORMS_DIR', tempfile.gettempdir()), f'norms_{os.getuid()}_{arch}_{zlib.crc32(CU.encode())}.so')
    if not os.path.exists(so):
        t = f'{so}.{os.getpid()}.so'; src = t + '.cu'; open(src, 'w').write(CU); subprocess.run([nvcc, '-O3', '-std=c++17', '-shared', '-Xcompiler', '-fPIC', '-gencode', f'arch=compute_{arch},code=sm_{arch}', src, '-o', t], check=True, capture_output=True); os.replace(t, so)
    L = ctypes.CDLL(so); P, I = ctypes.c_void_p, ctypes.c_int64; L.gn.argtypes = [P, ctypes.c_int, I, I, I, I, ctypes.c_float, P, ctypes.c_int, P, P, P, P]; L.in16.argtypes = [P, I, I, I, ctypes.c_float, P, P, P, P, P]; return L

def group_norm(x, G, w, b, eps):
    B, C = x.shape[:2]; D = x[0, 0].numel()
    if C // G * D < 512 or x.numel() >= 2 ** 31 or not x.is_cuda or not x.is_contiguous() or w is None: return F.group_norm(x, G, w, b, eps)
    if x.dtype != torch.bfloat16: x = x.float()
    y = torch.empty(x.shape, device=x.device); t = torch.empty(B * G * 1536 + 2 * B * C, device=x.device)
    e = L.gn(torch.cuda.current_stream().cuda_stream, MODE, B, C, D, G, eps, x.data_ptr(), x.dtype == torch.bfloat16, w.data_ptr(), b.data_ptr(), y.data_ptr(), t.data_ptr()); assert e == 0, e; return y

def instance_norm(x, w, b, eps):
    """only bfloat16, where PyTorch uses its own kernels; in float16 and float32 it may call NVIDIA's closed library, which this can't copy"""
    B, C = x.shape[:2]; D = x[0, 0].numel()
    if D <= 256 or x.numel() >= 2 ** 31 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or w is None: return F.instance_norm(x, weight=w, bias=b, eps=eps)
    y = torch.empty_like(x); t = torch.empty(B * C * 1538, device=x.device)
    e = L.in16(torch.cuda.current_stream().cuda_stream, B, C, D, eps, x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(), t.data_ptr()); assert e == 0, e; return y

def test(say=False):
    """equal bytes on random numbers in shapes like the readers' own; tries PyTorch's known ways of rounding until one fits. Another machine may need another one"""
    global MODE
    g = torch.Generator('cuda').manual_seed(0); r = lambda *s: torch.randn(*s, device='cuda', generator=g); X = []; ok = False; same = lambda a, b: round(float((a == b).float().mean()), 4)
    for B, C, G, sh in ((2, 16, 16, (16, 128, 128)), (2, 48, 16, (8, 96, 96)), (1, 24, 12, (128, 128)), (2, 64, 8, (21, 24, 24)), (2, 512, 16, (12, 12))):
        x = ((r(B, C, *sh) * 3 + r(B, C, *[1] * len(sh))).bfloat16()).float(); w, b = r(C), r(C); X.append((x, G, w, b, F.group_norm(x, G, w, b, 1e-5)))
    for MODE in range(8):
        s = [same(group_norm(x, G, w, b, 1e-5), y) for x, G, w, b, y in X]
        if say: print('norms: mode', MODE, 'share of equal numbers', s, flush=True)
        if min(s) == 1 and all(torch.equal(group_norm(v, G, w, b, 1e-5), y) for x, G, w, b, y in X for v in (x, x.bfloat16())): ok = True; break
    if say and not ok:                                         # where it goes wrong: with gamma 1 and beta 0 only the running sums count
        for x, G, w, b, y in X[:2]:
            B, C = x.shape[:2]; D = x[0, 0].numel(); o, z = torch.ones(C, device='cuda'), torch.zeros(C, device='cuda'); _, m, s = torch.native_group_norm(x, o, z, B, C, D, G, 1e-5)
            for MODE in (0, 1): t = torch.empty(B * G * 1536 + 2 * B * C, device='cuda'); q = torch.empty_like(x); L.gn(torch.cuda.current_stream().cuda_stream, MODE, B, C, D, G, 1e-5, x.data_ptr(), 0, o.data_ptr(), z.data_ptr(), q.data_ptr(), t.data_ptr()); torch.cuda.synchronize(); a = t[B * G * 1536:][:B * C].view(B * G, -1)[:, 0]; print('norms: mode', MODE, 'shape', tuple(x.shape), 'equal 1/spread', int((a == s.reshape(-1)).sum()), 'of', B * G, flush=True)
    for B, C, sh in ((2, 16, (17, 128, 128)), (2, 64, (96, 96)), (1, 128, (17, 31))):
        x = (r(B, C, *sh) * 3 + r(B, C, *[1] * len(sh))).bfloat16(); w, b = r(C), r(C); ok &= torch.equal(F.instance_norm(x, weight=w, bias=b, eps=1e-5), instance_norm(x, w, b, 1e-5))
    return ok

def use(model):
    """True if the fast normalisation is in place, False if the model was left alone"""
    try: _lib(); ok = test()
    except Exception as e: print('norms: not used,', type(e).__name__, e, flush=True); return False
    if not ok: test(True); print('norms: not used, numbers differ on this machine', flush=True); return False
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)): [setattr(p, 'data', p.data.bfloat16()) for p in (m.weight, m.bias) if p is not None]      # autocast would do this again for every pair of squares
        if isinstance(m, nn.GroupNorm): m.forward = (lambda x, m=m: group_norm(x, m.num_groups, m.weight, m.bias, m.eps))
        elif isinstance(m, (nn.InstanceNorm2d, nn.InstanceNorm3d)) and m.affine and not m.track_running_stats: m.forward = (lambda x, m=m: instance_norm(x, m.weight, m.bias, m.eps))
    return True

G = np.arange(256, dtype=np.float32)

class _Zero(nn.Module):
    def forward(s, f): return f.new_zeros(len(f), 1)

def load(path=None, fast=True):
    m = load_reader(path or os.environ.get('V5PT', '/tmp/v5box/reader-v5.pt'))
    if fast:
        for a in (m.focus_volumetric, m.focus_planar): a.pol_head = _Zero()      # 'which side is up' is worked out but never used in a map
        use(m)
    return m

PT = np.percentile(np.repeat(G, np.arange(256)), [1, 99]).dtype.type          # the type numpy answers in: part of the numbers
def _mid(v, c):
    """np.median of the sorted values v, each taken c times"""
    e = np.cumsum(c); n = int(e[-1]); b = v[np.searchsorted(e, n // 2, side='right')]; return b if n & 1 else np.mean(np.array([v[np.searchsorted(e, n // 2 - 1, side='right')], b]))
def _cut(c, p):
    """np.percentile (its linear way) of the shades, each taken c times"""
    e = np.cumsum(c); n = int(e[-1]); i = p * (n - 1); k = int(np.floor(i)); a, b = (G[np.searchsorted(e, min(k + d, n - 1), side='right')] for d in (0, 1)); t = np.float64(i - k); d = b - a; return PT(a + d * t if t < .5 else b - d * (1 - t))
def _table(cnt):
    """the 256 shades infer.normalise gives a square whose [::23] sample has these counts, from its own lines, worked out from the counts; None when it needs the standard deviation"""
    masked = int(cnt[1:].sum()) >= 64; c = cnt.copy()
    if masked: c[0] = 0
    lo, hi = _cut(c, .01), _cut(c, .99); v = np.clip(G, lo, hi); med = _mid(v, c); d = np.abs(v - med); o = np.argsort(d, kind='stable'); scale = 1.4826 * _mid(d[o], c[o])
    if not scale > 1e-6: return None
    out = (v - med) / scale
    if masked: out[G <= 0] = 0
    return out.astype(np.float32)

class Graphs:
    """The whole computation for one pair recorded once per stream (CUDA graphs) and then replayed with a single call, so the card doesn't wait for Python. Same kernels, same numbers.
       g = S.Graphs(m, ns=4);  ink, focus = g.read(layers)            # keep g for the next sheet; recording takes a few seconds"""
    @torch.inference_mode()
    def __init__(s, model, ns=4, bs=2, layers=21):
        s.m, s.ns, s.bs, T = model, ns, bs, I.TILE; s.win = torch.from_numpy(I._window()).cuda(); s.L = []; n = torch.cuda.memory_stats().get('num_ooms', 0)
        for _ in range(ns):
            q = torch.cuda.Stream(); x = torch.zeros((bs, 1, layers, T, T), device='cuda'); x.normal_()
            with torch.cuda.stream(q):
                for _ in range(2): s.f(x)
            torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=q): y = s.f(x)
            s.L.append((q, x, g, y))
        torch.cuda.synchronize(); assert torch.cuda.memory_stats().get('num_ooms', 0) == n, 'the card was full while recording: NVIDIA may have taken another way, start again'
    def f(s, x):
        with I._amp('cuda'): logit, off = s.m(x)
        return torch.sigmoid(logit.float())[:, 0] * s.win, off.float()[:, 0] * s.win
    def run(s, i, x):
        q, x0, g, (p, o) = s.L[i % s.ns]
        if len(x) != s.bs: return s.f(x)                       # an odd last square, as before
        x0.copy_(x); g.replay(); return p.clone(), o.clone()
    def read(s, stack, reverse=False): return read(s.m, stack, reverse, bs=s.bs, ns=s.ns, run=s)
    def many(s, stacks, **k): return many(s.m, stacks, run=s, bs=s.bs, ns=s.ns, **k)

def _counts(v, P, T):
    """how often each shade stands in every 23rd voxel of each square: all squares in one go"""
    p = torch.arange(0, v.shape[0] * T * T, 23, device=v.device); z, y, x = p // (T * T), p // T % T, p % T; q = torch.tensor(P, device=v.device); f = v.reshape(-1); h, w = v.shape[1:]; R = []
    for a in range(0, len(q), 32): b = q[a:a + 32]; i = (z * h + y)[None] * w + x[None] + (b[:, :1] * w + b[:, 1:]); R.append(torch.bincount((f[i].long() + 256 * torch.arange(len(b), device=v.device)[:, None]).reshape(-1), minlength=256 * len(b)).view(-1, 256))
    return torch.cat(R).cpu().numpy()

@torch.inference_mode()
def prepare(stack, reverse=False, overlap=.5, device='cuda'):
    """All that comes before the network: layers onto the card, which squares to draw, the brightness tables. Can run in another thread, on a stream of its own, while the card draws an earlier piece"""
    T = I.TILE; s = np.ascontiguousarray(I.centre_layers(stack[::-1] if reverse else stack)); _, h, w = s.shape; d = dict(s=s, h=h, w=w, P=[], small=min(h, w) < T)
    if d['small']: return d
    st = max(32, int(round(T * (1 - overlap)))); v = torch.from_numpy(s).to(device); hit = (v != 0).any(0); P = [(y, x) for y in I._starts(h, st) for x in I._starts(w, st)]
    ok = torch.stack([hit[y:y + T, x:x + T].any() for y, x in P]).cpu().numpy(); d['P'] = P = [p for p, o in zip(P, ok) if o]
    if not P: return d
    L = [_table(c) for c in _counts(v, P, T)]; d['odd'] = {i for i, l in enumerate(L) if l is None}; d['v'] = v; d['win'] = torch.from_numpy(I._window()).to(device)
    d['L'] = torch.from_numpy(np.stack([np.zeros(256, np.float32) if l is None else l for l in L])).to(device); torch.cuda.current_stream().synchronize(); return d

@torch.inference_mode()
def go(model, d, bs=2, device='cuda', ns=None, run=None):
    """hands a prepared piece to the card -> [ink, focus] on the card, not waited for. Keep d until the result has been fetched"""
    ns = ns or int(os.environ.get('V5STREAMS', '1')); T = I.TILE; P, odd, L, v, s, win = (d[k] for k in ('P', 'odd', 'L', 'v', 's', 'win')); ink, dz, wt = (torch.zeros((d['h'], d['w']), device=device) for _ in range(3))
    main = torch.cuda.current_stream(); Q = [l[0] for l in run.L] if run else [torch.cuda.Stream() for _ in range(ns)] if ns > 1 else [main]
    for q in Q: q.wait_stream(main)
    for k in range(0, len(P), bs):
        b = P[k:k + bs]
        def step():
            x_in = torch.stack([torch.from_numpy(I.normalise(s[:, y:y + T, x:x + T])).to(device) if k + j in odd else L[k + j][v[:, y:y + T, x:x + T].int()] for j, (y, x) in enumerate(b)])[:, None]
            if run: return run.run(k // bs, x_in)
            with I._amp(device): logit, off = model(x_in)
            return torch.sigmoid(logit.float())[:, 0] * win, off.float()[:, 0] * win
        q = Q[k // bs % len(Q)]
        with torch.cuda.stream(q): p, o = whole(step)
        if q is not main: main.wait_stream(q); p.record_stream(main); o.record_stream(main)      # added up in the old order
        for j, (y, x) in enumerate(b): ink[y:y + T, x:x + T] += p[j]; dz[y:y + T, x:x + T] += o[j]; wt[y:y + T, x:x + T] += win
    wt = wt.clamp_min(1e-6); return torch.stack([ink / wt, dz / wt])

@torch.inference_mode()
def read(model, stack, reverse=False, overlap=.5, bs=2, device='cuda', ns=None, run=None):
    """(layers, H, W) bytes -> ink 0 to 1, focus offset in layers. bs is part of the version: 1, 2 and 6 squares at a time give different last digits. ns pairs are under way at once, each on a stream of its own: that changes no number"""
    d = prepare(stack, reverse, overlap, device)
    if d['small']: return I.read_slab(model, stack, reverse=reverse, overlap=overlap, batch_size=bs, device=device)
    if not d['P']: z = np.zeros((d['h'], d['w']), np.float32); return z, z.copy()
    r = go(model, d, bs, device, ns, run).cpu().numpy(); return r[0], r[1]

def many(model, stacks, run=None, bs=2, ns=None, threads=3, ahead=4):
    """Pieces one after another without a wait between them. stacks: functions that give the layers (a file is read only when its turn is near). Yields (number, layers, (ink, focus) of the front, (ink, focus) of the back) in order.
       While the card draws one piece, other threads read and prepare the next ones and fetch the finished ones"""
    from concurrent.futures import ThreadPoolExecutor
    import collections
    pool = ThreadPoolExecutor(threads); fetch = ThreadPoolExecutor(1); W = collections.deque(); D = collections.deque(); todo = iter(enumerate(stacks)); main = torch.cuda.current_stream()
    def ready(f, q):
        v = f()
        with torch.cuda.stream(q): return v, prepare(v), prepare(v, True)
    def get(i, v, ds, rs, e):
        e.synchronize(); o = []
        with torch.cuda.stream(side):
            for rev, d, r in zip((False, True), ds, rs):
                if r is not None: r = r.cpu().numpy(); o.append((r[0], r[1]))
                elif d['small']: o.append(I.read_slab(model, v, reverse=rev, overlap=.5, batch_size=bs, device='cuda'))
                else: z = np.zeros((d['h'], d['w']), np.float32); o.append((z, z.copy()))
        return i, v, o[0], o[1]
    side = torch.cuda.Stream(); S = [torch.cuda.Stream() for _ in range(ahead)]
    def more():
        while len(W) < ahead:
            n = next(todo, None)
            if n is None: return
            W.append((n[0], pool.submit(ready, n[1], S[n[0] % ahead])))
    more()
    while W or D:
        while W and len(D) < 2:
            i, j = W.popleft(); more(); v, a, b = j.result(); rs = [None if d['small'] or not d['P'] else go(model, d, bs, 'cuda', ns, run) for d in (a, b)]; D.append(fetch.submit(get, i, v, (a, b), rs, main.record_event())); del v, a, b, rs
        yield D.popleft().result()
    pool.shutdown(); fetch.shutdown()
