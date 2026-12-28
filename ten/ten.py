"""Reader V5 and Reader V3, second writing (steps: ten.cu). Same weights, same sums in exact arithmetic; last digits differ, because numbers are added in another order and rounded less often.
Depth layers lie side by side as channels wherever that lets the card's own convolutions run at full speed; averages are whole-number sums, finished inside the next step.
    n = Ten(reader); ink_logit, offset, over = n(x)      # x: (squares, 1, 21, 384, 384); over: not 0 for a square with a number too large for the whole-number sums, to be drawn the old way
    p = Planar(weights, half=True); logit, over = p(x17)             # Reader V3: (squares, 1, 17, 384, 384)"""
import ctypes, os, subprocess, tempfile, zlib, torch, torch.nn.functional as F
from lanes import lanes, heads, firsts
from start import alone_table, two_table
from begin import pieces, firstz, deepz, downz, headz, deepm, headm
from up import stat, joined
from down import lens, shrink
import small as small_, focus as focus_, middle as middle_, sizes as sizes_, page as page_, rise as rise_, first_stage as first_
from deep import deep_weights
HERE = os.path.dirname(os.path.abspath(__file__)); L = L2 = L3 = L4 = L5 = L6 = L7 = L8 = L9 = LM = LD = LP = LR = LW = None; CL = {4: torch.channels_last, 5: torch.channels_last_3d}
KITS = {'ten': ('base.h', 'ten.cu'), 'flow': ('base.h', 'unit.h', 'flow.cu'), 'start': ('base.h', 'unit.h', 'start.cu'), 'begin': ('base.h', 'unit.h', 'begin.cu'), 'up': ('base.h', 'unit.h', 'up.cu'), 'down': ('base.h', 'unit.h', 'down.cu'), 'small': ('base.h', 'unit.h', 'again.h', 'small.cu'), 'focus': ('base.h', 'unit.h', 'focus.cu'), 'sizes': ('base.h', 'unit.h', 'sizes.cu'), 'middle': ('base.h', 'unit.h', 'again.h', 'middle.cu'), 'deep': ('base.h', 'unit.h', 'deep.cu'), 'page': ('base.h', 'unit.h', 'page.cu'), 'rise': ('base.h', 'unit.h', 'again.h', 'rise.cu'), 'wide': ('base.h', 'unit.h', 'wide.cu')}            # library: its sources; all but the first are for Blackwell cards
def ready(cu, arch):
    """a library compiled once from these very sources: a ready-made one beside this file is used if its name carries their checksum"""
    src = ''.join(open(f'{HERE}/{n}').read() for n in KITS[cu]); name = f'{cu}_{arch}_{zlib.crc32(src.encode()):08x}.so'; tmp = os.environ.get('NORMS_DIR', tempfile.gettempdir()); so = next((p for p in (f'{HERE}/{name}', f'{tmp}/{name}') if os.path.exists(p)), None)
    if so is None:
        so = f'{tmp}/{name}'; nvcc = next(p for p in (os.environ.get('NVCC', ''), '/usr/local/cuda/bin/nvcc') if p and os.path.exists(p)); r = subprocess.run([nvcc, '-O3', '-std=c++17', '-shared', '-Xcompiler', '-fPIC', '-gencode', f'arch=compute_{arch},code=sm_{arch}', f'{HERE}/{cu}.cu', '-o', f'{so}.{os.getpid()}'], capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr[-2000:])
        os.replace(f'{so}.{os.getpid()}', so)
    return ctypes.CDLL(so)
def lib():
    """the steps (ten.cu), and on Blackwell cards: the wide layers in one flow (flow.cu; 96 and 256 channels deep: deep.cu; the flat ones with 128 and 256 channels in float16: wide.cu), the start of the planar net up to its second stage (start.cu), parts of the first level (begin.cu), the way up (up.cu), convolutions with step 2 (down.cu), the small grids (small.cu), the middle and the end of the focus nets (middle.cu, focus.cu), the 320-channel layers, the way up and the end of the planar net (page.cu, rise.cu, sizes.cu)"""
    global L, L2, L3, L4, L5, L6, L7, L8, L9, LM, LD, LP, LR, LW
    if L is not None: return L
    c = torch.cuda.get_device_capability(); P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    if c == (10, 3):
        L2, L3, L4, L5, L6, L7, L8, L9, LM, LD, LP, LR, LW = (ready(n, '103a') for n in ('flow', 'start', 'begin', 'up', 'down', 'small', 'focus', 'sizes', 'middle', 'deep', 'page', 'rise', 'wide')); page_.setup(LP); rise_.setup(LR); LD.deepx.argtypes = [P] + [i] * 12 + [f] + [P] * 11; middle_.setup(LM); small_.setup(L7); focus_.setup(L8); L9.lastx.argtypes = [P] + [i] * 5 + [f] + [P] * 5 + [f, P]; L9.risex.argtypes = [P] + [i] * 7 + [f] + [P] * 11; L6.stem5x.argtypes = [P] + [i] * 6 + [P] * 5; L6.downx.argtypes = [P] + [i] * 12 + [f] + [P] * 8; LW.widex.argtypes = L2.flowx.argtypes = [P] + [i] * 12 + [f] + [P] * 11; first_.types(L3); L3.alonex.argtypes = [P] + [i] * 6 + [P] * 4; L3.twox.argtypes = [P] + [i] * 8 + [f] + [P] * 8; L3.mixx.argtypes = [P] + [i] * 5 + [P, P, f, P, P, P, f, P]
        L4.stemx.argtypes = [P] + [i] * 5 + [P] * 4; L4.lookz2.argtypes = [P] + [i] * 5 + [f] + [P] * 10; L4.lookmid.argtypes = [P] + [i] * 4 + [P] * 5; L4.choosemid.argtypes = [P] + [i] * 4 + [f] + [P] * 12; L4.downy.argtypes = [P] + [i] * 5 + [P] * 5; L4.choosez.argtypes = [P] + [i] * 4 + [f] + [P] * 4 + [i] + [P] * 4 + [i] + [P] * 4
        L5.statsx.argtypes = [P] + [i] * 5 + [P] * 5; L5.joinx.argtypes = [P] + [i] * 9 + [f] * 2 + [P] * 14; L5.bentx.argtypes = [P] + [i] * 7 + [f] + [P] * 7; L5.headx.argtypes = [P] + [i] * 6 + [f] + [P] * 5 + [f, P]
        L4.choosey.argtypes = [P] + [i] * 7 + [P, P, P, P, i, f] + [P] * 5 + [i] + [P] * 9
    l = ready('ten', f'{c[0]}{c[1]}')
    l.gatherx.argtypes = [P] + [i] * 8 + [P, P, P, i, P, P, P]; l.applyx.argtypes = [P] + [i] * 15 + [f] + [P] * 7; l.lookx.argtypes = [P] + [i] * 7 + [P, P, P, i, f] + [P] * 7; l.choosex.argtypes = [P] + [i] * 7 + [P, P, P, P, i, f] + [P] * 5 + [i] + [P] * 9; l.firstx.argtypes = [P] + [i] * 14 + [f] + [P] * 8; l.largerx.argtypes = [P] + [i] * 6 + [P] * 6
    l.flatx.argtypes = [P] + [i] * 5 + [P, P, f, P, P, P, f, P]; l.shapex.argtypes = [P] + [i] * 4 + [P, P]; l.columnsx.argtypes = [P] + [i] * 8 + [P] * 3; l.shufflex.argtypes = [P] + [i] * 6 + [P] * 4; L = l; return l
class Stack:
    """B squares of D layers with C channels, m layers side by side in every picture (a layer z is part z%m of picture z//m; layers from D on are padding)"""
    __slots__ = 't B D C m'.split()
    def __init__(s, t, B, D, C, m): s.t, s.B, s.D, s.C, s.m = t, B, D, C, m
    H = property(lambda s: s.t.shape[-2]); W = property(lambda s: s.t.shape[-1]); imgs = property(lambda s: -(-s.D // s.m)); HW = property(lambda s: s.t.shape[-2] * s.t.shape[-1])
class Conv:
    """a convolution of layers (w: out, in, depth, height, width) done flat: g layers of the answer side by side, with all their input layers side by side as channels. g=0: in one picture; g='3d': the card's own 3D convolution"""
    def __init__(s, o, w, D, g, step=1, pad=1, st=1, p=1, dil=1):
        w = w.detach().float(); Co, Ci, kd, kh, kw = w.shape; s.Do = (D + 2 * pad - kd) // step + 1; s.Co, s.Ci, s.D, s.kind, s.a = Co, Ci, D, g, dict(stride=st, padding=p, dilation=dil)
        if g == '3d': s.w = o.cw(w); s.a = dict(stride=(step, st, st), padding=(pad, p, p), dilation=(1, dil, dil)); s.L, s.step, s.pad, s.imgs, s.m = 1, 1, 0, D, 1; return
        if g == 0 or g >= s.Do: s.L, s.step, s.pad, s.imgs, s.m, off = D, D, 0, 1, s.Do, pad
        else: s.L, s.step, s.pad, s.imgs, s.m, off = (g - 1) * step + kd, g * step, pad, -(-s.Do // g), g, 0
        W = torch.zeros((s.m * Co, s.L * Ci, kh, kw), device=w.device)
        for e in range(s.m):
            for k in range(kd):
                l = e * step + k - off
                if 0 <= l < s.L: W[e * Co:(e + 1) * Co, l * Ci:(l + 1) * Ci] = w[:, :, k]
        s.w = o.cw(W)
    def room(s, o, B, H, W): return o.new(B, s.Ci, s.D, H, W) if s.kind == '3d' else o.new(B * s.imgs, s.w.shape[1], H, W)
    def __call__(s, x, B): return Stack((F.conv3d if s.kind == '3d' else F.conv2d)(x, s.w, None, **s.a), B, s.Do, s.Co, s.m)
class Wide:
    """a wide 3x3 (or 3x3x3) convolution for the flow: its weights as the matrix unit wants them. act: 1 SiLU, 2 LeakyReLU; groups: of the averages before and behind it (channels a group is all that matters here)"""
    PARTS = {256: 128, 320: 160}
    def __init__(s, o, w, D, act):
        w = o.low(w); w = w if w.dim() == 5 else w[:, :, None]; s.CO, s.C, s.kd = CO, C, KD = w.shape[:3]; s.D, s.act = D, act; N = s.PARTS.get(CO, CO); CI = (C + 15) // 16; W = torch.zeros((CO, CI * 16, KD, 9), dtype=w.dtype, device=w.device); W[:, :C] = w.reshape(CO, C, KD, 9); W = W.view(CO // N, N, CI, 2, 8, KD, 9)
        s.step, s.other = L2.flowx, None
        if (CO, C, KD, D, act) in ((96, 96, 3, 4, 1), (256, 256, 3, 2, 1)): s.step, s.V = LD.deepx, deep_weights(w).contiguous().cuda(); return
        rk = L2.flowx(None, o.half, act, 0, 1, 384, 384, D, C, CO, KD, 1, CO // N, 1e-5, *[None] * 11); assert rk in (1, 3), ('no flow for', CO, C, KD, D, act, rk); s.V = (W.permute(0, 2, 5, 6, 3, 1, 4) if rk == 1 else W.flip(5).permute(0, 2, 6, 3, 5, 1, 4)).contiguous().cuda()
        if o.half and CO == C in (128, 256) and (KD, D) == (1, 1):              # flat ones in float16 have a step of their own; it says how it wants the weights (1: as flowx, 5: all 256 answers in one part), and -1 to a call it can't do: then flowx does it
            rk = LW.widex(None, 1, act, 0, 1, 96, 96, 1, C, C, 1, 1, C // 16 if act == 1 else C, 1e-5, *[None] * 11)
            if rk > 0: assert rk in (1, 5), rk; s.other = (s.step, s.V); s.step, s.V = LW.widex, s.V if rk == 1 else W.view(1, C, CI, 2, 8, KD, 9).permute(0, 2, 5, 6, 3, 1, 4).contiguous().cuda()
class Sheets:
    """B squares of D single layers with C channels in blocks of 16 channels, each a whole picture"""
    __slots__ = 't B D C H W'.split()
    def __init__(s, o, B, D, C, H, W, t=None): s.t, s.B, s.D, s.C, s.H, s.W = torch.empty((B * D, (C + 15) // 16, H, W, 16), device='cuda', dtype=o.dt) if t is None else t, B, D, C, H, W; assert s.t.shape == (B * D, (C + 15) // 16, H, W, 16) and s.t.dtype == o.dt, s.t.shape
class Steps:
    def __init__(s, half): s.half, s.dt = int(half), torch.float16 if half else torch.bfloat16; lib()
    q = property(lambda s: torch.cuda.current_stream().cuda_stream)
    def new(s, *shape): return torch.empty(shape, device='cuda', dtype=s.dt, memory_format=CL[len(shape)])
    def low(s, w): return w.detach().to(s.dt)
    def cw(s, w): return s.low(w).to(memory_format=CL[w.dim()]).contiguous(memory_format=CL[w.dim()])
    def cl(s, x): return x.to(s.dt).contiguous(memory_format=CL[x.dim()])
    def f32(s, b): return b.detach().float().contiguous()
    def start(s, B, other=None):
        """one table for all whole-number sums of a pass, cleared once; and a mark for every square with a number too large"""
        s.book, s.at, s.over = (torch.zeros(B * 65536, dtype=torch.int64, device='cuda'), [0], torch.zeros(2 * B, dtype=torch.int32, device='cuda')) if other is None else (other.book, other.at, other.over)
    def sums(s, B, G): a = s.at[0]; s.at[0] += B * G * 3; assert s.at[0] <= s.book.numel(); return s.book.data_ptr() + 8 * a
    def lies(s, x): return x.t.dtype == s.dt and x.t.is_contiguous(memory_format=CL[x.t.dim()]) and x.t.numel() == x.B * x.imgs * x.m * x.C * x.HW
    def nrm(s, n): return (getattr(n, 'num_groups', None) or n.num_features, s.f32(n.weight), s.f32(n.bias), n.eps)
    def gather(s, x, n, r=None, bias=None, deep=None):
        """averages of x, or of x + r (then the sum comes back). bias: one number a channel the convolution before left out; deep: one a depth and channel"""
        G = n[0]; S = x if r is None else Stack(s.new(*x.t.shape), x.B, x.D, x.C, x.m); P = s.sums(x.B, G); b = bias if deep is None else deep; assert s.lies(x) and (r is None or (s.lies(r) and (x.B, x.D, x.C, x.m, x.H, x.W) == (r.B, r.D, r.C, r.m, r.H, r.W)))
        e = L.gatherx(s.q, s.half, x.B, x.HW, x.C, x.m, x.imgs, x.D, G, x.t.data_ptr(), None if r is None else r.t.data_ptr(), None if r is None else S.t.data_ptr(), 2 if deep is not None else int(bias is not None), None if b is None else b.data_ptr(), P, s.over.data_ptr()); assert e == 0, e; return S, P
    def apply(s, x, P, n, act, to=None, out=None, off=0, r=None, cb=None):
        """average and bend, laid down for the convolution `to` (or as it lay), or into channels off.. of `out`"""
        G, g, b, eps = n
        if to is not None: y = to.room(s, x.B, x.H, x.W) if out is None else out; L_, st, pd, im, wd = to.L, to.step, to.pad, to.imgs, (to.Ci if to.kind == '3d' else to.w.shape[1])
        else: y = s.new(*x.t.shape) if out is None else out; L_, st, pd, im, wd = x.m, x.m, 0, x.imgs, (x.C * x.m if out is None else out.shape[1])
        e = L.applyx(s.q, s.half, act, x.B, x.HW, x.C, x.m, x.imgs, x.D, L_, st, pd, im, wd, off, G, eps, g.data_ptr(), b.data_ptr(), None if cb is None else cb.data_ptr(), x.t.data_ptr(), None if r is None else r.t.data_ptr(), P, y.data_ptr()); assert e == 0, e; return y
    def flow(s, f, x, P, n, nb, S=None, r=None, last=False, ulast=False):
        """the convolution f of x, averaged with P by the norm n and bent (without P: as it is), r added before the bend, S added to the answer -> the answer, its averages for the norm nb, and with r the bent numbers. last, ulast: the answer, the bent numbers with their channels side by side"""
        B, D, H, W = x.B, x.D, x.H, x.W; blk = lambda q: isinstance(q, Sheets); two = lambda q: q is not None and not blk(q) and q.m == 2; ptr = lambda q: None if q is None else q.t.data_ptr(); Y = Stack(s.new(B * D, f.CO, H, W), B, D, f.CO, 1) if last else Sheets(s, B, D, f.CO, H, W); U = None if r is None else Stack(s.new(B * D, f.C, H, W), B, D, f.C, 1) if ulast else Sheets(s, B, D, f.C, H, W)
        for q in (x, r, S): assert q is None or blk(q) or (s.lies(q) and q.m in (1, 2)), 'layout'
        assert D == f.D and x.C == f.C; way = 256 * blk(x) + 512 * blk(r) + 1024 * (not ulast) + 2048 * blk(S) + 4096 * (not last) + 8192 * two(x) + 16384 * two(S); G, g, b, eps = n if P is not None else (1, None, None, 1e-5); Q = s.sums(B, nb[0])
        do = lambda step, V: step(s.q, s.half, f.act if P is not None else 0, way, B, H, W, D, f.C, f.CO, f.kd, G, nb[0], eps, None if g is None else g.data_ptr(), None if b is None else b.data_ptr(), ptr(x), ptr(r), P, V.data_ptr(), ptr(S), ptr(Y), ptr(U), Q, s.over.data_ptr()); e = do(f.step, f.V); e = do(*f.other) if e == -1 and f.other else e; assert e == 0, e; return (Y, Q) if r is None else (Y, Q, U)
    def chain(s, x, P, blocks, nb):
        """residual blocks, each two convolutions and what goes past them, all in flows -> their sum and its averages for the norm nb"""
        for i, (n1, f1, n2, f2) in enumerate(blocks): end = i + 1 == len(blocks); y, Q = s.flow(f1, x, P, n1, n2); x, P = s.flow(f2, y, Q, n2, nb if end else blocks[i + 1][0], S=x, last=end)
        return x, P
    def down(s, x, P, n, V, CO, nb, sd=1, last=False):
        """x averaged and bent through a convolution with step 2 in the plane (and sd in the depth), on the matrix unit -> the answer and its averages for the norm nb"""
        B, D, C, H, W, Do = x.B, x.D, x.C, x.H // 2, x.W // 2, x.D // sd; blk = isinstance(x, Sheets); assert blk or (s.lies(x) and x.m == 1), 'layout'; Y = Stack(s.new(B * Do, CO, H, W), B, Do, CO, 1) if last else Sheets(s, B, Do, CO, H, W); Q = s.sums(B, nb[0]); G, g, b, eps = n
        e = L6.downx(s.q, s.half, blk + 2 * (not last), 0, B, H, W, D, C, CO, sd, G, nb[0], eps, g.data_ptr(), b.data_ptr(), x.t.data_ptr(), P, V.data_ptr(), Y.t.data_ptr(), Q, s.over.data_ptr()); assert e == 0, e; return Y, Q
    def as2(s, x): return Stack(x, len(x), 1, x.shape[1], 1)
    def bend(s, x, n, act, bias=None, r=None): """a flat picture: averages, bend"""; x = s.as2(x); x, P = s.gather(x, n, bias=bias); return s.apply(x, P, n, act, cb=bias, r=None if r is None else s.as2(r))
    def columns(s, x, z0, DO, dz=None, out=None):
        """layers z0.. of x (or moved by dz) side by side: a zero, the layers, zeros, 24 numbers a place, as `first` wants its input"""
        B, D, H, W = x.shape; y = s.new(B, 24, H, W) if out is None else out; e = L.columnsx(s.q, s.half, B, D, H * W, z0, DO, 24, 1, x.data_ptr(), None if dz is None else dz.data_ptr(), y.data_ptr()); assert e == 0, e; return y
    def tab(s, w): return firsts(s.low(w).cpu()[:, 0]).contiguous().cuda()
    def first(s, x, V, D, n, act=0, to=None):
        """the first convolution (1 number a place and layer in, 16 out). Without `to` only its averages; then, with them in n = (norm, averages), once more, bent and laid down for the convolution `to`"""
        k = int(V.shape[0] == 7); B, _, H, W = x.shape; H, W = H >> k, W >> k; (G, g, b, eps), P = n if to else (n, None); y = to.room(s, B, H, W) if to else None; Q = None if to else s.sums(B, G); a = (to.L, to.step, to.pad, to.imgs, to.w.shape[1]) if to else (1, 1, 0, 1, 16); assert x.is_contiguous(memory_format=CL[4]) and x.shape[1] == 24
        e = L.firstx(s.q, s.half, k, 2 if to else 0, act, B, H, W, D, *a, G, eps, g.data_ptr(), b.data_ptr(), x.data_ptr(), V.data_ptr(), P, Q, None if y is None else y.data_ptr(), s.over.data_ptr()); assert e == 0, e; return y if to else Q
class Ten(Steps):
    CFG = dict(e2=2, d3=1, e3='3d', d4=0, e4=0, d5=0, f1=3, f2=3, f3=3, f5='3d', k=2)
    @torch.inference_mode()
    def __init__(s, m, half=True, flow=True, **cfg):
        super().__init__(half); s.fl = flow = bool(flow and L2 is not None); assert set(cfg) <= set(s.CFG), cfg; v = m.volumetric; n = s.nrm; c = s.c = {**s.CFG, **cfg}; C = lambda q, D, g, **k: Conv(s, q.weight, D, g, **k)
        res = lambda bs, D, g: [(n(b.net[0]), Wide(s, b.net[2].weight, D, 1), n(b.net[3]), Wide(s, b.net[6].weight, D, 1)) if flow else (n(b.net[0]), C(b.net[2], D, g), n(b.net[3]), C(b.net[6], D, g)) for b in bs]; flat = lambda q: s.cw(q.weight); s.res2 = lambda bs: [(n(b.net[0]), Wide(s, b.net[2].weight, 1, 1), n(b.net[3]), Wide(s, b.net[6].weight, 1, 1)) if flow else (n(b.net[0]), flat(b.net[2]), n(b.net[3]), flat(b.net[6])) for b in bs]; wide = lambda bs: [(flat(b.dw), None if b.dw.bias is None else s.f32(s.low(b.dw.bias)), n(b.norm), flat(b.pw1), s.low(b.pw1.bias), flat(b.pw2), s.low(b.pw2.bias), s.f32(b.gamma)) for b in bs]
        s.stem = s.tab(v.stem3d[0].weight); s.n1 = n(v.stem3d[1]); s.d2 = C(v.down2, 16, 2, step=2, st=2); s.v1, s.v2 = (firstz(s.low(v.stem3d[0].weight).cpu()[:, 0]).cuda(), downz(s.low(v.down2.weight).cpu()).cuda()) if flow else (None, None); s.e2, s.e3, s.e4 = res(v.enc2, 8, c['e2']), res(v.enc3, 4, c['e3']), res(v.enc4, 2, c['e4']); s.d3, s.d4 = ((n(q[0]), C(q[2], D, g, step=2, st=2)) for q, D, g in ((v.down3, 8, c['d3']), (v.down4, 4, 1 if flow else c['d4']))); s.v3, s.v4 = (shrink(s.low(q[2].weight).cpu(), 2).contiguous().cuda() if flow else None for q in (v.down3, v.down4)); s.d5 = (n(v.down5[0]), C(v.down5[2], 2, c['d5'], step=2, pad=0, st=2)); s.w5 = wide(v.enc5_2d); s.W5, s.W1 = (small_.blocks(s.w5), small_.blocks(wide(v.dec5.blocks))) if flow else (None, None); s.d6 = (flat(v.down6[0]), n(v.down6[1]))
        U = (v.dec5, v.dec4, v.dec3, v.dec2, v.dec1); s.u = []
        for i, q in enumerate(U):
            w = q.fuse[0].weight.detach().float(); K = (384, 256, 96, 48, 16)[i]; a, b = w[:, :-K], w[:, -K:]; s.u.append((s.cw(a), s.cw(b), n(q.fuse[1]), wide(q.blocks) if i == 0 else s.res2(q.blocks)))
        s.z = [s.pool(p, k, D, U[4 - k].fuse[0].weight.detach().float()) for k, (p, D) in enumerate(((v.zpool1, 16), (v.zpool2, 8), (v.zpool3, 4), (v.zpool4, 2)))]; s.hd = (n(v.head[0]), flat(v.head[2]), s.low(v.head[2].bias)); s.hv, s.hs = s.low(v.head[2].weight).float().flatten().contiguous(), float(s.low(v.head[2].bias).float()); s.f = [s.foc(a) for a in (m.focus_volumetric, m.focus_planar)]; s.ft, s.fm = ([focus_.tail(a) for a in s.f], [middle_.core(a) for a in s.f]) if flow else (None, None); s.p = Planar(m.planar, half, k=c['k'], flow=flow); s.wp, s.wv = m.w_plain, m.w_volumetric
    def pool(s, p, kind, D, fuse):
        """depth pooling: attention over the layers. The 1x1 behind it, and the first 1x1 of the way up on what it brings, are folded in"""
        a, b, q = p.attn_conv[0].weight.detach(), p.attn_conv[1], p.attn_conv[3]; M, C = a.shape[0], a.shape[1] - 2; w = s.low(a).float()[..., 0, 0].cpu(); z = torch.linspace(-1, 1, D); zc = z.to(s.dt); zz = (zc * zc).float(); zc = zc.float(); zb = torch.zeros(D, M)
        for d in range(D):
            for k in range(3):
                if 0 <= d + k - 1 < D: zb[d] += w[:, C, k] * zc[d + k - 1] + w[:, C + 1, k] * zz[d + k - 1]
        up = lambda t: t.contiguous().cuda(); pr = s.low(p.proj[0].weight).cpu().flatten(1); s1 = p.stats[3].weight.detach().float().flatten(1); s1b = p.stats[3].bias.detach().float(); wb = fuse[:, -C:].flatten(1); o = dict(kind=kind, C=C, M=M, D=D, zb=up(zb), n=s.nrm(b), h=up(heads(s.low(q.weight).cpu().flatten(1))), hb=up(s.low(q.bias).float().cpu()), q=up(lanes(torch.stack([pr[:, :C], pr[:, C:]]))), pn=s.nrm(p.proj[1]), s0=s.cw(p.stats[0].weight), sn=s.nrm(p.stats[1]), join=s.cw(torch.cat([wb, wb @ s1], 1)[..., None, None]), jb=up((wb @ s1b).cpu()))
        if s.fl: o['v0'], o['vj'], o['shift'] = up(stat(s.low(p.stats[0].weight))), up(joined(s.low(torch.cat([wb, wb @ s1], 1)))), up((wb @ s1b).float())
        if kind == 0 and s.fl: o['deep'], o['zc'], o['hz'], o['qz'] = up(deepz(s.low(a).cpu()[:, :C, :, 0, 0].permute(2, 0, 1))), zb.contiguous(), up(headz(s.low(q.weight).cpu().flatten(1))), up(pieces(pr))
        if kind in (1, 2) and s.fl: o['wm'], o['zc'], o['hm'], o['qm'] = up(deepm(s.low(a).cpu()[:, :C, :, 0, 0].permute(2, 0, 1))), zb.contiguous(), up(headm(s.low(q.weight).cpu().flatten(1))), up(pieces(pr))
        if kind < 3: o['w'] = up(lanes(s.low(a).cpu()[:, :C, :, 0, 0].permute(2, 0, 1)))
        else:
            o['conv'] = Conv(s, a[:, :C], D, 0, p=0)
            if s.fl: o['h'], o['q'] = up(s.low(q.weight).float().flatten(1)), up(pieces(pr))
        return o
    def look(s, x, p, P=None, n=None, to=None):
        """the averages of the depth convolution of a pooling. The first pooling gets the input and works the first convolution out itself; it also lays that down, bent, for the next convolution"""
        T = s.sums(x.B, p['n'][0])
        if p['kind'] in (1, 2) and s.fl: assert s.lies(x) and x.m == 1; e = L4.lookmid(s.q, s.half, p['kind'], x.B, x.HW, x.t.data_ptr(), p['wm'].data_ptr(), p['zc'].data_ptr(), T, s.over.data_ptr()); assert e == 0, e; return T, None
        y = to.room(s, x.B, x.H, x.W) if to else None; G, g, b, eps = n or (16, None, None, 1e-5); own = p['kind'] == 0; e = L.lookx(s.q, s.half, p['kind'], x.B, x.HW, x.m, x.imgs, x.W if own else 0, x.t.data_ptr(), s.stem.data_ptr() if own else None, P, G, eps, None if g is None else g.data_ptr(), None if b is None else b.data_ptr(), p['w'].data_ptr(), p['zb'].data_ptr(), T, None if y is None else y.data_ptr(), s.over.data_ptr()); assert e == 0, e; return T, y
    def zpool(s, x, p, T, P=None, n=None):
        """-> what the way up needs from this depth pooling, already through its first 1x1 convolution (a shift, p['jb'], still to be added)"""
        B, C, H, W = x.B, p['C'], x.H, x.W; N = None
        if p['kind'] == 3:
            y = x.t
            if x.m == 1:                                                        # both layers side by side for the convolution over them
                y = s.new(B, x.D * C, H, W)
                for d in range(x.D): y[:, d * C:(d + 1) * C] = x.t[d::x.D]
            N, T = s.gather(p['conv'](y, B), p['n'], deep=p['zb']); x = Stack(y, B, x.D, C, x.D)
        Y, Z, F_ = s.new(B, C, H, W), s.new(B, 16, H, W), torch.empty(B * H * W * 8, device='cuda'); Q = s.sums(B, p['pn'][0]); G, g, b, eps = n or (16, None, None, 1e-5); Gn, gn, bn, _ = p['n']; ptr = lambda t: None if t is None else t.data_ptr()
        if p['kind'] == 0 and s.fl: e = L4.choosez(s.q, s.half, B, H, W, p['n'][3], x.t.data_ptr(), p['deep'].data_ptr(), p['zc'].data_ptr(), T, Gn, gn.data_ptr(), bn.data_ptr(), p['hz'].data_ptr(), p['qz'].data_ptr(), p['pn'][0], Q, Y.data_ptr(), F_.data_ptr(), s.over.data_ptr()); assert e == 0, e
        elif p['kind'] in (1, 2) and s.fl: assert p['pn'][0] == 16; e = L4.choosemid(s.q, s.half, p['kind'], B, H * W, p['n'][3], x.t.data_ptr(), p['wm'].data_ptr(), p['zc'].data_ptr(), T, gn.data_ptr(), bn.data_ptr(), p['hm'].data_ptr(), p['qm'].data_ptr(), Q, Y.data_ptr(), F_.data_ptr(), s.over.data_ptr()); assert e == 0, e
        else: own = p['kind'] == 0; e = (L4.choosey if s.fl and p['kind'] == 3 else L.choosex)(s.q, s.half, p['kind'], B, H * W, x.m, x.imgs, W if own else 0, None if N is None else N.t.data_ptr(), x.t.data_ptr(), s.stem.data_ptr() if own else None, P, G, eps, ptr(g), ptr(b), ptr(p.get('w')), p['zb'].data_ptr(), T, Gn, gn.data_ptr(), bn.data_ptr(), p['h'].data_ptr(), p['hb'].data_ptr(), p['q'].data_ptr(), Q, Y.data_ptr(), F_.data_ptr(), s.over.data_ptr()); assert e == 0, e
        if s.fl: R = s.sums(B, p['sn'][0]); e = L5.statsx(s.q, s.half, B, H, W, p['sn'][0], F_.data_ptr(), p['v0'].data_ptr(), Z.data_ptr(), R, s.over.data_ptr()); assert e == 0, e; return Y, Q, Z, R
        e = L.shapex(s.q, s.half, B, H, W, F_.data_ptr(), Z.data_ptr()); assert e == 0, e; J = s.new(B, C + 16, H, W); s.apply(s.as2(Y), Q, p['pn'], 1, out=J); z, R = s.gather(s.as2(F.conv2d(Z, p['s0'], padding=1)), p['sn']); s.apply(z, R, p['sn'], 1, out=J, off=C); return F.conv2d(J, p['join'])
    def res(s, x, blocks):
        """-> x and what still has to be added to it"""
        y = None
        for n1, c1, n2, c2 in blocks: x, P = s.gather(x, n1, y); y = c1(s.apply(x, P, n1, 1, c1), x.B); y, P = s.gather(y, n2); y = c2(s.apply(y, P, n2, 1, c2), x.B)
        return x, y
    def flat2(s, x, blocks):
        x, y = s.as2(x), None
        for n1, w1, n2, w2 in blocks: x, P = s.gather(x, n1, y); y = s.bend(F.conv2d(s.apply(x, P, n1, 1), w1, padding=1), n2, 1); y = s.as2(F.conv2d(y, w2, padding=1))
        return x, y
    def wide(s, x, blocks):
        for dw, db, n, p1, b1, p2, b2, g in blocks: y = F.conv2d(s.cl(x), dw, None, padding=3, groups=len(dw)); y = F.gelu(F.conv2d(s.bend(y, n, 0, bias=db), p1, b1)); x = x.float() + g * F.conv2d(y, p2, b2).float()
        return s.cl(x)
    def larger(s, y, k, u, bias=None):
        """the way up: y through its half of the 1x1, twice as large, plus k (already through its half), averages, bend"""
        wa, wb, n, _ = u; a = F.conv2d(y, wa); B, C, h, w = a.shape; S = s.new(B, C, 2 * h, 2 * w); P = s.sums(B, n[0]); e = L.largerx(s.q, s.half, B, h, w, C, n[0], a.data_ptr(), k.data_ptr(), S.data_ptr(), None if bias is None else bias.data_ptr(), P, s.over.data_ptr()); assert e == 0, e; return s.apply(s.as2(S), P, n, 1)
    def rise(s, y, k, u, p, nb):
        """the way up in three steps on the matrix unit (up.cu): y through its half of the 1x1, twice as large, plus what the depth pooling brings, through its half; averages, bend, and the averages for the norm nb"""
        Y, Q, Z, R = k; a = F.conv2d(y, u[0]); n = u[2]; B, N, h, w = a.shape; H, W = 2 * h, 2 * w; S, O = s.new(B, N, H, W), s.new(B, N, H, W); P, P2 = s.sums(B, n[0]), s.sums(B, nb[0]); (Gy, gy, by, ey), (Gz, gz, bz, ez) = p['pn'], p['sn']; d = lambda t: t.data_ptr(); assert all(s.lies(s.as2(t)) for t in (a, Y, Z)), 'layout'
        e = L5.joinx(s.q, s.half, B, H, W, p['C'], N, Gy, Gz, n[0], ey, ez, d(gy), d(by), d(gz), d(bz), d(Y), Q, d(Z), R, d(p['vj']), d(a), d(p['shift']), d(S), P, d(s.over)); assert e == 0, e; e = L5.bentx(s.q, s.half, B, H, W, N, n[0], nb[0], n[3], d(n[1]), d(n[2]), d(S), P, d(O), P2, d(s.over)); assert e == 0, e; return s.as2(O), P2
    def vol(s, x):
        B = len(x); Pf = None
        if s.fl:
            H, W = x.shape[2:]; G, g, b, eps = s.n1; z = s.z[0]; d = lambda t: t.data_ptr(); ov = d(s.over); P1 = s.sums(B, G); e = L4.stemx(s.q, s.half, B, H, W, G, d(x), d(s.v1), P1, ov); assert e == 0, e
            A = torch.empty(B * 18 * 16 * H * W, device='cuda', dtype=s.dt); T1 = s.sums(B, 16)      # A: the bent answers of the first convolution, and behind them two largest values of a place and channel
            e = L4.lookz2(s.q, s.half, B, H, W, G, eps, d(g), d(b), d(x), d(s.v1), P1, d(z['deep']), d(z['zc']), T1, d(A), ov); assert e == 0, e; f = Sheets(s, B, 8, 48, H // 2, W // 2); Pf = s.sums(B, s.e2[0][0][0]); e = L4.downy(s.q, s.half, B, H // 2, W // 2, s.e2[0][0][0], d(A), d(s.v2), d(f.t), Pf, ov); assert e == 0, e
            K = [Stack(A[:B * 256 * H * W].view(B, 256, H, W), B, 16, 16, 16)]; del A
        else: P1 = s.first(x, s.stem, 16, s.n1); y1 = Stack(x, B, 16, 16, 16); T1, f = s.look(y1, s.z[0], P1, s.n1, s.d2); K = [y1]; f = s.d2(f, B)
        for blocks, (n, c) in ((s.e2, s.d3), (s.e3, s.d4), (s.e4, s.d5)):
            if s.fl: x, P = s.chain(f, Pf or s.gather(f, blocks[0][0])[1], blocks, n)
            else: x, y = s.res(f, blocks); x, P = s.gather(x, n, y)
            K.append(x); Pf = None
            if s.fl and c is s.d3[1]: f, Pf = s.down(x, P, n, s.v3, c.Co, s.e3[0][0], sd=2)
            elif s.fl and c is s.d4[1]: f, Pf = s.down(x, P, n, s.v4, c.Co, s.e4[0][0], sd=2)
            else: f = c(s.apply(x, P, n, 1, c), B)
        lot = (lambda x, w, W: small_.wide(L7, s.q, s.half, x, W, s.over)) if s.fl else (lambda x, w, W: s.wide(x, w))
        s5 = lot(s.cl(f.t), s.w5, s.W5); y = s.bend(F.conv2d(s5, s.d6[0], stride=2, padding=1), s.d6[1], 1); y = lot(s.larger(y, F.conv2d(s5, s.u[0][1]), s.u[0]), s.u[0][3], s.W1); r = None
        for i in range(1, 5):
            p = s.z[4 - i]; k = K[4 - i]; T = T1 if i == 4 else None if p['kind'] == 3 else s.look(k, p)[0]; j = s.zpool(k, p, T, *((P1, s.n1) if i == 4 else ()))
            if s.fl: y, P = s.rise(y.t if i > 1 else y, j, s.u[i], p, s.u[i][3][0][0]); y, P = s.chain(y, P, s.u[i][3], s.hd[0] if i == 4 else s.u[i][3][0][0])
            else: y = s.larger(y.t.add_(r.t) if i > 1 else y, j, s.u[i], p['jb']); y, r = s.flat2(y, s.u[i][3])
        if s.fl:
            B, C, H, W = y.t.shape; G, g, b, eps = s.hd[0]; o = torch.empty((B, 1, H, W), device='cuda'); e = L5.headx(s.q, s.half, B, H, W, C, G, eps, g.data_ptr(), b.data_ptr(), y.t.data_ptr(), P, s.hv.data_ptr(), s.hs, o.data_ptr()); assert e == 0, e; return o
        y, P = s.gather(y, s.hd[0], r)
        return F.conv2d(s.apply(y, P, s.hd[0], 1), s.hd[1], s.hd[2]).float()
    def foc(s, a):
        n = s.nrm; C = lambda q, D, g, **k: Conv(s, q.weight, D, g, **k); f5 = s.c['f5']; b1, b2 = a.block1, a.block2; z = torch.linspace(-10, 10, 21, device='cuda'); w = a.pos_proj.weight.detach().float(); w = torch.cat([w, torch.zeros_like(w[:, :6])], 1); pc = torch.zeros(1, 8, 21, 1, 1, device='cuda'); pc[0, 0, :, 0, 0] = z / 10; pc[0, 1, :, 0, 0] = (z / 10).to(s.dt).float() ** 2
        own = {} if not s.fl else dict(lv=lens(s.low(a.stem[0].weight).cpu()[:, 0]).cuda(), dv=[(shrink(s.low(a.stem[i].weight).cpu(), 1).contiguous().cuda(), a.stem[i].weight.shape[0], n(a.stem[i + 1])) for i in (3, 6, 9)])
        return dict(**own, s0=s.tab(a.stem[0].weight), n0=n(a.stem[1]), st=[(C(a.stem[i], 21, g, st=2), n(a.stem[i + 1])) for i, g in ((3, s.c['f1']), (6, s.c['f2']), (9, s.c['f3']))], pos=s.cw(w), pc=pc.to(s.dt), b1=(C(b1[0], 21, '3d', pad=2), n(b1[1]), C(b1[3], 21, f5, pad=2), n(b1[4])), b2=(C(b2[0], 21, '3d', pad=2, p=2, dil=2), n(b2[1]), C(b2[3], 21, '3d'), n(b2[4])),
            dl=s.cw(a.depth_logits.weight), dlb=s.low(a.depth_logits.bias), sg=torch.exp(a.log_prior_sigma.detach()).clamp(1.5, 14.).float(), r=(s.cw(a.dz_refine[0].weight), n(a.dz_refine[1]), s.cw(a.dz_refine[3].weight), s.low(a.dz_refine[3].bias)), z=z, m=a.max_shift, D=a.d_out)
    def focus(s, c21, x, k, out=None):
        """c21: the 21 layers side by side; x: whole layers as floats -> layers moved onto the sheet, side by side, and the offset. k: which of the two nets"""
        B, _, H, W = c21.shape; f = None; a = s.f[k]; n = a['n0']
        if s.fl:
            f = Sheets(s, B, 21, 16, H // 2, W // 2); P = s.sums(B, n[0]); e = L6.stem5x(s.q, s.half, B, H // 2, W // 2, 21, n[0], c21.data_ptr(), a['lv'].data_ptr(), f.t.data_ptr(), P, s.over.data_ptr()); assert e == 0, e
            for V, CO, n2 in a['dv']: f, P = s.down(f, P, n, V, CO, n2, last=CO == 64); n = n2
        for c, n2 in () if s.fl else a['st']: f = c(s.first(c21, a['s0'], 21, (n, s.first(c21, a['s0'], 21, n)), 1, c) if f is None else s.apply(f, s.gather(f, n)[1], n, 1, c), B); n = n2
        h, w = f.H, f.W; P = P if s.fl else s.gather(f, n)[1]; y = s.new(B, 72, 21, h, w); y[:, 64:] = a['pc']; s.apply(f, P, n, 1, Same(64, 21, 72), out=y); f = Stack(F.conv3d(y, a['pos']), B, 21, 64, 1)
        if s.fm: (y, r, P), = middle_.middle(LM, s.q, s.half, [s.fm[k]], [f.t], s.sums, s.over); dz = focus_.ends(L8, s.q, s.half, [s.ft[k]], [(y, r, P)], s.over)[0]; return s.columns(x, 0, a['D'], dz, out), dz
        for c1, n1, c2, n2 in (a['b1'], a['b2']):
            y = c1(f.t, B); _, P = s.gather(y, n1); y = c2(s.apply(y, P, n1, 1, c2), B); y = s.plain(y); _, P = s.gather(y, n2)
            f = Stack(s.apply(y, P, n2, 1, Same(64, 21, 64), r=f, out=s.new(B, 64, 21, h, w)), B, 21, 64, 1)
        near = s.cl(f.t[:, :, 4:17]); sc = F.conv3d(near, a['dl'], a['dlb'], padding=1).float()[:, 0]; zr = a['z'][4:17].view(1, -1, 1, 1); p = F.softmax(sc - .5 * (zr / a['sg']) ** 2, 1); so = (p * zr).sum(1, keepdim=True); w1, n1, w2, b2 = a['r']
        lo = so + 2.5 * torch.tanh(F.conv2d(s.bend(F.conv2d(s.cl(torch.cat([(near.float() * p[:, None]).sum(2), so], 1)), w1, padding=1), n1, 1), w2, b2, padding=1).float()); lo = a['m'] * torch.tanh(lo / a['m']); dz = F.interpolate(lo.contiguous(), size=(H, W), mode='bicubic', align_corners=False).clamp(-a['m'], a['m']).contiguous(); return s.columns(x, 0, a['D'], dz, out), dz
    def plain(s, y):
        """back to one layer a picture, for a sum with something that lies so"""
        if y.m == 1: return y
        raise NotImplementedError
    def __call__(s, x):
        x = x[:, 0].float().contiguous(); B, _, H, W = x.shape; s.start(B); c = s.columns(x, 0, 21); a = s.new(2 * B, 24, H, W); s.columns(x, 2, 16, out=a[:B]); _, d1 = s.focus(c, x, 0, a[B:]); v = s.vol(a); b, d2 = s.focus(c, x, 1); s.p.start(B, s); g = s.p.net(b, B)
        return s.wv * (s.wp * v[:B] + (1 - s.wp) * v[B:]) + (1 - s.wv) * g, .5 * (d1 + d2), s.over[:B] + s.over[B:]
class Same:
    """as it lies, one layer a picture, in pictures of `width` channels"""
    kind = 'same'
    def __init__(s, C, D, width): s.L, s.step, s.pad, s.imgs, s.Ci = 1, 1, 0, D, C; s.w = torch.empty(0, width)
class Planar(Steps):
    WIDE = (64, 128, 256)                                                        # stages the flow is faster for
    @torch.inference_mode()
    def __init__(s, m, half=True, k=2, flow=True):
        super().__init__(half); s.fl = flow = bool(flow and L2 is not None); f, g = m.depth_fusion.features, m.depth_fusion.attention_logits; n = s.nrm; s.a = (s.tab(f[0].weight), n(f[1]), Conv(s, f[3].weight, 17, k), n(f[4]), s.f32(s.low(g.weight).flatten()), float(s.low(g.bias)))
        if flow: w0, w1 = s.low(f[0].weight).cpu()[:, 0], s.low(f[3].weight).cpu(); s.v = (alone_table(w0).cuda(), two_table(w0, w1).cuda())
       
        b32 = lambda b: None if b is None else s.f32(s.low(b)); c = lambda q: (s.cw(q.conv.weight), b32(q.conv.bias), n(q.norm), q.conv.stride[0]); e, d = m.network.shared_encoder, m.network.shared_decoder; s.st = c(e.stem.convs[0])
        def skip(b):
            """the way past two convolutions: nothing, or the mean of 2x2 and a 1x1, done as one 2x2 convolution"""
            r = list(b.skip) if isinstance(b.skip, torch.nn.Sequential) else []; half_ = any(isinstance(q, torch.nn.AvgPool2d) for q in r); one = next((q for q in r if hasattr(q, 'conv')), None)
            if one is None: return 'mean' if half_ else None
            w = one.conv.weight.detach().float(); return (s.cw(w.expand(-1, -1, 2, 2) / 4 if half_ else w), b32(one.conv.bias), n(one.norm), 2 if half_ else 1)
        s.e = [[(c(b.conv1), c(b.conv2), skip(b)) for b in q.blocks] for q in e.stages]; s.fe = [[(Wide(s, b.conv1.conv.weight, 1, 2) if c(b.conv1)[3] == 1 else None, Wide(s, b.conv2.conv.weight, 1, 2)) for b in q.blocks] if flow and q.blocks[0].conv2.conv.weight.shape[0] in s.WIDE else None for q in e.stages]; s.d = [(s.cw(t.weight.detach().float().permute(2, 3, 1, 0).reshape(-1, t.weight.shape[0], 1, 1)), s.f32(s.low(t.bias)), c(q.convs[0])) for t, q in zip(d.transpconvs, d.stages)]; h = m.network.task_heads['ink']; s.h = (s.cw(h.weight), s.low(h.bias)); s.hl = (s.low(h.weight).float().flatten().contiguous(), float(s.low(h.bias).float())); s.fp = [page_.blocks(q) if flow and q[0][1][0].shape[0] == 320 else None for q in s.e]; s.v0 = page_.table(s.d[0][2][0]) if flow and s.d[0][2][0].shape[:2] == (320, 640) else None; s.vr = (sizes_.ones(s.d[-1][0].flatten(1)).cuda(), sizes_.pairs(s.d[-1][2][0]).cuda()) if flow else None; s.vl = [rise_.level(q) if flow and k in (1, 2) and (q[0].shape[1], len(q[1])) in ((320, 256), (256, 128)) else None for k, q in enumerate(s.d)]
        if flow:                                                                # the stem convolution, the first stage and what begins the second are four launches (first_stage.py)
            q0, q1 = e.stages[0].blocks, e.stages[1].blocks[0]; first_.weights(s, e); q = s.e[1][0]; assert len(q0) == 1 and s.e[0][0][2] is None and (s.st[3], s.e[0][0][0][3], s.e[0][0][1][3], q[0][3], q[1][3]) == (1, 1, 1, 2, 1) and isinstance(q[2], tuple) and q[2][3] == 2 and s.fe[1] and s.fe[1][0][0] is None, 'another net'
            assert all(p.conv.bias is None or n(p.norm)[0] == p.conv.weight.shape[0] for p in (e.stem.convs[0], q0[0].conv1, q0[0].conv2, q1.conv1, next(p for p in q1.skip if hasattr(p, 'conv')))), 'a shift falls out only where every channel has its own average'
            s.st = s.e[0] = None; s.e[1][0] = ((None, None, *q[0][2:]), (None, None, *q[1][2:]), None)          # those are for other cards
    def cn(s, x, c, act, r=None): w, b, n, st = c; return s.bend(F.conv2d(x, w, None, stride=st, padding=(w.shape[-1] // 2) * (w.shape[-1] % 2)), n, act, b, r)
    def stage(s, x, stage, wide, begun=None):
        """residual blocks in flows: every flow averages and bends what the one before left, the second convolution of a block with what goes past it. begun: the first convolution's answer, its averages and what goes past the block, if the start has done them"""
        raw = P = n = past = None
        for k, ((c1, c2, one), (w1, w2)) in enumerate(zip(stage, wide)):
            end = k + 1 == len(stage)
            if begun: (y, Q, past), begun = begun, None
            elif raw is None:                                                   # x itself, already bent
                past = s.as2(F.avg_pool2d(x, 2) if one == 'mean' else s.cn(x, one, 0) if one else x)
                if w1 is None: y, Q = s.gather(s.as2(F.conv2d(x, c1[0], None, stride=c1[3], padding=1)), c1[2])
                else: y, Q = s.flow(w1, s.as2(x), None, None, c1[2])
            else: assert one is None; y, Q, past = s.flow(w1, raw, P, n, c1[2], r=past, ulast=end)
            raw, P = s.flow(w2, y, Q, c1[2], c2[2], last=end); n = c2[2]
        return s.apply(raw, P, n, 2, r=past)
    def rise(s, x, P, n, k, shift, c):
        """the last level of the way up in one step (x: raw answers below and their averages; k: what comes across), then the last bend and the head in one, in 32 bits. A number added to a whole channel falls out again, because every channel has its own average"""
        B, _, H, W = k.shape; p = lambda t: t.data_ptr(); m = c[2]; assert m[0] == 32 and n[0] == 64; S = s.new(B, 32, H, W); Q = s.sums(B, 32); o = torch.empty((B, 1, H, W), device='cuda')
        e = L9.risex(s.q, s.half, B, H, W, 64, 32, 32, n[3], p(n[1]), p(n[2]), p(x), P, p(s.vr[0]), p(shift), p(k), p(s.vr[1]), p(S), Q, p(s.over)); assert e == 0, e
        e = L9.lastx(s.q, s.half, B, H, W, 32, m[3], p(m[1]), p(m[2]), p(S), Q, p(s.hl[0]), s.hl[1], p(o)); assert e == 0, e; return o
    def start2(s, x, n0, n1):
        """the first two convolutions: the first one's averages, then both in one flow -> the second one's answers, one layer a picture, and their averages"""
        B, _, H, W = x.shape; Va, V = s.v; A, Q = s.sums(B, n0[0]), s.sums(B, n1[0]); assert x.is_contiguous(memory_format=CL[4]) and x.shape[1] == 24; Y = Sheets(s, B, 17, 16, H, W); G, g, b, eps = n0
        e = L3.alonex(s.q, s.half, B, H, W, 17, G, x.data_ptr(), Va.data_ptr(), A, s.over.data_ptr()); assert e == 0, e; e = L3.twox(s.q, s.half, 2, B, H, W, 17, G, n1[0], eps, g.data_ptr(), b.data_ptr(), x.data_ptr(), A, V.data_ptr(), Y.t.data_ptr(), Q, s.over.data_ptr()); assert e == 0, e; return Y, Q
    def net(s, x, B):
        c0, n0, c1, n1, l, lb = s.a
        if s.fl: y, P = s.start2(x, n0, n1)
        else: y = c1(s.first(x, c0, 17, (n0, s.first(x, c0, 17, n0)), 2, c1), B); _, P = s.gather(y, n1)
        x = s.new(B, 32, y.H, y.W); a = (y.t.data_ptr(), P, n1[3], n1[1].data_ptr(), n1[2].data_ptr(), l.data_ptr(), lb, x.data_ptr()); e = L3.mixx(s.q, s.half, 0, B, y.H * y.W, n1[0], *a) if s.fl else L.flatx(s.q, s.half, B, y.H * y.W, y.m, y.imgs, *a); assert e == 0, e; K, begun = [], None
        if s.fl: x, (y, Q, _), (r, R, m) = first_.first(s, L3, x); K.append(x); begun = (Sheets(s, B, 1, 64, *y.shape[2:4], y), Q, s.as2(s.apply(s.as2(r), R, m, 0)))
        else: x = s.cn(x, s.st, 2)
        for stage, wide, own in list(zip(s.e, s.fe, s.fp))[int(s.fl):]:
            if wide: x = s.stage(x, stage, wide, begun); begun = None; K.append(x); continue
            assert begun is None
            if own: c1, _, one = stage[0]; r = F.avg_pool2d(x, 2) if one == 'mean' else s.cn(x, one, 0); x = page_.stage(LP, s.q, s.half, s.cn(x, c1, 2), r.contiguous(memory_format=CL[4]), own, s.over); K.append(x); continue
            for c1, c2, one in stage: r = F.avg_pool2d(x, 2) if one == 'mean' else s.cn(x, one, 0) if one else x; x = s.cn(s.cn(x, c1, 2), c2, 2, r)
            K.append(x)
        P = n = None                                                            # with averages: x is the raw answer of a convolution, still to be averaged and bent
        for i, (w, b, c) in enumerate(s.d):
            left = len(s.d) - 1 - i; k = K[-i - 2]
            if s.vl[i] is not None: x, P = rise_.up(LR, s.q, s.half, x, P, n, s.vl[i], k, s.sums, s.over); n = c[2]; continue
            if s.fl and left == 0: return s.rise(x, P, n, k, b, c)
            if P is not None: x = s.apply(s.as2(x), P, n, 2); P = None
            u = F.conv2d(x, w); C = u.shape[1] // 4; y = s.new(B, C + k.shape[1], *k.shape[2:]); e = L.shufflex(s.q, s.half, B, *u.shape[2:], C, k.shape[1], u.data_ptr(), b.data_ptr(), k.data_ptr(), y.data_ptr()); assert e == 0, e
            if s.fl and left == 1: n = c[2]; x, P = s.gather(s.as2(F.conv2d(y, c[0], None, padding=1)), n); x = x.t
            elif s.v0 is not None and i == 0: x = page_.layer(LP, s.q, s.half, k.shape[-1], page_.pieces(LP, s.q, k.shape[-1], y), s.v0, c[2], s.over, last=True)
            else: x = s.cn(y, c, 2)
        return F.conv2d(x, *s.h).float()
    def __call__(s, x): x = x[:, 0].float().contiguous(); s.start(len(x)); g = s.net(s.columns(x, 0, 17), len(x)); return g, s.over[:len(x)]
