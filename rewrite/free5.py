"""Reader V5 and Reader V3 rewritten (steps: free.cu). Same weights, same sums in exact arithmetic; last digits differ from the released programs, because numbers are added in another order.
    n = Free(reader, half=False)           # a loaded ReaderV5
    ink_logit, offset = n(x)               # x: (squares, 1, 21, 384, 384), any number of squares
    p = Planar(weights, half=True); logit = p(x17)      # Reader V3: (squares, 1, 17, 384, 384)"""
import ctypes, os, subprocess, tempfile, zlib, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); L = None; UP = 65536.
def lib():
    global L
    if L is not None: return L
    src = open(HERE + '/free.cu').read(); c = torch.cuda.get_device_capability(); a = f'{c[0]}{c[1]}'; so = os.path.join(os.environ.get('NORMS_DIR', tempfile.gettempdir()), f'free_{os.getuid()}_{a}_{zlib.crc32(src.encode())}.so')
    if not os.path.exists(so):
        nvcc = next(p for p in (os.environ.get('NVCC', ''), '/usr/local/cuda/bin/nvcc') if p and os.path.exists(p)); r = subprocess.run([nvcc, '-O3', '-std=c++17', '-shared', '-Xcompiler', '-fPIC', '-gencode', f'arch=compute_{a},code=sm_{a}', *os.environ.get('NVCC_FLAGS', '').split(), HERE + '/free.cu', '-o', f'{so}.{os.getpid()}'], capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr[-2000:])
        os.replace(f'{so}.{os.getpid()}', so)
    l = ctypes.CDLL(so); P, i, I, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float; l.room.restype = I; l.room.argtypes = [i, I, i]
    l.stat.argtypes = [P, i, i, I, i, i, f, f, P, P, P, P, P, P, P, P, i, P, i]; l.room1.restype = I; l.room1.argtypes = [i, i, i, i]; l.turnx.argtypes = [P, i, i, i, I, i, P, P, P, P]; l.firstx.argtypes = [P, i, i, i, i, i, i, i, f, f, P, P, P, P, P, P, P, P];
    l.pickx.argtypes = [P, i, i, i, i, i, i, i, P, P, P, P, P, P, P, P, P]; l.widerx.argtypes = [P, i, i, i, i, i, i, P, P, P]; l.focusx.argtypes = [P, i, i, i, i, i, P, P, P]; l.flatx.argtypes = [P, i, i, i, i, P, P, P, f, P]; l.halvex.argtypes = [P, i, i, i, i, i, P, P]; Z = ctypes.c_size_t; l.cutx.argtypes = [P, i, P, P, i, i, P, i, i, i, i, P, P]; l.layx.argtypes = [P, i, i, i, i, P, i, P, Z, P, P, P]; l.donex.argtypes = [P, i, Z, P, P, P]; L = l; return l
CL = {4: torch.channels_last, 5: torch.channels_last_3d}
class Steps:
    def __init__(s, half): s.half, s.dt = int(half), torch.float16 if half else torch.bfloat16; lib(); s.over = torch.zeros(1, dtype=torch.int32, device='cuda')
    q = property(lambda s: torch.cuda.current_stream().cuda_stream)
    def new(s, *shape): return torch.empty(shape, device='cuda', dtype=s.dt, memory_format=CL[len(shape)])
    def low(s, w): return w.detach().to(s.dt)
    def cw(s, w): return s.low(w).to(memory_format=CL[w.dim()]).contiguous(memory_format=CL[w.dim()])
    def cl(s, x): return x.to(s.dt).contiguous(memory_format=CL[x.dim()])
    def P(s, B, D, C): return torch.empty(L.room(B, D, C), dtype=torch.int64, device='cuda')
    def stat(s, x, n, r=None, bias=None, deep=0):
        """averages of x, or of x + r (then the sum comes back too). bias: one number a channel that the convolution before left out (the answer then holds it), or with deep one a depth and channel (deep: places a layer)"""
        B, C = x.shape[:2]; D = x[0, 0].numel(); G, g, b, eps = n; A = torch.empty(B * 2 * C, device='cuda'); S = x if r is None else s.new(*x.shape); assert x.is_contiguous(memory_format=CL[x.dim()]) and (r is None or r.is_contiguous(memory_format=CL[x.dim()])) and x.dtype == s.dt
        e = L.stat(s.q, s.half, B, D, C, G, UP, eps, x.data_ptr(), None if r is None else r.data_ptr(), None if r is None else S.data_ptr(), g.data_ptr(), b.data_ptr(), A.data_ptr(), s.P(B, D, C).data_ptr(), s.over.data_ptr(), 0 if bias is None else 2 if deep else 1, None if bias is None else bias.data_ptr(), deep); assert e == 0, e; return S, A
    def turn(s, x, A, act, r=None):
        B, C = x.shape[:2]; y = s.new(*x.shape); e = L.turnx(s.q, s.half, act, B, x[0, 0].numel(), C, x.data_ptr(), None if r is None else r.data_ptr(), A.data_ptr(), y.data_ptr()); assert e == 0, e; return y
    def first(s, x, w, n, kind=0):
        B, _, D, H, W = x.shape; G, g, b, eps = n; k = 2 if kind else 1; y = s.new(B, 16, D, H // k, W // k); A = torch.empty(B * 32, device='cuda'); e = L.firstx(s.q, s.half, kind, B, D, H, W, G, UP, eps, x.data_ptr(), w.data_ptr(), y.data_ptr(), g.data_ptr(), b.data_ptr(), A.data_ptr(), torch.empty(L.room1(B, D, H // k, W // k), dtype=torch.int64, device='cuda').data_ptr(), s.over.data_ptr()); assert e == 0, e; return y, A
    def tap(s, w): return s.low(w).float()[:, 0].flatten(1).t().contiguous()
    def nrm(s, n): return (getattr(n, 'num_groups', None) or n.num_features, n.weight.detach().float(), n.bias.detach().float(), n.eps)
    def bend(s, x, n, act, r=None, bias=None): x, A = s.stat(x, n, r, bias); return s.turn(x, A, act)
    def add(s, b): return None if b is None else b.detach().to(s.dt).float().contiguous()
class Free(Steps):
    @torch.inference_mode()
    def __init__(s, m, half=False):
        super().__init__(half); v = m.volumetric; c = lambda q: s.cw(q.weight); n = s.nrm; res = lambda bs: [(n(b.net[0]), c(b.net[2]), n(b.net[3]), c(b.net[6])) for b in bs]; wide = lambda bs: [(s.cw(b.dw.weight), s.add(b.dw.bias), n(b.norm), c(b.pw1), s.low(b.pw1.bias), c(b.pw2), s.low(b.pw2.bias), b.gamma.detach().float()) for b in bs]
        s.stem = (s.tap(v.stem3d[0].weight), n(v.stem3d[1])); s.d2 = c(v.down2); s.e2, s.e3, s.e4 = res(v.enc2), res(v.enc3), res(v.enc4); s.d3, s.d4, s.d5 = ((n(q[0]), c(q[2])) for q in (v.down3, v.down4, v.down5)); s.w5 = wide(v.enc5_2d); s.d6 = (c(v.down6[0]), n(v.down6[1]))
        s.z = [s.pool(p, d) for p, d in ((v.zpool1, 16), (v.zpool2, 8), (v.zpool3, 4), (v.zpool4, 2))]; s.u = [(c(q.fuse[0]), n(q.fuse[1]), (wide if i == 0 else res)(q.blocks)) for i, q in enumerate((v.dec5, v.dec4, v.dec3, v.dec2, v.dec1))]; s.hd = (n(v.head[0]), c(v.head[2]), s.low(v.head[2].bias))
        s.f = [s.foc(a) for a in (m.focus_volumetric, m.focus_planar)]; s.p = Planar(m.planar, half, s); s.wp, s.wv = m.w_plain, m.w_volumetric
    def pool(s, p, D):
        a, b, q = p.attn_conv[0].weight, p.attn_conv[1], p.attn_conv[3]; M, C = a.shape[0], a.shape[1] - 2; w = s.low(a).float()[..., 0, 0]; z = torch.linspace(-1, 1, D, device='cuda'); zc = z.to(s.dt); zz = (zc * zc).float(); zc = zc.float(); zb = torch.zeros(D, M, device='cuda')
        for d in range(D):
            for k in range(3):
                if 0 <= d + k - 1 < D: zb[d] += w[:, C, k] * zc[d + k - 1] + w[:, C + 1, k] * zz[d + k - 1]
        return dict(C=C, M=M, D=D, zb=zb, w=s.cw(a[:, :C]), n=s.nrm(b), h=s.low(q.weight).float().flatten(1).contiguous(), hb=s.low(q.bias).float(), proj=s.cw(p.proj[0].weight), pn=s.nrm(p.proj[1]), s0=s.cw(p.stats[0].weight), sn=s.nrm(p.stats[1]), s1=s.cw(p.stats[3].weight), s1b=s.low(p.stats[3].bias))
    def zpool(s, x, p):
        B, C, D, H, W = x.shape; M = p['M']
        N, A = s.stat(F.conv3d(x, p['w'], padding=(1, 0, 0)), p['n'], bias=p['zb'], deep=H * W)
        Y, Z, T = s.new(B, 2 * C, H, W), s.new(B, 16, H, W), torch.empty(B * H * W * 8, device='cuda'); e = L.pickx(s.q, s.half, B, D, H, W, C, M, N.data_ptr(), A.data_ptr(), p['h'].data_ptr(), p['hb'].data_ptr(), p['zb'].data_ptr(), x.data_ptr(), Y.data_ptr(), T.data_ptr(), Z.data_ptr()); assert e == 0, e
        return s.bend(F.conv2d(Y, p['proj']), p['pn'], 1).add_(F.conv2d(s.bend(F.conv2d(Z, p['s0'], padding=1), p['sn'], 1), p['s1'], p['s1b']))
    def res(s, x, blocks):
        """-> x and what still has to be added to it"""
        y = None; conv = F.conv3d if x.dim() == 5 else F.conv2d
        for n1, w1, n2, w2 in blocks: x, A = s.stat(x, n1, y); y = conv(s.turn(x, A, 1), w1, padding=1); y = conv(s.bend(y, n2, 1), w2, padding=1)
        return x, y
    def wide(s, x, blocks):
        for dw, db, n, p1, b1, p2, b2, g in blocks: y = F.conv2d(s.cl(x), dw, None, padding=3, groups=len(dw)); y = F.gelu(F.conv2d(s.bend(y, n, 0, bias=db), p1, b1)); x = x.float() + g * F.conv2d(y, p2, b2).float()
        return s.cl(x)
    def wider(s, x, k): B, C, h, w = x.shape; K = k.shape[1]; y = s.new(B, C + K, 2 * h, 2 * w); e = L.widerx(s.q, s.half, B, h, w, C, K, x.data_ptr(), k.data_ptr(), y.data_ptr()); assert e == 0, e; return y
    def vol(s, x):
        a, A = s.first(x, *s.stem); f1 = s.turn(a, A, 1); f = F.conv3d(f1, s.d2, stride=2, padding=1); K = [f1]
        for blocks, (n, w), pad in ((s.e2, s.d3, 1), (s.e3, s.d4, 1), (s.e4, s.d5, (0, 1, 1))): x, y = s.res(f, blocks); x, A = s.stat(x, n, y); K.append(x); f = F.conv3d(s.turn(x, A, 1), w, stride=2, padding=pad)
        s5 = s.wide(s.cl(f.squeeze(2)), s.w5); y = s.bend(F.conv2d(s5, s.d6[0], stride=2, padding=1), s.d6[1], 1); r = None
        for i, (w, n, blocks) in enumerate(s.u):
            y = s.bend(F.conv2d(s.wider(y if r is None else y.add_(r), s5 if i == 0 else s.zpool(K[4 - i], s.z[4 - i])), w), n, 1); y, r = (s.wide(y, blocks), None) if i == 0 else s.res(y, blocks)
        y, A = s.stat(y, s.hd[0], r); return F.conv2d(s.turn(y, A, 1), s.hd[1], s.hd[2]).float()
    def foc(s, a):
        c = lambda q: s.cw(q.weight); n = s.nrm; b = lambda q: (c(q[0]), n(q[1]), c(q[3]), n(q[4])); z = torch.linspace(-10, 10, 21, device='cuda')
        return dict(s0=(s.tap(a.stem[0].weight), n(a.stem[1])), st=[(c(a.stem[i]), n(a.stem[i + 1])) for i in (3, 6, 9)], pos=c(a.pos_proj), b1=b(a.block1), b2=b(a.block2), dl=c(a.depth_logits), dlb=s.low(a.depth_logits.bias), sg=torch.exp(a.log_prior_sigma.detach()).clamp(1.5, 14.).float(), r=(c(a.dz_refine[0]), n(a.dz_refine[1]), c(a.dz_refine[3]), s.low(a.dz_refine[3].bias)), z=z, zs=torch.stack([(z / 10).to(s.dt), (z / 10).to(s.dt) ** 2]), m=a.max_shift, D=a.d_out)
    def focus(s, x, a):
        """x: whole layers as float -> layers moved onto the sheet, offset"""
        B, _, D, H, W = x.shape; f, A = s.first(x.to(s.dt), *a['s0'], kind=1); f = s.turn(f, A, 1)
        for w, n in a['st']: f = s.bend(F.conv3d(f, w, stride=(1, 2, 2), padding=1), n, 1)
        y = s.new(B, 66, *f.shape[2:]); y[:, :64] = f; y[:, 64:] = a['zs'][None, :, :, None, None]; f = F.conv3d(y, a['pos'])
        for (w1, n1, w2, n2), p1, d1, p2 in ((a['b1'], (2, 1, 1), 1, (2, 1, 1)), (a['b2'], (2, 2, 2), (1, 2, 2), 1)): y = s.bend(F.conv3d(f, w1, padding=p1, dilation=d1), n1, 1); y, A = s.stat(F.conv3d(y, w2, padding=p2), n2); f = s.turn(y, A, 1, f)
        near = s.cl(f[:, :, 4:17]); sc = F.conv3d(near, a['dl'], a['dlb'], padding=1).float()[:, 0]; zr = a['z'][4:17].view(1, -1, 1, 1); p = F.softmax(sc - .5 * (zr / a['sg']) ** 2, 1); so = (p * zr).sum(1, keepdim=True); w1, n1, w2, b2 = a['r']
        lo = so + 2.5 * torch.tanh(F.conv2d(s.bend(F.conv2d(s.cl(torch.cat([(near.float() * p[:, None]).sum(2), so], 1)), w1, padding=1), n1, 1), w2, b2, padding=1).float()); lo = a['m'] * torch.tanh(lo / a['m']); dz = F.interpolate(lo.contiguous(), size=(H, W), mode='bicubic', align_corners=False).clamp(-a['m'], a['m']).contiguous()
        o = s.new(B, 1, a['D'], H, W); e = L.focusx(s.q, s.half, B, a['D'], H * W, D, x.data_ptr(), dz.data_ptr(), o.data_ptr()); assert e == 0, e; return o, dz
    def __call__(s, x):
        x = x.float().contiguous(); B = len(x); a, d1 = s.focus(x, s.f[0]); v = s.vol(torch.cat([x[:, :, 2:18].to(s.dt), a]).contiguous()); b, d2 = s.focus(x, s.f[1]); return s.wv * (s.wp * v[:B] + (1 - s.wp) * v[B:]) + (1 - s.wv) * s.p(b), .5 * (d1 + d2)
class Planar(Steps):
    @torch.inference_mode()
    def __init__(s, m, half=True, own=None):
        super().__init__(half); s.over = own.over if own else s.over; f, g = m.depth_fusion.features, m.depth_fusion.attention_logits; n = s.nrm; s.a = (s.tap(f[0].weight), n(f[1]), s.cw(f[3].weight), n(f[4]), s.low(g.weight).float().flatten().contiguous(), float(s.low(g.bias)))
        c = lambda q: (s.cw(q.conv.weight), s.add(q.conv.bias), n(q.norm), q.conv.stride[0]); e, d = m.network.shared_encoder, m.network.shared_decoder; s.st = c(e.stem.convs[0])
        def skip(b): r = list(b.skip) if isinstance(b.skip, torch.nn.Sequential) else []; return (any(isinstance(q, torch.nn.AvgPool2d) for q in r), next((c(q) for q in r if hasattr(q, 'conv')), None))
        s.e = [[(c(b.conv1), c(b.conv2), skip(b)) for b in q.blocks] for q in e.stages]; s.d = [(s.cw(t.weight), s.low(t.bias), c(q.convs[0])) for t, q in zip(d.transpconvs, d.stages)]; h = m.network.task_heads['ink']; s.h = (s.cw(h.weight), s.low(h.bias))
    def cn(s, x, c, act, r=None): w, b, n, st = c; y, A = s.stat(F.conv2d(x, w, None, stride=st, padding=w.shape[-1] // 2), n, bias=b); return s.turn(y, A, act, r)
    def halve(s, x): B, C, H, W = x.shape; y = s.new(B, C, H // 2, W // 2); e = L.halvex(s.q, s.half, B, H, W, C, x.data_ptr(), y.data_ptr()); assert e == 0, e; return y
    def __call__(s, x):
        x = x.to(s.dt).contiguous(); B, _, D, H, W = x.shape; w0, n0, w1, n1, l, lb = s.a; y, A = s.first(x, w0, n0); y, A = s.stat(F.conv3d(s.turn(y, A, 2), w1, padding=1), n1); x = s.new(B, 32, H, W); e = L.flatx(s.q, s.half, B, D, H * W, y.data_ptr(), A.data_ptr(), l.data_ptr(), lb, x.data_ptr()); assert e == 0, e; x = s.cn(x, s.st, 2); K = []
        for stage in s.e:
            for c1, c2, (half, one) in stage: r = s.halve(x) if half else x; r = s.cn(r, one, 0) if one else r; x = s.cn(s.cn(x, c1, 2), c2, 2, r)
            K.append(x)
        for i, (w, b, c) in enumerate(s.d): u = F.conv_transpose2d(x, w, b, stride=2); k = K[-i - 2]; y = s.new(B, u.shape[1] + k.shape[1], *k.shape[2:]); y[:, :u.shape[1]] = u; y[:, u.shape[1]:] = k; x = s.cn(y, c, 2)
        return F.conv2d(x, *s.h).float()
