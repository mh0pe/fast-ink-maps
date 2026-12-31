"""the planar start (start.cu) against 64-bit arithmetic: averages of the first convolution; the second convolution on the averaged, bent, once rounded numbers of the first; the same square alone and among others"""
import sys, ctypes, torch, torch.nn.functional as F
from start80 import two_table, alone_table
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; p = lambda t: None if t is None else t.data_ptr(); bad = 0
def low(t, half): return t.to(torch.float16 if half else torch.bfloat16)
def tab(y, G):
    """a square's three numbers a group (sum * 2^16, squares * 2^32 in two halves), exact; y: (B, 16, places) in 64-bit floats"""
    B = len(y); z = y.reshape(B, G, -1); m = (z.sum(-1) * 65536).round().long(); q = (z * z).sum(-1) * 4294967296.; hi = (q / 4294967296.).floor(); return torch.stack([m, (q - hi * 4294967296.).round().long(), hi.long()], -1)
def off(a, b, n):
    """how far averages (against the spread) and squares are off"""
    m = lambda t: t[..., 0].double() / 65536 / n; s = lambda t: (t[..., 1].double() + t[..., 2].double() * 4294967296.) / 4294967296. / n; v = (s(b) - m(b) ** 2).clamp(min=1e-12).sqrt(); return float(((m(a) - m(b)).abs() / v).max()), float((s(a) / s(b) - 1).abs().max())
def setup(L):
    for n, a in dict(alonex=[P] + [i] * 6 + [P] * 4, twox=[P] + [i] * 8 + [f] + [P] * 8, mixx=[P] + [i] * 5 + [P, P, f, P, P, P, f, P], closex=[P] + [i] * 3 + [P, P, i, f, P, P] * 2 + [P], turnx=[P] + [i] * 5 + [P, P, i, f, P, P] * 2 + [P] * 4 + [i] + [P] * 2 + [i, P], samex=[P] + [i] * 7 + [f] + [P] * 7 + [i, P]).items():
        if hasattr(L, n): getattr(L, n).argtypes = a
def one(L, half, D, G, H, W, act, seed=0, dev='cpu', q=None, B=2, wrong=0, two=True):
    global bad; setup(L); r = torch.Generator().manual_seed(seed); R_ = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); x = low(R_(B, D, H, W), half); w = low(R_(16, 3, 3, 3) * .3, half); X = torch.zeros((B, H, W, 24), dtype=x.dtype); X[..., 1:1 + D] = x.permute(0, 2, 3, 1); Xd = up(X); over = torch.zeros(B, dtype=torch.int32, device=dev); go = lambda: torch.cuda.synchronize() if dev == 'cuda' else None
    y = F.conv3d(x[:, None].double(), w[:, None].double(), padding=1); T0 = tab(y.reshape(B, 16, -1), G); n0 = H * W * D * (16 // G); ok = True; msg = ''
    if H % 16 == 0 and W % 32 == 0 and D in (16, 17):
        V = alone_table(w, D)
        if wrong in (1, 3): V[int(wrong == 3), 0, 1, 0, 3, 2] += .02
        V = up(V); Q = torch.zeros((B, G, 3), dtype=torch.int64, device=dev); e = L.alonex(q, int(half), B, H, W, D, G, p(Xd), p(V), p(Q), p(over)); assert e == 0, e; go(); a, b = off(Q.cpu(), T0, n0); ok &= a < 1e-6 and b < 2e-6; msg += f'averages of the first off by {a:.1e}, squares {b:.1e}; '
    if two and D == 17:
        gn, bn = R_(16).abs() + .5, R_(16) * .3; w2 = low(R_(16, 16, 3, 3, 3) / 20, half); g1 = 16; V = two_table(w, w2)
        if wrong == 2: V[1000] += .05
        if wrong == 4: V[9 * 3 * 256 + 200] += .02
        V = up(V); Px = up(T0); Y = torch.full((B * D, 1, H, W, 16), 7., dtype=x.dtype, device=dev); Q = torch.zeros((B, g1, 3), dtype=torch.int64, device=dev); g, b = up(gn), up(bn)
        e = L.twox(q, int(half), act, B, H, W, D, G, g1, 1e-5, p(g), p(b), p(Xd), p(Px), p(V), p(Y), p(Q), p(over)); assert e == 0, e; go()
        z = y.reshape(B, G, -1); mu, va = z.mean(-1), z.var(-1, unbiased=False); z = ((z - mu[..., None]) / (va[..., None] + 1e-5).sqrt()).view_as(y) * gn.double().view(1, -1, 1, 1, 1) + bn.double().view(1, -1, 1, 1, 1); z = F.silu(z) if act == 1 else F.leaky_relu(z, .01)
        O = F.conv3d(low(z, half).double(), w2.double(), padding=1); T = tab(O.reshape(B, 16, -1), g1); o = O.permute(0, 2, 3, 4, 1).reshape(B * D, 1, H, W, 16); u = 2. ** (torch.floor(torch.log2(o.abs().clamp(min=1e-3))) - (10 if half else 7)); d = (Y.cpu().double() - o).abs()
        slack = (z.abs().amax() * w2.double().abs().amax()) * 2. ** -(10 if half else 7) * 2; far = float((d / u).max()); most = float(((d - .5 * u).clamp(min=0) / slack).max()); other = float((Y.cpu() != low(o, half)).double().mean()); a, c = off(Q.cpu(), T, H * W * D); ok &= most < 1 and other < .03 and a < 3e-5 and c < 3e-5; msg += f'answers: {other:.1e} with another last digit, most {far:.2f} steps; averages off by {a:.1e}, squares {c:.1e}'
    ok &= int(over.sum()) == 0; good = bool(ok) != bool(wrong); bad += not good; print('ok ' if good else 'BAD', f'half={int(half)} D={D} G={G} {H}x{W} act={act} B={B} | {msg}' + (' (planted error)' if wrong else ''), flush=True); return (Y, Q) if two and D == 17 else None
def place(L, half, D, H, W, dev='cpu', q=None, B=5):
    """the same square in every place of a batch, others between: every byte must be the same"""
    global bad; setup(L); r = torch.Generator().manual_seed(5); R_ = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); x = low(R_(B, D, H, W), half); w = low(R_(16, 3, 3, 3) * .3, half); w2 = low(R_(16, 16, 3, 3, 3) / 20, half); g, b = up(R_(16).abs() + .5), up(R_(16)); V = up(two_table(w, w2)); Va = up(alone_table(w, D)); out = []
    for k in range(B):
        z = x.clone(); z[k] = x[0]; X = torch.zeros((B, H, W, 24), dtype=x.dtype); X[..., 1:1 + D] = z.permute(0, 2, 3, 1); X = up(X); over = torch.zeros(B, dtype=torch.int32, device=dev); A, Q = (torch.zeros((B, 16, 3), dtype=torch.int64, device=dev) for _ in range(2)); Y = torch.empty((B * D, 1, H, W, 16), dtype=x.dtype, device=dev)
        assert L.alonex(q, int(half), B, H, W, D, 16, p(X), p(Va), p(A), p(over)) == 0 and L.twox(q, int(half), 2, B, H, W, D, 16, 16, 1e-5, p(g), p(b), p(X), p(A), p(V), p(Y), p(Q), p(over)) == 0
        if dev == 'cuda': torch.cuda.synchronize()
        one_way = lambda t: torch.stack([t[:, 0], t[:, 1] & 0xffffffff, t[:, 2] + (t[:, 1] >> 32)], 1); out.append([one_way(A[k].cpu()), one_way(Q[k].cpu()), Y[k * D:k * D + D].cpu()])
    ok = all(torch.equal(a, b) for o in out[1:] for a, b in zip(o, out[0])); bad += not ok; print('ok ' if ok else 'BAD', f'the same square in {B} places of a batch, half={int(half)} D={D} {H}x{W}', flush=True)
def depth(L, half, H, W, steep, seed=0, dev='cpu', q=None, B=3, wrong=0):
    """the depth mix against 64-bit arithmetic. steep: how far the layers' weights lie apart; the first layer's is the smallest where it matters, so the second round is needed too"""
    global bad; setup(L); r = torch.Generator().manual_seed(seed); R_ = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); x = low(R_(B, 17, H, W, 16) * 2 + R_(B, 1, 1, 1, 16), half); y = x.permute(0, 4, 1, 2, 3).double(); T = tab(y.reshape(B, 16, -1), 16); gn, bn = R_(16).abs() + .5, R_(16) * .3; w = low(R_(16) * steep, half).float(); wb = .25
    z = y.reshape(B, 16, -1); z = ((z - z.mean(-1, keepdim=True)) / (z.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view_as(y) * gn.double().view(1, -1, 1, 1, 1) + bn.double().view(1, -1, 1, 1, 1); z = F.leaky_relu(z, .01); g = (z * w.double().view(1, -1, 1, 1, 1)).sum(1) + wb; pr = F.softmax(g, 1); O = torch.cat([(z * pr[:, None]).sum(2), z.amax(2)], 1).permute(0, 2, 3, 1)
    if wrong: w = w.clone(); w[5] += .02
    Y = torch.full((B, H, W, 32), 7., dtype=x.dtype, device=dev); a = [up(t) for t in (x, T, gn, bn, w)]; e = L.mixx(q, int(half), 0, B, H * W, 16, p(a[0]), p(a[1]), 1e-5, p(a[2]), p(a[3]), p(a[4]), wb, p(Y)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    u = 2. ** (torch.floor(torch.log2(O.abs().clamp(min=1e-3))) - (10 if half else 7)); d = (((Y.cpu().double() - O).abs() - 2e-6 * float(z.abs().max())).clamp(min=0) / u).max(); other = float((Y.cpu() != low(O, half)).double().mean()); far = float(((g.amax(1) - g[:, 0]) > 60).double().mean()); ok = float(d) < .51 and other < .02; good = ok != bool(wrong); bad += not good
    print('ok ' if good else 'BAD', f'depth mix half={int(half)} {H}x{W} steep={steep} | most {float(d):.3f} steps off, {other:.1e} with another last digit; {far:.2f} of the places needed the second round' + (' (planted error)' if wrong else ''), flush=True); return Y
def close(L, half, H, W, G=32, Gr=8, seed=0, dev='cpu', q=None, B=3, wrong=0):
    """the end of the first stage against 64-bit arithmetic"""
    global bad; setup(L); g = torch.Generator().manual_seed(seed); R_ = lambda *s: torch.randn(s, generator=g); up = lambda t: t.contiguous().to(dev); x, r = low(R_(B, 32, H, W) * 2 + R_(B, 32, 1, 1), half), low(R_(B, 32, H, W) + .3, half); n = [(k, R_(32).abs() + .5, R_(32) * .3) for k in (G, Gr)]
    def norm(y, k, gn, bn): z = y.double().reshape(B, k, -1); return ((z - z.mean(-1, keepdim=True)) / (z.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view(B, 32, H, W) * gn.double().view(1, -1, 1, 1) + bn.double().view(1, -1, 1, 1)
    b = lambda z: F.leaky_relu(z, .01); O = b(norm(x, *n[0]) + b(norm(r, *n[1]))).permute(0, 2, 3, 1); T = [tab(t.double().reshape(B, k[0], -1), k[0]) for t, k in ((x, n[0]), (r, n[1]))]
    if wrong: n[1][2][5] += .01
    a = [up(t) for t in (x.permute(0, 2, 3, 1), T[0], n[0][1], n[0][2], r.view(B, 2, 16, H, W).permute(0, 1, 3, 4, 2), T[1], n[1][1], n[1][2])]; Y = torch.full((B, H, W, 32), 7., dtype=x.dtype, device=dev); e = L.closex(q, int(half), B, H * W, p(a[0]), p(a[1]), G, 1e-5, p(a[2]), p(a[3]), p(a[4]), p(a[5]), Gr, 1e-5, p(a[6]), p(a[7]), p(Y)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    u = 2. ** (torch.floor(torch.log2(O.abs().clamp(min=1e-3))) - (10 if half else 7)); d = (((Y.cpu().double() - O).abs() - 2e-6 * float(O.abs().max())).clamp(min=0) / u).max(); other = float((Y.cpu() != low(O, half)).double().mean()); ok = float(d) < .51 and other < .02; bad += ok == bool(wrong)
    print('ok ' if ok != bool(wrong) else 'BAD', f'end of the stage half={int(half)} {H}x{W} G={G},{Gr} | most {float(d):.3f} steps off, {other:.1e} with another last digit' + (' (planted error)' if wrong else ''), flush=True)
def turned(L, half, H, W, G=32, Gr=8, G1=64, G2=16, seed=0, dev='cpu', q=None, B=3, wrong=0, big=1., way=0):
    """the end of the first stage with the start of the second, against 64-bit arithmetic: y; both convolutions of the y that was written; their averages. Bytes round the answers have to stay as they were"""
    global bad; from start80 import turn_table; setup(L); g = torch.Generator().manual_seed(seed); R_ = lambda *s: torch.randn(s, generator=g); up = lambda t: t.contiguous().to(dev); x, r = low(R_(B, 32, H, W) * 2 + R_(B, 32, 1, 1), half), low(R_(B, 32, H, W) + .3, half); n = [(k, R_(32).abs() + .5, R_(32) * .3) for k in (G, Gr)]; w = low(R_(64, 32, 3, 3) / 12 * big, half), low(R_(64, 32, 2, 2) / 8 * big, half)
    def norm(y, k, gn, bn): z = y.double().reshape(B, k, -1); return ((z - z.mean(-1, keepdim=True)) / (z.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view(B, 32, H, W) * gn.double().view(1, -1, 1, 1) + bn.double().view(1, -1, 1, 1)
    b = lambda z: F.leaky_relu(z, .01); O = b(norm(x, *n[0]) + b(norm(r, *n[1]))).permute(0, 2, 3, 1); T = [tab(t.double().reshape(B, k[0], -1), k[0]) for t, k in ((x, n[0]), (r, n[1]))]
    v = turn_table(*w)
    if wrong: v[wrong] += .05
    blk = lambda z: z.view(B, 2, 16, H, W).permute(0, 1, 3, 4, 2); a = [up(t) for t in (blk(x) if way & 1 else x.permute(0, 2, 3, 1), T[0], n[0][1], n[0][2], blk(r), T[1], n[1][1], n[1][2], v)]; Y = torch.full((B, H, W, 32), 7., dtype=x.dtype, device=dev); Z = [torch.full((B * 4 * (H // 2) * (W // 2) * 16 + 32,), 7., dtype=x.dtype, device=dev) for _ in (0, 1)]; S = [torch.zeros((B, k, 3), dtype=torch.int64, device=dev) for k in (G1, G2)]; over = torch.zeros(B, dtype=torch.int32, device=dev)
    e = L.turnx(q, int(half), way, B, H, W, p(a[0]), p(a[1]), G, 1e-5, p(a[2]), p(a[3]), p(a[4]), p(a[5]), Gr, 1e-5, p(a[6]), p(a[7]), p(a[8]), p(Y), p(Z[0]), p(S[0]), G1, p(Z[1]), p(S[1]), G2, p(over)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    st = 10 if half else 7; step = lambda o: 2. ** (torch.floor(torch.log2(o.abs().clamp(min=1e-3))) - st); dist = lambda y, o, k: float((((y - o).abs() - k * float(o.abs().max())).clamp(min=0) / step(o)).max()); yy = Y.cpu().double(); d = [dist(yy, O, 2e-6)]; m = []; tail = all(bool((z[-32:] == 7).all()) for z in Z); ch = yy.permute(0, 3, 1, 2)
    for z, s, wk, k, G_, last in zip(Z, S, w, (1, 0), (G1, G2), (way & 8, way & 4)):      # last: this answer lies channels last
        o = F.conv2d(ch, wk.double(), stride=2, padding=k); y = z[:-32].cpu().double(); y = y.view(B, H // 2, W // 2, 64).permute(0, 3, 1, 2) if last else y.view(B, 4, H // 2, W // 2, 16).permute(0, 1, 4, 2, 3).reshape(B, 64, H // 2, W // 2); d.append(dist(y, o, 1e-6)); m.append(max(off(s.cpu(), tab(o.reshape(B, 64, -1), G_), H * W // 4 * (64 // G_))))
    v_ = int((over != 0).sum()); ok = (max(d) < .51 or big > 100) and tail and (v_ == B if big > 100 else v_ == 0 and max(m) < 3e-6); bad += ok == bool(wrong)
    print('ok ' if ok != bool(wrong) else 'BAD', f'end and start half={int(half)} {H}x{W} G={G},{Gr},{G1},{G2} | most {" ".join("%.3f" % k for k in d)} steps off | averages {" ".join("%.1e" % k for k in m)} | flagged {v_}' + ('' if tail else ' | WROTE PAST THE END') + (' (planted error)' if wrong else ''), flush=True)
def samed(L, half, H, W, act=2, way=3, G=32, G1=32, seed=0, dev='cpu', q=None, B=3, wrong=0, big=1.):
    """a 32 -> 32 convolution on the full grid against 64-bit arithmetic: of x as it is, or averaged, bent and rounded once; the averages of the answers (before they are rounded to 16 bits)"""
    global bad; from start80 import same_table; setup(L); g = torch.Generator().manual_seed(seed); R_ = lambda *s: torch.randn(s, generator=g); up = lambda t: t.contiguous().to(dev); x = low(R_(B, 32, H, W) * 2 + R_(B, 32, 1, 1), half); w = low(R_(32, 32, 3, 3) / 12 * big, half); gn, bn = R_(32).abs() + .5, R_(32) * .3; z = x.double()
    if act: z = z.reshape(B, G, -1); z = ((z - z.mean(-1, keepdim=True)) / (z.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view(B, 32, H, W) * gn.double().view(1, -1, 1, 1) + bn.double().view(1, -1, 1, 1); z = F.leaky_relu(z, .01)
    O = F.conv2d(low(z, half).double(), w.double(), padding=1); T = tab(x.double().reshape(B, G, -1), G); blk = lambda z: z.view(B, 2, 16, H, W).permute(0, 1, 3, 4, 2); v = same_table(w)
    if wrong: v[1, 4, 1, 0, 1, 7, 3] += .05
    a = [up(t) for t in (gn, bn, blk(x) if way & 1 else x.permute(0, 2, 3, 1), T, v)]; Y = torch.full((B * 32 * H * W + 64,), 7., dtype=x.dtype, device=dev); S = torch.zeros((B, G1, 3), dtype=torch.int64, device=dev); over = torch.zeros(B, dtype=torch.int32, device=dev); e = L.samex(q, int(half), act, way, B, H, W, G, 1e-5, *[p(t) for t in a], p(Y), p(S), G1, p(over)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    y = Y[:-64].cpu(); y = y.view(B, 2, H, W, 16).permute(0, 1, 4, 2, 3).reshape(B, 32, H, W) if way & 2 else y.view(B, H, W, 32).permute(0, 3, 1, 2); tail = bool((Y[-64:] == 7).all()); st = 10 if half else 7; u = 2. ** (torch.floor(torch.log2(O.abs().clamp(min=1e-3))) - st); d = (y.double() - O).abs(); far = float((d / u).max()); slack = float(z.abs().max() * w.double().abs().max()) * 2. ** -st * 2; most = float(((d - .5 * u).clamp(min=0) / slack).max()); other = float((y != low(O, half)).double().mean()); m = max(off(S.cpu(), tab(O.reshape(B, G1, -1), G1), H * W * (32 // G1))); v_ = int((over != 0).sum())
    lib = F.conv2d(up(low(z, half)), up(w), padding=1).cpu().double() if dev == 'cuda' and not act and half else None; worst = lambda y: float(((y - O).abs() - .5 * u).clamp(min=0).max() / O.abs().max()); beside = '' if lib is None else f' | beyond half a step {worst(y.double()):.1e} of the largest, the library {worst(lib):.1e}'
    ok = tail and other < (.03 if act else 3e-3) and (most < 1 if act else big > 100 or worst(y.double()) < 5e-6) and (v_ == B if big > 100 else v_ == 0 and m < 3e-6); bad += ok == bool(wrong)
    print('ok ' if ok != bool(wrong) else 'BAD', f'32 to 32 half={int(half)} act={act} way={way} {H}x{W} G={G},{G1} | {other:.1e} with another last digit, most {far:.2f} steps | averages {m:.1e} | flagged {v_}' + beside + ('' if tail else ' | WROTE PAST THE END') + (' (planted error)' if wrong else ''), flush=True)
def spots(L, half, H, W, dev='cpu', q=None, B=3):
    """samex and turnx: the same square in every place of a batch, others between: every byte of its answers and averages must be the same"""
    global bad; from start80 import same_table; setup(L)
    if hasattr(L, 'turnx'): from start80 import turn_table
    g = torch.Generator().manual_seed(9); R_ = lambda *s: torch.randn(s, generator=g); up = lambda t: t.contiguous().to(dev); blk = lambda z: z.view(B, 2, 16, H, W).permute(0, 1, 3, 4, 2); x, r = low(R_(B, 32, H, W) * 2 + R_(B, 32, 1, 1), half), low(R_(B, 32, H, W) + .3, half); n = [up(k) for k in (R_(32).abs() + .5, R_(32) * .3, R_(32).abs() + .5, R_(32) * .3)]; v = up(same_table(low(R_(32, 32, 3, 3) / 12, half))); v2 = up(turn_table(low(R_(64, 32, 3, 3) / 12, half), low(R_(64, 32, 2, 2) / 8, half))) if hasattr(L, 'turnx') else None; out = []
    one_way = lambda t: torch.stack([t[:, 0], t[:, 1] & 0xffffffff, t[:, 2] + (t[:, 1] >> 32)], 1)
    for k in range(B):
        x2, r2 = x.clone(), r.clone(); x2[k], r2[k] = x[0], r[0]; Tx, Tr = (up(tab(z.double().reshape(B, 32, -1), 32)) for z in (x2, r2)); a, b = up(blk(x2)), up(blk(r2)); over = torch.zeros(B, dtype=torch.int32, device=dev); Y = [torch.empty(s, dtype=x.dtype, device=dev) for s in ((B, 2, H, W, 16), (B, H, W, 32), (B, 4, H // 2, W // 2, 16), (B, 4, H // 2, W // 2, 16))]; Q = [torch.zeros((B, c, 3), dtype=torch.int64, device=dev) for c in (32, 64, 64)]
        [t.zero_() for t in Y]; assert L.samex(q, int(half), 2, 3, B, H, W, 32, 1e-5, p(n[0]), p(n[1]), p(a), p(Tx), p(v), p(Y[0]), p(Q[0]), 32, p(over)) == 0 and (not hasattr(L, 'turnx') or L.turnx(q, int(half), 1, B, H, W, p(a), p(Tx), 32, 1e-5, p(n[0]), p(n[1]), p(b), p(Tr), 32, 1e-5, p(n[2]), p(n[3]), p(v2), p(Y[1]), p(Y[2]), p(Q[1]), 64, p(Y[3]), p(Q[2]), 64, p(over)) == 0)
        if dev == 'cuda': torch.cuda.synchronize()
        out.append([y[k].cpu() for y in Y] + [one_way(z[k].cpu()) for z in Q])
    ok = all(torch.equal(a, b) for o in out[1:] for a, b in zip(o, out[0])); bad += not ok; print('ok ' if ok else 'BAD', f'samex and turnx: the same square in {B} places of a batch, half={int(half)} {H}x{W}', flush=True)
JOBS = [(True, 17, 16, 32, 32, 2, 0), (True, 17, 16, 16, 16, 2, 0), (True, 17, 16, 48, 64, 2, 0), (True, 16, 16, 32, 32, 1, 0), (True, 17, 4, 32, 48, 1, 0), (True, 17, 16, 64, 32, 2, 0), (True, 17, 16, 32, 32, 2, 1), (True, 17, 16, 32, 16, 2, 2), (True, 17, 16, 32, 96, 2, 0), (True, 17, 16, 32, 32, 2, 3), (True, 17, 4, 64, 32, 2, 0), (True, 16, 4, 96, 32, 1, 0), (True, 17, 16, 48, 16, 2, 4), (False, 17, 16, 32, 32, 2, 0), (False, 17, 4, 48, 32, 1, 0)]
DRIFT = tuple((k % 4, o + k) for o in (11, 111) for k in range(6))
def every(L, part=(0, 1), dev='cpu', q=None, ways=((0, 0),)):
    n = 0
    for k, a in enumerate(JOBS):
        for wy in ways:
            if n % part[1] == part[0]:
                if dev == 'cpu': L.emu_ways(*wy)
                one(L, *a[:6], seed=k, dev=dev, q=q, wrong=a[6])
            n += 1
    for h in (False, True):
        if n % part[1] == part[0]: place(L, h, 17, 32, 32, dev, q)
        n += 1
    for k, (h, H, W, st, wr) in enumerate(((False, 16, 24, 1., 0), (True, 16, 24, 1., 0), (False, 16, 16, 15., 0), (True, 32, 48, 15., 0), (False, 16, 16, 1., 1), (False, 32, 64, 1., 0))):
        for wy in ways:
            if n % part[1] == part[0]:
                if dev == 'cpu': L.emu_ways(*wy)
                depth(L, h, H, W, st, seed=k, dev=dev, q=q, wrong=wr)
            n += 1
    ways = ways + DRIFT if len(ways) > 1 else ways                                # warps and threads drifting apart at random
    for wy in ways:
        def go(g, *a, **kw):
            nonlocal n
            if n % part[1] == part[0]:
                if dev == 'cpu': L.emu_ways(*wy)
                g(L, *a, dev=dev, q=q, **kw)
            n += 1
        for k, (h, H, W, G, wr) in enumerate(((False, 16, 24, 32, 0), (True, 16, 16, 8, 0), (False, 48, 64, 4, 0), (True, 32, 32, 32, 1))): go(close, h, H, W, G, seed=k, wrong=wr)
        for k, (h, H, W, kw) in enumerate(((False, 64, 32, {}), (True, 32, 64, dict(G=8, Gr=32, G1=16, G2=64, way=1)), (True, 96, 32, dict(G=1, Gr=1, G1=1, G2=1, B=2, way=12)), (True, 64, 64, dict(way=5, B=2)), (False, 32, 32, dict(big=3e4)), (False, 32, 96, dict(B=5)))): go(turned, h, H, W, seed=k, **kw)
        for k, (h, H, W, kw) in enumerate(((False, 64, 16, {}), (True, 32, 48, dict(act=0, way=2, G1=8)), (True, 96, 32, dict(G=8, G1=1, B=2, way=1)), (False, 32, 32, dict(big=3e4, act=0, way=0)), (False, 32, 80, dict(B=5, G=1)), (True, 64, 32, dict(wrong=1)))): go(samed, h, H, W, seed=k, **kw)
        for h, H, W in ((False, 32, 64), (True, 64, 32)): go(spots, h, H, W)
        if dev == 'cuda':                                                       # many regions a block, as the readers use it
            h = True; go(samed, h, 384, 384, seed=21, B=2); go(samed, h, 384, 384, act=0, way=2, seed=22, B=2); go(turned, h, 384, 384, seed=23, way=5, Gr=32, G2=64, B=2); go(spots, h, 384, 384)
    print('ALL GOOD' if not bad else f'{bad} BAD', flush=True); return bad
if __name__ == '__main__': a, b = map(int, sys.argv[2].split('/')); sys.exit(every(ctypes.CDLL(__import__('os').path.abspath(sys.argv[1])), (a, b), ways=((0, 0), (1, 0), (2, 1), (3, 2), (1, 3)) if len(sys.argv) > 3 else ((0, 0),)) > 0)
