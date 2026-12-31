"""the way up on Ampere cards (rise80.cu) against 64-bit arithmetic: python t_rise.py library.so step,step [lazy order | card]"""
import sys, os, ctypes, torch, torch.nn.functional as F
from t_begin import P, i, f, p, low, near
from rise80 import *
bad = 0; cl = lambda t: t.permute(0, 2, 3, 1).contiguous()
def load(so):
    L = ctypes.CDLL(os.path.abspath(so)); L.statsx.argtypes = [P] + [i] * 5 + [P] * 5; L.joinx.argtypes = [P] + [i] * 9 + [f] * 2 + [P] * 14; L.bentx.argtypes = [P] + [i] * 7 + [f] + [P] * 7; L.headx.argtypes = [P] + [i] * 6 + [f] + [P] * 5 + [f, P]; return L
def tab(y, G):
    """three numbers a group: sum * 2^16, squares * 2^32 in two halves; y: (B, C, ...) in 64 bits"""
    z = y.reshape(len(y), G, -1); m = (z.sum(-1) * 65536).round().long(); q = (z * z).sum(-1); hi = q.floor(); return torch.stack([m, ((q - hi) * 4294967296.).round().long(), hi.long()], -1)
def norm(y, g, b, G, eps=1e-5): B, C = y.shape[:2]; z = y.reshape(B, G, -1); mu, va = z.mean(-1), z.var(-1, unbiased=False); return ((z - mu[..., None]) / (va[..., None] + eps).sqrt()).view_as(y) * g.double().view(1, -1, 1, 1) + b.double().view(1, -1, 1, 1)
def step(o, half): return 2. ** (torch.floor(torch.log2(o.abs().clamp(min=.05))) - (10 if half else 7))
def tell(ok, wrong, s):
    global bad; good = bool(ok) != bool(wrong); bad += not good; print('ok ' if good else 'BAD', s + (' (planted error)' if wrong else ''), flush=True)
def answers(Y, o, size, half, flip=0.):
    """farthest from the exact answer in steps of the last digit (what float32 sums of this size may lose beside the rounding is allowed for, and two inputs that lay on the border between two 16-bit numbers and went the other way: flip), and how many have another last digit"""
    Y = Y.double().cpu(); far = (Y - o).abs() / (step(o, half) + size * 2. ** -20 + 2 * flip); return float(far.max()), float((Y != low(o, half).double()).double().mean())
def z3(B, G, dev): return torch.zeros((B, G, 3), dtype=torch.int64, device=dev)
def done(e, dev):
    assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
def stats(L, half, H, W, B=2, G=4, seed=0, dev='cpu', q=None, wrong=0):
    r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); dt = low(R(1), half).dtype
    m, v, w = R(B, 4, H, W) * .5, R(B, 4, H, W).abs() * .2, low(R(16, 16, 3, 3) / 8, half); wt = w.clone()
    if wrong == 1: wt[4, 13, 2, 0] += .02
    if wrong == 2: wt[11, 2, 1, 2] += .02
    Z = torch.full((B, H, W, 16), 7., dtype=dt, device=dev); Q = z3(B, G, dev); over = torch.zeros(B, dtype=torch.int32, device=dev); Fd, V = up(cl(torch.cat([m, v], 1)).view(B, H * W, 8)), up(stat80(wt)); done(L.statsx(q, int(half), B, H, W, G, p(Fd), p(V), p(Z), p(Q), p(over)), dev)
    M = m.double(); far = (M - F.avg_pool2d(M, 5, 1, 2)).abs(); dx = F.pad(M[..., 1:] - M[..., :-1], (0, 1)); dy = F.pad(M[..., 1:, :] - M[..., :-1, :], (0, 0, 0, 1)); z = low(torch.cat([M, v.double(), far, (dx ** 2 + dy ** 2 + 1e-6).sqrt()], 1), half).double()
    o = F.conv2d(z, w.double(), padding=1); a, c = answers(Z, cl(o), cl(F.conv2d(z.abs(), w.double().abs(), padding=1)), half, float(step(z, half).max() * w.double().abs().max())); e, d = near(Q, o, G); tell(a < .6 and c < .02 and max(e, d) < 4e-6 and int(over.sum()) == 0, wrong, f'statistics {B}x{H}x{W} G={G} half={int(half)}: answers at most {a:.2f} steps off, {c:.1e} with another last digit; averages: mean off by {e:.1e} spreads, spread^2 by {d:.1e}')
def join(L, half, H, W, C, N, G, B=2, Gy=16, Gz=4, seed=0, dev='cpu', q=None, wrong=0):
    r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); Y, Z, X, w = (low(t, half) for t in (R(B, C, H, W) * 2 + .3, R(B, 16, H, W) - .2, R(B, N, H // 2, W // 2), R(N, C + 16) / (C + 16) ** .5))
    gy, by, gz, bz, sh = R(C) * .3 + 1, R(C) * .3, R(16) * .3 + 1, R(16) * .3, R(N) * .2; t = dict(w=w.clone(), by=by.clone(), bz=bz.clone(), sh=sh.clone(), X=X.clone())
    if wrong == 1: t['w'][N - 1, C + 13] += .05
    if wrong == 2: t['by'][C - 3] += .05
    if wrong == 3: t['bz'][6] += .05
    if wrong == 4: t['sh'][N // 2] += .03
    if wrong == 5: t['X'][:, N - 2] = X[:, N - 2].roll(1, 1)
    J = low(F.silu(torch.cat([norm(Y.double(), gy, by, Gy), norm(Z.double(), gz, bz, Gz)], 1)), half).double(); big = lambda t: F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False); o = F.conv2d(J, w.double()[..., None, None]) + big(X.double()) + sh.double().view(1, -1, 1, 1); size = F.conv2d(J.abs(), w.double().abs()[..., None, None]) + big(X.double().abs()) + 1
    S = torch.full((B, H, W, N), 7., dtype=Y.dtype, device=dev); Q = z3(B, G, dev); over = torch.zeros(B, dtype=torch.int32, device=dev); d = [up(k) for k in (gy, t['by'], gz, t['bz'], cl(Y), tab(Y.double(), Gy), cl(Z), tab(Z.double(), Gz), joined80(t['w']), cl(t['X']), t['sh'])]
    done(L.joinx(q, int(half), B, H, W, C, N, Gy, Gz, G, 1e-5, 1e-5, *[p(k) for k in d], p(S), p(Q), p(over)), dev)
    a, c = answers(S, cl(o), cl(size), half, float(step(J, half).max() * w.double().abs().max())); e, k = near(Q, o, G); tell(a < .6 and c < .02 and max(e, k) < 4e-6 and int(over.sum()) == 0, wrong, f'join {B}x{H}x{W} {C}+16->{N} G={G} half={int(half)}: answers at most {a:.2f} steps off, {c:.1e} with another last digit; averages: mean off by {e:.1e} spreads, spread^2 by {k:.1e}')
def bent(L, half, H, W, C, Gx, G, B=2, seed=0, dev='cpu', q=None, wrong=0):
    r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); X = low(R(B, C, H, W) * 2 + .3, half); g, b = R(C) * .3 + 1, R(C) * .3; g2 = g.clone(); g2[C - 1] += .1 * (wrong == 1); d = [up(t) for t in (g2, b, cl(X), tab(X.double(), Gx))]
    Y = torch.full((B, H, W, C), 7., dtype=X.dtype, device=dev); Q = z3(B, G, dev); over = torch.zeros(B, dtype=torch.int32, device=dev); done(L.bentx(q, int(half), B, H, W, C, Gx, G, 1e-5, *[p(k) for k in d], p(Y), p(Q), p(over)), dev)
    o = F.silu(norm(X.double(), g, b, Gx)); a, c = answers(Y, cl(o), cl(o.abs() + 1), half); e, k = near(Q, o, G); tell(a < .55 and c < .01 and max(e, k) < 4e-6 and int(over.sum()) == 0, wrong, f'bend {B}x{H}x{W} C={C} G={Gx},{G} half={int(half)}: answers at most {a:.2f} steps off, {c:.1e} with another last digit; averages: mean off by {e:.1e} spreads, spread^2 by {k:.1e}')
def head(L, half, H, W, B=2, seed=0, dev='cpu', q=None, wrong=0):
    r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); X = low(R(B, 24, H, W) * 2 + .3, half); g, b, w = R(24) * .3 + 1, R(24) * .3, low(R(24), half).float(); w2 = w.clone(); w2[7] += .01 * (wrong == 1); d = [up(t) for t in (g, b, cl(X), tab(X.double(), 12), w2)]; Y = torch.full((B, H, W), 7., device=dev)
    done(L.headx(q, int(half), B, H, W, 24, 12, 1e-5, *[p(k) for k in d], .25, p(Y)), dev); o = (F.silu(norm(X.double(), g, b, 12)) * w.double().view(1, -1, 1, 1)).sum(1) + .25; far = float((Y.cpu().double() - o).abs().max()); tell(far < 2e-5, wrong, f'head {B}x{H}x{W} half={int(half)}: at most {far:.1e} off')
def places(L, dev='cpu', q=None, H=48, W=48, B=3):
    """the same square gives the same bytes at every place of a batch"""
    global bad; r = torch.Generator().manual_seed(9); R = lambda *s: torch.randn(s, generator=r); many = lambda t: t[None].expand(B, *t.shape).contiguous().to(dev); up = lambda t: t.contiguous().to(dev); h16 = lambda t: low(t, True); over = torch.zeros(B, dtype=torch.int32, device=dev); out = []
    Fd, V = many(R(H * W, 8)), up(stat80(h16(R(16, 16, 3, 3) / 8))); Z = torch.empty((B, H, W, 16), dtype=torch.float16, device=dev); Q = z3(B, 4, dev); done(L.statsx(q, 1, B, H, W, 4, p(Fd), p(V), p(Z), p(Q), p(over)), dev); out += [Z, Q]; one, no = torch.ones(256, device=dev), torch.zeros(256, device=dev)
    for C, N, G in ((16, 24, 12), (48, 48, 16), (96, 96, 16), (256, 256, 16)): Y, X = many(h16(R(H, W, C))), many(h16(R(H // 2, W // 2, N))); Py = up(tab(Y.cpu().double().permute(0, 3, 1, 2), 16)); J = up(joined80(h16(R(N, C + 16) / (C + 16) ** .5))); S = torch.empty((B, H, W, N), dtype=torch.float16, device=dev); Q2 = z3(B, G, dev); Pz = up(tab(Z.cpu().double().permute(0, 3, 1, 2), 4)); done(L.joinx(q, 1, B, H, W, C, N, 16, 4, G, 1e-5, 1e-5, p(one), p(no), p(one), p(no), p(Y), p(Py), p(Z), p(Pz), p(J), p(X), p(no), p(S), p(Q2), p(over)), dev); S2 = torch.empty_like(S); Q3 = z3(B, G, dev); done(L.bentx(q, 1, B, H, W, N, G, G, 1e-5, p(one), p(no), p(S), p(Q2), p(S2), p(Q3), p(over)), dev); out += [S, Q2, S2, Q3]
    same = all(torch.equal(t[0].view(torch.uint8).cpu(), t[k].view(torch.uint8).cpu()) for t in out for k in range(B)); bad += not same; print('ok ' if same else 'BAD', f'{B} times the same square, all steps: the same bytes {same}', flush=True)
def odd(L, dev='cpu', q=None):
    """NaN, inf and numbers too large are counted for their own square only"""
    global bad; H, W, B = 32, 32, 3; dt = torch.float16; one, no = torch.ones(256, device=dev), torch.zeros(256, device=dev); up = lambda t: t.contiguous().to(dev)
    for what, v in (('NaN', float('nan')), ('inf', float('inf')), ('large', 60000.)):
        r = torch.Generator().manual_seed(3); R = lambda *s: torch.randn(s, generator=r); got = {}
        for spot in (0, 5):
            Fd = up(R(B, H * W, 8)); Fd[1, 77, spot] = v; Z = torch.empty((B, H, W, 16), dtype=dt, device=dev); Q = z3(B, 4, dev); over = torch.zeros(B, dtype=torch.int32, device=dev); V = up(stat80(low(R(16, 16, 3, 3), True))); done(L.statsx(q, 1, B, H, W, 4, p(Fd), p(V), p(Z), p(Q), p(over)), dev); got[f'statsx {spot}'] = over.cpu().tolist()
        for C, N in ((16, 24), (48, 48), (96, 96), (256, 256)):
            for where in ('Y', 'Z', 'X'):
                Y, Z, X = (low(R(*s), True) for s in ((B, H, W, C), (B, H, W, 16), (B, H // 2, W // 2, N))); Py, Pz = (up(tab(t.double().permute(0, 3, 1, 2), g)) for t, g in ((Y, 16), (Z, 4))); dict(Y=Y, Z=Z, X=X)[where][1, 9, 14, -1] = v; S = torch.empty((B, H, W, N), dtype=dt, device=dev); Q = z3(B, 8, dev); over = torch.zeros(B, dtype=torch.int32, device=dev); J, y1, z1, x1 = up(joined80(low(R(N, C + 16), True))), up(Y), up(Z), up(X)
                done(L.joinx(q, 1, B, H, W, C, N, 16, 4, 8, 1e-5, 1e-5, p(one), p(no), p(one), p(no), p(y1), p(Py), p(z1), p(Pz), p(J), p(x1), p(no), p(S), p(Q), p(over)), dev); got[f'joinx {C} {where}'] = over.cpu().tolist()
        X = low(R(B, H, W, 48), True); Px = up(tab(X.double().permute(0, 3, 1, 2), 16)); X[1, 3, 4, 47] = v; x1 = up(X); Y = torch.empty_like(x1); Q = z3(B, 16, dev); over = torch.zeros(B, dtype=torch.int32, device=dev); done(L.bentx(q, 1, B, H, W, 48, 16, 16, 1e-5, p(one), p(no), p(x1), p(Px), p(Y), p(Q), p(over)), dev); got['bentx'] = over.cpu().tolist()
        good = all(o[1] > 0 and o[0] == o[2] == 0 for o in got.values()); bad += not good; print('ok ' if good else 'BAD', f'{what} in the middle square is counted there and nowhere else: {good}' + ('' if good else ' ' + str({k: o for k, o in got.items() if not (o[1] > 0 and o[0] == o[2] == 0)})), flush=True)
LEVELS = ((16, 24, 12), (48, 48, 16), (96, 96, 16), (256, 256, 16))
def every(L, what, dev='cpu', q=None):
    big = dev == 'cuda'; k = dict(dev=dev, q=q)
    for w in what:
        if w == 'stats':
            for n, (h, H, W, B, G) in enumerate(((True, 16, 32, 2, 4), (True, 48, 48, 3, 4), (False, 32, 16, 1, 2), (True, 40, 64, 1, 16)) + (((True, 384, 384, 2, 4), (True, 96, 96, 5, 4), (False, 192, 192, 2, 4)) if big else ())): stats(L, h, H, W, B, G, seed=n, **k)
            for n in (1, 2): stats(L, True, 32, 32, 1, seed=9 + n, wrong=n, **k)
        if w == 'join':
            for n, (C, N, G) in enumerate(LEVELS):
                for h, H, W, B in ((True, 32, 32, 2), (False, 16, 48, 1)) + (((True, 384 >> n, 384 >> n, 3), (False, 384 >> n, 384 >> n, 1)) if big else ()): join(L, h, H, W, C, N, G, B, seed=n, **k)
                for z in (1, 2, 3, 4, 5): join(L, True, 16, 16, C, N, G, 1, seed=20 + z, wrong=z, **k)
        if w == 'bent':
            for n, (h, H, W, C, Gx, G) in enumerate(((True, 48, 40, 24, 12, 12), (True, 24, 24, 256, 16, 16), (False, 32, 32, 48, 16, 16), (True, 20, 28, 96, 16, 8)) + (((True, 384, 384, 24, 12, 12), (True, 192, 192, 48, 16, 16), (True, 96, 96, 96, 16, 16), (True, 48, 48, 256, 16, 16)) if big else ())): bent(L, h, H, W, C, Gx, G, seed=n, **k)
            bent(L, True, 16, 16, 24, 12, 12, seed=30, wrong=1, **k)
        if w == 'head': head(L, True, 48, 40, seed=1, **k); head(L, False, 100, 60, seed=2, **k); head(L, True, 32, 32, seed=3, wrong=1, **k)
        if w == 'odd': places(L, dev, q); odd(L, dev, q)
if __name__ == '__main__':
    L = load(sys.argv[1]); what = sys.argv[2].split(',')
    if sys.argv[3:4] == ['card']: torch.set_num_threads(4); every(L, what, 'cuda', torch.cuda.current_stream().cuda_stream)
    else: torch.set_num_threads(1); L.emu_ways(int(sys.argv[3]) if len(sys.argv) > 3 else 0, int(sys.argv[4]) if len(sys.argv) > 4 else 0); every(L, what)
    print('ALL GOOD' if not bad else f'{bad} BAD')
