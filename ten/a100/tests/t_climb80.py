"""lift80.cu and climb80.cu against 64-bit arithmetic without any rounding on the way. The yardstick is what the reader does without it: 1x1 convolution, shift, 3x3 convolution, each rounded to 16 bits (on a card the library's own convolutions, on the stand-in 64-bit sums rounded at the same places). A step may not be further from the exact answers than that, over all and in its worst channel.
    t_climb80.py lift80.so[+climb80.so[+320-256,256-128,..]] [level,clean,end,place,again,flag] [part/of] [emu ways a,b]"""
import sys, os, ctypes, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lift80 as U
CL = torch.channels_last; be = lambda z: F.leaky_relu(z, .01); bad = 0; DEV = 'cpu'; SIZES = {(320, 320): 24, (320, 256): 48, (256, 128): 96, (128, 64): 192, (64, 32): 384}
def say(ok, s): global bad; bad += not ok; print('ok ' if ok else 'BAD', s, flush=True)
def sync(): DEV == 'cuda' and torch.cuda.synchronize()
def queue(): return torch.cuda.current_stream().cuda_stream if DEV == 'cuda' else None
def norm(z, n): v = (z - z.mean((2, 3), keepdim=True)) / (z.var((2, 3), unbiased=False, keepdim=True) + n[3]).sqrt(); return v * n[1].double().view(1, -1, 1, 1) + n[2].double().view(1, -1, 1, 1)
def tab(y): z = y.double().flatten(2); m = (z.sum(-1) * 65536).round().long(); s = (z * z).sum(-1); hi = s.floor(); return torch.stack([m, ((s - hi) * 4294967296.).round().long(), hi.long()], -1)      # exact averages as the steps keep them
def means(P, n): t = P.double(); m = t[..., 0] / 65536 / n; return m, (t[..., 2] + t[..., 1] / 4294967296.) / n - m * m
whole = lambda P: torch.stack([P[..., 0], P[..., 1] & 0xffffffff, P[..., 2] + (P[..., 1] >> 32)], -1)                      # the same number however its two halves were added up
sixteens = lambda z: z.reshape(len(z), z.shape[1] // 8, 8, z.shape[2], z.shape[3] // 16, 8, 2).permute(0, 3, 4, 1, 6, 5, 2).contiguous()
back16 = lambda z: z.permute(0, 3, 6, 1, 2, 5, 4).reshape(z.shape[0], z.shape[3] * 8, z.shape[1], z.shape[2] * 16)
blocks = lambda z: z.reshape(len(z), z.shape[1] // 16, 16, *z.shape[2:]).permute(0, 1, 3, 4, 2).contiguous()
class Net:
    """one level's weights and pictures, made up; `x` raw answers of the level below or (bent) already bent"""
    def __init__(s, CI, C, h, B, seed=0, bent=False, big=1.):
        g = torch.Generator().manual_seed(seed); N = lambda *a: torch.randn(a, generator=g).to(DEV); low = lambda z: z.half(); s.CI, s.C, s.h, s.B, s.bent = CI, C, h, B, bent; H = 2 * h
        x = N(B, CI, h, h) * 2 + N(B, CI, 1, 1); s.x = low(be(x) if bent else x); s.k = low(be(N(B, C, H, H) + .2)); s.w1, s.sh, s.w3 = low(N(4 * C, CI, 1, 1) / CI ** .5), low(N(C) * .4).float(), low(N(C, 2 * C, 3, 3) / (18 * C) ** .5 * big); s.n = (CI, N(CI).abs() + .5, N(CI) * .3, 1e-5); s.nb = (C, N(C).abs() + .5, N(C) * .3, 1e-5)
    def entry(s): return s.w1, s.sh, (s.w3, None, s.nb, 1)
    def places(s, u): return u.view(len(u), 2, 2, s.C, s.h, s.h).permute(0, 3, 4, 1, 5, 2).reshape(len(u), s.C, 2 * s.h, 2 * s.h)
    def exact(s, r=lambda z: z):
        """in 64 bits; r: rounding after every step that writes 16-bit numbers"""
        b = s.sh.double().view(1, -1, 1, 1); u = s.x.double() if s.bent else r(be(norm(s.x.double(), s.n))); u = r(r(s.places(F.conv2d(u, s.w1.double()))) + b); return r(F.conv2d(torch.cat((u, s.k.double()), 1), s.w3.double(), padding=1))
    def today(s):
        if DEV != 'cuda': return s.exact(lambda z: z.half().double())
        x = s.x if s.bent else be(norm(s.x.double(), s.n)).half(); cl = lambda z: z.contiguous(memory_format=CL); u = F.conv2d(cl(x), s.w1); u = (s.places(u).float() + s.sh.view(1, -1, 1, 1)).half(); return F.conv2d(cl(torch.cat((u, s.k), 1)), cl(s.w3), padding=1).double()
    def go(s, L, W=None, xl=0, kl=0, end=False, times=1):
        """the step(s): answers as (B, C, H, W), averages, marks"""
        x = {0: lambda z: z.contiguous(memory_format=CL), 1: blocks, 3: sixteens}[xl](s.x); k = {0: lambda z: z.contiguous(memory_format=CL), 1: blocks}[kl](s.k); over = torch.zeros(s.B, dtype=torch.int32, device=DEV); T = None if s.bent else tab(s.x); keep = []; q = queue()
        def sums(B, G): keep.append(torch.full((B * G * 3 + 64,), 0, dtype=torch.int64, device=DEV)); return keep[-1].data_ptr()
        W = W or U.level(s.entry()); y, P = U.up(L, q, True, x, T, s.n, W, k, sums, over); o = U.end(L, q, True, y, P, s.nb, s.v, .1) if end else None; sync(); Q = keep[-1][:s.B * s.C * 3].view(s.B, s.C, 3); assert not keep[-1][s.B * s.C * 3:].any(), 'averages past the end'; return y, Q, over, o
def told(y, O): d = (y - O).abs(); return float(d.mean() / O.abs().mean()), float((d.mean((0, 2, 3)) / O.abs().mean((0, 2, 3))).max())
def level(L, CI, C, h, B=2, seed=0, bent=False, xl=0, kl=0, wrong=0):
    s = Net(CI, C, h, B, seed, bent); O = s.exact(); W = U.level(s.entry()); n = 4 * h * h
    if wrong and 'M' in W:                                                       # a weight of what comes from below, one of what comes across, a piece of the shift
        k = 'M' if wrong < 3 else 'add'; W[k] = W[k].clone(); f = W[k].flatten(); nb = CI // 16 * 16 * 256 * (4 if C % 64 == 0 else 2); j = {1: nb * 5 // 7 | 1, 2: nb + (f.numel() // len(W['M']) - nb) * 5 // 7 | 1, 3: f.numel() // len(W['M']) // 2 | 1}[wrong]; f[j] += .15 if wrong < 3 else .05
    elif wrong: k = [k for k in W if k.startswith('V')][(wrong - 1) % 2] if wrong < 3 else 'sh'; W[k] = W[k].clone(); f = W[k].flatten(); j = (f.numel() * 5 // 7) | 1; f[j] += .15 if wrong < 3 else .05
    y, P, over, _ = s.go(L, W, xl, kl); y = back16(y).double(); a, t = told(y, O), told(s.today(), O); av = lambda T: (lambda m, v: max(float(((m - O.mean((2, 3))).abs() / O.std((2, 3))).max()), float((v / O.var((2, 3), unbiased=False) - 1).abs().max())))(*means(T, n)); m, mt = av(P), av(tab(s.today()))
    # what the level above sees: the answers bent with their averages. An error of a channel's mean that answers and averages share falls out there; the averages have to fit the step's own answers
    see = lambda y, P: (lambda m, v: be((y - m[..., None, None]) / (v[..., None, None] + s.nb[3]).sqrt() * s.nb[1].double().view(1, -1, 1, 1) + s.nb[2].double().view(1, -1, 1, 1)))(*means(P, n)); E = be(norm(O, s.nb)); c, d = told(see(y, whole(P)), E), told(see(s.today(), tab(s.today())), E); fit = (lambda A, B: max(float(((A[0] - B[0]).abs() / B[1].sqrt()).max()), float((A[1] / B[1] - 1).abs().max())))(means(whole(P), n), means(tab(y), n)); own = 'M' in W
    ok = a[0] <= 1.02 * t[0] and a[1] <= 1.15 * t[1] and c[0] <= 1.02 * d[0] and c[1] <= 1.15 * d[1] and fit <= .004 / (2 * h) and (own or m <= max(mt, 2e-6)) and not over.any(); say(ok != bool(wrong), f'level {CI} -> {C} at {2 * h}x{2 * h} B={B} bent={int(bent)} layouts {xl} {kl} | mean error {a[0]:.3e}, today {t[0]:.3e}; worst channel {a[1]:.3e}, today {t[1]:.3e}; averages {m:.1e}, today {mt:.1e}, against its own answers {fit:.1e}; bent {c[0]:.3e} {c[1]:.3e}, today {d[0]:.3e} {d[1]:.3e} | marked {int((over != 0).sum())}' + (' (planted error)' if wrong else ''))
def end(L, h, B=2, seed=0, wrong=0):
    """the last level and the end of the net together against exact arithmetic"""
    s = Net(64, 32, h, B, seed); g = torch.Generator().manual_seed(seed + 99); s.v = torch.randn(32, generator=g).to(DEV) / 6; v = s.v.double(); f = lambda y: torch.einsum('c,bcyx->byx', v, be(norm(y, s.nb)))[:, None] + .1; O = f(s.exact()); t = s.today(); y = be(norm(t, s.nb)).half(); T = (F.conv2d(y.contiguous(memory_format=CL), s.v.half().view(1, 32, 1, 1)).float() + .1).double() if DEV == 'cuda' else f(t).half().double()
    if wrong: s.v = s.v.clone(); s.v[19] += .02
    o = s.go(L, xl=3 if h % 16 == 0 else 0, end=True)[3].double(); a, t = told(o, O)[0], told(T, O)[0]; say((a <= 1.02 * t) != bool(wrong), f'last level and end at {2 * h}x{2 * h} B={B} | mean error {a:.3e}, today {t:.3e}' + (' (planted error)' if wrong else ''))
def place(L, CI, C, h, bent=False, B=5, xl=0):
    """the same square in every place of a batch, others round it: every byte of answers and averages the same"""
    s = Net(CI, C, h, B, 5, bent); s.v = torch.ones(32, device=DEV) / 9; x, k, out = s.x, s.k, []
    for n in range(B): s.x, s.k = x.clone(), k.clone(); s.x[n], s.k[n] = x[0], k[0]; y, P, _, o = s.go(L, xl=xl, end=C == 32); out.append((y[n].clone(), whole(P[n])) + ((o[n].clone(),) if C == 32 else ()))
    say(all(torch.equal(a, b) for o in out[1:] for a, b in zip(o, out[0])), f'the same square in {B} places of a batch, {CI} -> {C} at {2 * h}x{2 * h}')
def again(L, CI, C, h, bent=False, B=4, times=60, xl=0):
    """pass after pass the same bytes"""
    s = Net(CI, C, h, B, 7, bent); s.v = torch.ones(32, device=DEV) / 9; r = lambda: (lambda y, P, _, o: (y, whole(P)) + ((o,) if C == 32 else ()))(*s.go(L, xl=xl, end=C == 32)); a = r(); n = sum(not all(torch.equal(p, q) for p, q in zip(r(), a)) for _ in range(times)); say(n == 0, f'{times} passes, {CI} -> {C} at {2 * h}x{2 * h}, {B} squares: {n} with other bytes')
def flag(L, CI, C, h, bent=False, B=4, xl=0):
    """a number that is none, an infinite one, too large ones: marked for their own square, the others come out as before"""
    s = Net(CI, C, h, B, 3, bent); y0, P0, over, _ = s.go(L, xl=xl); assert not over.any(); x, k = s.x, s.k; r = []
    for what, v, w in (('none', float('nan'), 'k'), ('infinite', float('inf'), 'k'), ('too large', 6e4, 'k'), ('none', float('nan'), 'x'), ('infinite', float('inf'), 'x')):
        s.x, s.k = x.clone(), k.clone(); z = s.k if w == 'k' else s.x; z[2, 3, 2 * h - 1 if w == 'k' else h - 1, 0] = v
        if what == 'too large': z[2] = v
        s2 = s; T = tab
        if w == 'x' and not bent: s.x = x.clone(); keep = globals()['tab']; bad_ = s.x.clone(); bad_[2, 3, h - 1, 0] = v; globals()['tab'] = lambda y, t=tab(x): t; s.x = bad_
        y, P, over, _ = s.go(L, xl=xl)
        if w == 'x' and not bent: globals()['tab'] = keep
        o = [int(q != 0) for q in over]; r.append((f'{what} in {w}: {o}', o == [int(j == 2) for j in range(B)] and all(torch.equal(y[j], y0[j]) and torch.equal(whole(P[j]), whole(P0[j])) for j in range(B) if j != 2)))
    say(all(a[1] for a in r), f'marks, {CI} -> {C} at {2 * h}x{2 * h}: ' + '; '.join(a[0] + ('' if a[1] else ' WRONG') for a in r))
def run(L, what, dev='cuda', part=(0, 1)):
    global DEV; DEV = dev; card = dev == 'cuda'; n = -1; have = [a for a in SIZES if U.level(Net(*a, 8, 1).entry()) is not None]; print('levels with a step:', have, flush=True)
    def go(f, *a, **kw):
        nonlocal n; n += 1
        if n % part[1] == part[0]: f(L, *a, **kw)
    with torch.inference_mode():
        for k, (CI, C) in enumerate(have):
            own = (CI, C) in U.CLIMB; h = SIZES[CI, C] // 2; b = CI == 320 and not own; small = max(8, 12 * (h == 12)); xl = 3 if h % 16 == 0 else 0; s16 = h if own and (card or CI == 320) else 16 if h % 16 == 0 or CI != 320 else small
            if 'level' in what or 'clean' in what:                               # clean: without the planted weights
                if card: go(level, CI, C, h, B=3, seed=k, bent=b, xl=xl); go(level, CI, C, h, B=2, seed=k + 9, bent=b, xl=0, kl=int(C != 32 and not own))
                go(level, CI, C, s16, seed=k + 20, bent=b); go(level, CI, C, s16, B=3, seed=k + 30, bent=b, xl=(3 if s16 % 16 == 0 else 0) if own else 1)
                for w in (1, 2, 3) if 'level' in what else (): go(level, CI, C, s16, seed=k + 40 + w, bent=b, wrong=w)
            if 'place' in what: go(place, CI, C, h if card else s16, bent=b)
            if 'again' in what and card: go(again, CI, C, h, bent=b, B=16)
            if 'flag' in what: go(flag, CI, C, s16, bent=b)
        if 'end' in what and (64, 32) in have:
            if card: go(end, 192)
            go(end, 16); go(end, 16, seed=1, wrong=1)
    print('ALL GOOD' if not bad else f'{bad} BAD', flush=True); return bad
if __name__ == '__main__':
    so = sys.argv[1].split('+'); L = U.setup(ctypes.CDLL(os.path.abspath(so[0])));
    if len(so) > 1: U.setup_climb(ctypes.CDLL(os.path.abspath(so[1])), tuple(tuple(map(int, v.split('-'))) for v in so[2].split(',')) if len(so) > 2 else ((320, 256), (256, 128), (128, 64), (64, 32)))
    card = not hasattr(L, 'emu_ways'); what = sys.argv[2].split(',') if len(sys.argv) > 2 else ['level', 'end', 'place', 'again', 'flag']; part = tuple(map(int, sys.argv[3].split('/'))) if len(sys.argv) > 3 else (0, 1)
    if not card and len(sys.argv) > 4: L.emu_ways(*map(int, sys.argv[4].split(',')))
    sys.exit(run(L, what, 'cuda' if card else 'cpu', part) > 0)
