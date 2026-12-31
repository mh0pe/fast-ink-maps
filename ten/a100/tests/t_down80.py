"""convolutions with step 2 on the A100 (down80.cu) against 64-bit arithmetic, in bfloat16 and float16; a square alone and among others; numbers that are too large.
python t_down.py ./lib.so k/n [ways]: the k-th of n parts of all tests on the stand-in; ways: all, or a list like 0,11 1,13 (see emu_ways)"""
import sys, ctypes, torch, torch.nn.functional as F
from down80 import *
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; p = lambda t: None if t is None else t.data_ptr(); bad = 0; count = 0
def low(t, half): return t.to(torch.float16 if half else torch.bfloat16)
def tab(y, G):
    """a square's three numbers a group (sum * 2^16, squares * 2^32 in two halves), exact; y: (B, C, places) in 64-bit floats"""
    B = len(y); z = y.reshape(B, G, -1); m = (z.sum(-1) * 65536).round().long(); q = (z * z).sum(-1) * 4294967296.; hi = (q / 4294967296.).floor(); return torch.stack([m, (q - hi * 4294967296.).round().long(), hi.long()], -1)
def off(a, b, n):
    """how far averages (against the spread) and squares are off"""
    m = lambda t: t[..., 0].double() / 65536 / n; s = lambda t: (t[..., 1].double() + t[..., 2].double() * 4294967296.) / 4294967296. / n; v = (s(b) - m(b) ** 2).clamp(min=1e-12).sqrt(); return float(((m(a) - m(b)).abs() / v).max()), float((s(a) / s(b) - 1).abs().max())
one_way = lambda t: torch.stack([t[..., 0], t[..., 1] & 0xffffffff, t[..., 2] + (t[..., 1] >> 32)], -1)           # the same total written the same way
ulp = lambda a, half: 2. ** (torch.floor(torch.log2(a.abs().clamp(min=1e-3))) - (10 if half else 7))
def say(ok, wrong, msg):
    global bad, count; good = bool(ok) != bool(wrong); bad += not good; count += 1; print('ok ' if good else 'BAD', msg + (' (planted error)' if wrong else ''), flush=True)
def setup(L):
    if hasattr(L, 'stem5x'): L.stem5x.argtypes = [P] + [i] * 6 + [P] * 5
    L.downx.argtypes = [P] + [i] * 12 + [f] + [P] * 8
NM = ('bf16', 'fp16'); wait = lambda dev: torch.cuda.synchronize() if dev == 'cuda' else None
def run_stem(L, half, x, w, G=4, dev='cpu', q=None, spoil=None):
    """x: (B, D, 2H, 2W), w: (16, 3, 5, 5), both already 16 bits wide -> answers, sums, over"""
    setup(L); B, D, H, W = *x.shape[:2], x.shape[2] // 2, x.shape[3] // 2; up = lambda t: t.contiguous().to(dev); X = torch.zeros((B, 2 * H, 2 * W, 24), dtype=x.dtype); X[..., 1:1 + D] = x.permute(0, 2, 3, 1); V = lens(w)
    if spoil: V[7, 0, 40, 3] += .02
    X, V, over = up(X), up(V), torch.zeros(B, dtype=torch.int32, device=dev); Y = torch.full((B * D, H, W, 16), 7., dtype=x.dtype, device=dev); Q = torch.zeros((B, G, 3), dtype=torch.int64, device=dev); e = L.stem5x(q, int(half), B, H, W, D, G, p(X), p(V), p(Y), p(Q), p(over)); assert e == 0, e; wait(dev); return Y.cpu(), Q.cpu(), over.cpu()
def pictures(half, B, D, H, W, seed): r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); return low(R(B, D, 2 * H, 2 * W), half), low(R(16, 3, 5, 5) * .2, half)
def stem(L, half, D, G, H, W, B, wrong, seed=0, dev='cpu', q=None):
    """H, W: of the answer. The unit adds in 32-bit floats: allowed is half a last digit and a few of theirs, measured by the sum of the sizes"""
    x, w = pictures(half, B, D, H, W, seed); Y, Q, over = run_stem(L, half, x, w, G, dev, q, wrong)
    y = F.conv3d(x[:, None].double(), w[:, None].double(), stride=(1, 2, 2), padding=(1, 2, 2)); o = y.permute(0, 2, 3, 4, 1).reshape(B * D, H, W, 16); r = F.conv3d(x[:, None].double().abs(), w[:, None].double().abs(), stride=(1, 2, 2), padding=(1, 2, 2)).permute(0, 2, 3, 4, 1).reshape(B * D, H, W, 16); d = ((Y.double() - o).abs() - r * 2. ** -22).clamp(min=0).div(ulp(o, half)).max(); n = float((Y != low(o, half)).double().mean()); a, b = off(Q, tab(y.reshape(B, 16, -1), G), H * W * D * (16 // G)); ok = d < .52 and n < 2e-3 and a < 1e-6 and b < 2e-6 and int(over.sum()) == 0
    say(ok, wrong, f'stem5 {NM[half]} D={D} G={G} {H}x{W} B={B}: most {float(d):.3f} steps off, other last digit {n:.1e}; averages off by {a:.1e}, squares {b:.1e}')
def stem_place(L, half, D, H, W, dev='cpu', q=None, B=5):
    x, w = pictures(half, B, D, H, W, 5); out = []
    for k in range(B): z = x.clone(); z[k] = x[0]; Y, Q, _ = run_stem(L, half, z, w, 4, dev, q); out.append([one_way(Q[k]), Y[k * D:k * D + D]])
    say(all(torch.equal(a, b) for o in out[1:] for a, b in zip(o, out[0])), 0, f'stem5 {NM[half]}: the same square in {B} places of a batch, {H}x{W}')
def stem_loud(L, half, D, H, W, dev='cpu', q=None, B=4):
    """numbers that are too large, or none, are counted for their own square only, and the others stay as they are"""
    x, w = pictures(half, B, D, H, W, 6); Y0, Q0, o0 = run_stem(L, half, x, w, 4, dev, q); big = 6e4 if half else 1e30; z = x.clone(); z[1, 3, 5, 6] = big; z[3, D - 1, 2 * H - 1, 2 * W - 1] = float('inf') if half else float('nan'); Y, Q, o = run_stem(L, half, z, w * 8, 4, dev, q); Y2, Q2, o2 = run_stem(L, half, x, w * 8, 4, dev, q)
    say(int(o0.sum()) == 0 and int(o2.sum()) == 0 and o[1] > 0 and o[3] > 0 and o[0] == 0 and o[2] == 0 and all(torch.equal(Y[k * D:k * D + D], Y2[k * D:k * D + D]) and torch.equal(one_way(Q[k]), one_way(Q2[k])) for k in (0, 2)), 0, f'stem5 {NM[half]}: numbers too large in two of {B} squares: over = {o.tolist()}')
blocks = lambda t, c: t.permute(0, 2, 3, 4, 1).reshape(len(t) * t.shape[2], *t.shape[3:], c // 16, 16).permute(0, 3, 1, 2, 4); last = lambda t: t.permute(0, 2, 3, 4, 1).flatten(0, 1)
def run_shape(L, half, x, w, g, b, Ga, Gb, way, kind, dev='cpu', q=None, spoil=None, Px=None):
    """x: (B, C, D, 2H, 2W), w: (CO, C, 3, 3, 3) -> answers as they lie, sums, over"""
    setup(L); B, C, D, H, W = *x.shape[:3], x.shape[3] // 2, x.shape[4] // 2; CO = len(w); sd = 1 if D > 8 else 2; Do = D // sd; V = shrink(w, sd); up = lambda t: t.contiguous().to(dev)
    if spoil: V = V.clone(); V[(3, len(V) // 2 + 3, -1)[spoil - 1]] += .1
    X = up(blocks(x, C) if way & 1 else last(x)); Px = up(tab(x.double().reshape(B, C, -1), Ga) if Px is None else Px); over = torch.zeros(B, dtype=torch.int32, device=dev); Y = torch.full((B * Do, CO // 16, H, W, 16) if way & 2 else (B * Do, H, W, CO), 7., dtype=x.dtype, device=dev); Q = torch.zeros((B, Gb, 3), dtype=torch.int64, device=dev); V, g, b = up(V), up(g), up(b)
    e = L.downx(q, int(half), way, kind, B, H, W, D, C, CO, sd, Ga, Gb, 1e-5, p(g), p(b), p(X), p(Px), p(V), p(Y), p(Q), p(over)); assert e == 0, (e, D, C, CO, sd, kind); wait(dev); return Y.cpu(), Q.cpu(), over.cpu()
def numbers(half, B, C, CO, D, H, W, seed): r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); return low(R(B, C, D, 2 * H, 2 * W) * (R(1, C, 1, 1, 1).abs() + .3), half), low(R(CO, C, 3, 3, 3) / (27 * C) ** .5, half), R(C).abs() + .5, R(C) * .3
def shape(L, half, D, C, CO, Ga, Gb, H, W, B, way, kind, wrong, seed=0, dev='cpu', q=None):
    """H, W: of the answer"""
    sd = 1 if D > 8 else 2; Do = D // sd; x, w, g, b = numbers(half, B, C, CO, D, H, W, seed); Y, Q, over = run_shape(L, half, x, w, g, b, Ga, Gb, way, kind, dev, q, wrong)
    z = x.double().reshape(B, Ga, -1); mu, va = z.mean(-1), z.var(-1, unbiased=False); z = ((z - mu[..., None]) / (va[..., None] + 1e-5).sqrt()).view_as(x) * g.double().view(1, -1, 1, 1, 1) + b.double().view(1, -1, 1, 1, 1); z = F.silu(z); y = F.conv3d(low(z, half).double(), w.double(), stride=(sd, 2, 2), padding=1); o = (blocks(y, CO) if way & 2 else last(y)); u = ulp(o, half); d = (Y.double() - o).abs()
    slack = float(z.abs().amax() * w.double().abs().amax()) * 2. ** -(10 if half else 7) * 2; most = float((d - .5 * u).clamp(min=0).max()) / slack; other = float((Y != low(o, half)).double().mean()); a, c = off(Q, tab(y.reshape(B, CO, -1), Gb), H * W * Do * (CO // Gb)); ok = most < 1 and other < .03 and a < 3e-5 and c < 3e-5 and int(over.sum()) == 0
    say(ok, wrong, f'down {C}->{CO} {NM[half]} D={D} step {sd} {H}x{W} Ga={Ga} way={way} kind={kind} B={B}: {other:.1e} with another last digit, most {float((d / u).max()):.2f} steps ({most:.2f} of what one other digit going in explains); averages off by {a:.1e}, squares {c:.1e}')
def shape_place(L, half, D, C, CO, Ga, Gb, H, W, way, kind=0, dev='cpu', q=None, B=5):
    x, w, g, b = numbers(half, B, C, CO, D, H, W, 9); Do = D if D > 8 else D // 2; out = []
    for k in range(B): z = x.clone(); z[k] = x[0]; Y, Q, _ = run_shape(L, half, z, w, g, b, Ga, Gb, way, kind, dev, q); out.append([one_way(Q[k]), Y[k * Do:k * Do + Do]])
    say(all(torch.equal(a, b) for o in out[1:] for a, b in zip(o, out[0])), 0, f'down {C}->{CO} {NM[half]} D={D} {H}x{W} kind={kind}: the same square in {B} places of a batch')
def shape_batch(L, half, D, C, CO, Ga, Gb, way, dev='cpu', q=None, sizes=(1, 2, 3, 5)):
    """the same square in batches of different sizes: the same bytes (a square's cuts must not depend on the batch)"""
    H = W = BIG[C, CO][dev == 'cpu']; x, w, g, b = numbers(half, max(sizes), C, CO, D, H, W, 9); Do = D if D > 8 else D // 2; out = []
    for n in sizes: Y, Q, _ = run_shape(L, half, x[:n], w, g, b, Ga, Gb, way, 0, dev, q); out.append([one_way(Q[0]), Y[:Do]])
    say(all(torch.equal(a, b) for o in out[1:] for a, b in zip(o, out[0])), 0, f'down {C}->{CO} {NM[half]} {H}x{W}: the same square in batches of {sizes}')
BIG = {(16, 32): (96, 32), (32, 48): (48, 32), (48, 64): (24, 24), (48, 96): (96, 16), (96, 256): (48, 24)}          # on a card, on the stand-in
def shape_loud(L, half, D, C, CO, Ga, Gb, H, W, way, kind=0, dev='cpu', q=None, B=4):
    """an infinite number, and a bent one far below what the shared division can take, are counted for their own square only; large but fair ones (-120 times the spread) aren't"""
    x, w, g, b = numbers(half, B, C, CO, D, H, W, 6); Do = D if D > 8 else D // 2; g[:] = 1; b[:] = 0; Px = tab(x.double().reshape(B, C, -1), Ga); one = torch.zeros((B, Ga, 3), dtype=torch.int64); n = 4 * H * W * D * (C // Ga); one[..., 2] = n; x[0, 3, 1, 2, 2] = -120; x[0, 1, 1, 2, 2] = 50; x[0, 5, 1, 2, 2] = -120; x[0, 7, 1, 2, 2] = 50; Y0, Q0, o0 = run_shape(L, half, x, w, g, b, Ga, Gb, way, kind, dev, q, Px=one)
    z = x.clone(); z[1, C - 1, D - 1, 2 * H - 1, 2 * W - 1] = float('inf'); z[3, 0, 0, 0, 0] = float('nan'); Y, Q, o = run_shape(L, half, z, w, g, b, Ga, Gb, way, kind, dev, q, Px=one)
    y = F.conv3d(low(F.silu(x.double()), half).double(), w.double(), stride=(1 if D > 8 else 2, 2, 2), padding=1); t = (blocks(y, CO) if way & 2 else last(y)); near = float((Y0[:Do].double() - t[:Do]).abs().max())
    say(int(o0.sum()) == 0 and o[1] > 0 and o[3] > 0 and o[0] == 0 and o[2] == 0 and near < (.02 if half else .16) and all(torch.equal(Y[k * Do:k * Do + Do], Y0[k * Do:k * Do + Do]) and torch.equal(one_way(Q[k]), one_way(Q0[k])) for k in (0, 2)), 0, f'down {C}->{CO} {NM[half]} kind={kind}: numbers too large in two of {B} squares: over = {o.tolist()}, others {o0.tolist()}; -120 and 50 side by side: {near:.1e} off')
def shape_far(L, half, D, C, CO, Ga, Gb, H, W, way, kind=0, dev='cpu', q=None, B=4, wrong=0):
    """numbers down to -5000 (and up to 5000) after the averages. First every square is full of them, then one among normal ones. Nothing may be counted in `over`, every square has to be right against 64-bit arithmetic, and the normal ones have to keep every byte although their borders load the loud one's numbers"""
    x0, w, g, b = numbers(half, B, C, CO, D, H, W, 8); w = low(w.double() * .25, half); g[:] = 1; b[:] = 0; sd = 1 if D > 8 else 2; Do = D // sd; one = torch.zeros((B, Ga, 3), dtype=torch.int64); one[..., 2] = 4 * H * W * D * (C // Ga)          # these averages (mean 0, variance 1) leave the numbers as they are
    r = torch.Generator().manual_seed(77); R = lambda: torch.rand(x0.shape, generator=r); size = 10 ** (R() * 4.7 - 1); size = size.clamp(max=5000); deep = torch.where(R() < .5, -size, x0.float()); wide = torch.where(R() < .5, -size, size); wide[:, :, :, ::3, ::5] = torch.where(torch.arange(C).view(1, -1, 1, 1, 1) % 4 < 2, 200., -200.) * torch.where(torch.arange(C).view(1, -1, 1, 1, 1) % 2 < 1, 1., -1.) * 1.; wide[:, :, :, 1::3, 1::5] = -5000.
    def check(x, name, slack2=0):          # answers and averages of every square against 64-bit arithmetic
        Y, Q, over = run_shape(L, half, x, w, g, b, Ga, Gb, way, kind, dev, q, Px=one); z = F.silu(x.double() / (1 + 1e-5) ** .5); y = F.conv3d(low(z, half).double(), w.double(), stride=(sd, 2, 2), padding=1); o = (blocks(y, CO) if way & 2 else last(y)); u = ulp(o, half); d = (Y.double() - o).abs(); out = []
        for k in range(B):
            s = slice(k * Do, k * Do + Do); slack = float(z[k].abs().amax() * w.double().abs().amax()) * 2. ** -(10 if half else 7) * 2; a, c = off(Q[k:k + 1], tab(y[k:k + 1].reshape(1, CO, -1), Gb), H * W * Do * (CO // Gb)); m = float((d[s] - .5 * u[s]).clamp(min=0).max()) / slack; out.append((m if m == m else 9e9, a if a == a else 9e9, c if c == c else 9e9, int(over[k])))
        good = all(m < 1 and a < (3e-5 if half else 3e-4) and c < (3e-5 if half else 3e-4) and v == 0 for m, a, c, v in out); return good, Y, Q, f'{name}: worst {max(e[0] for e in out):.2f} of what one other digit explains, averages {max(e[1] for e in out):.1e}, squares {max(e[2] for e in out):.1e}, over {[e[3] for e in out]}'
    A = low(deep, half); A[1::2] = low(wide, half)[1::2]; g1, _, _, m1 = check(A, 'all far'); g0, Y0, Q0, m0 = check(x0, 'normal'); z = x0.clone(); z[1] = low(wide, half)[1]; g2, Y2, Q2, m2 = check(z, 'one far'); same = all(torch.equal(Y2[k * Do:k * Do + Do], Y0[k * Do:k * Do + Do]) and torch.equal(one_way(Q2[k]), one_way(Q0[k])) for k in range(B) if k != 1)
    say(g0 and g1 and g2 and same, wrong, f'down {C}->{CO} {NM[half]} kind={kind} way={way}: numbers from -5000 to 5000 after the averages: {m1}; {m2}; the others keep their bytes: {same}')
K1, K2, K3, K4, K5 = (21, 16, 32, 4, 8), (21, 32, 48, 8, 8), (21, 48, 64, 8, 8), (8, 48, 96, 16, 16), (4, 96, 256, 16, 16); G_ = lambda k, Ga: (*k[:3], Ga, k[4])
NK = {k: 3 if __import__('os').environ.get('MORE') else 1 for k in (K1, K2, K3, K4, K5)}          # so many kinds of each (3 with -DMORE and MORE=1 here)
SMALL = {K1: (16, 16), K2: (16, 8), K3: (8, 8), K4: (16, 8), K5: (24, 8)}; MORE_ = {K1: ((48, 32), (32, 16)), K2: ((32, 24), (16, 40)), K3: ((24, 24), (8, 32)), K4: ((48, 24), (16, 40)), K5: ((24, 24), (24, 40))}
# half, (D, C, CO, Ga, Gb), H, W, B, way, kind, planted error
ODD = {K1: 1, K2: 1, K3: 3, K4: 3, K5: 3}; WAY = {K1: 3, K2: 3, K3: 1, K4: 2, K5: 2}
some = lambda k, s, odd=True: [(1, *k, *SMALL[k], 5, WAY[k], s, 0), (1, *k, *MORE_[k][0], 2, 3 - WAY[k], s, 0), (1, *k, *MORE_[k][1], 3, 3, s, 0), (1, *k, *SMALL[k], 3, 0, s, 0)] + [(1, *k, *SMALL[k], 2, WAY[k], s, e) for e in (1, 2, 3)] + [(1, *G_(k, ODD[k]), *SMALL[k], 3, WAY[k], s, 0)] * odd + [(0, *k, *MORE_[k][0], 2, WAY[k], s, 0)] * odd
DOWN = [t for k in NK for t in some(k, 0)] + [(1, *k, *MORE_[k][0], 3, WAY[k], 16 * r, 0) for k in (K1, K2, K3) for r in (1, 2, 3, 4)]
STEM = [(h, 21, 4, *z) for h in (1, 0) for z in ((32, 8, 2, 0), (48, 24, 2, 0), (16, 16, 1, 1), (16, 8, 5, 0))] + [(1, 20, 4, 16, 8, 2, 0), (1, 19, 4, 16, 8, 2, 0), (1, 22, 4, 16, 8, 2, 0)]
def jobs(L, dev='cpu', q=None, what=('stem', '16', '32', '48', '49', '96'), kinds=None, odd=True):
    """every test as a pair: name of the convolution, call. kinds: only these, in float16"""
    nm = lambda k: {16: '16', 32: '32', 48: '48' if k[0] > 8 else '49', 96: '96'}[k[1]]; J = [('stem', lambda a=a, k=k: stem(L, *a, seed=k, dev=dev, q=q)) for k, a in enumerate(STEM)]
    for h in (1, 0): J += [('stem', lambda h=h: stem_place(L, h, 21, 16, 16, dev, q)), ('stem', lambda h=h: stem_loud(L, h, 21, 16, 8, dev, q))]
    if kinds is not None: J = []
    J += [(nm(a[1:]), lambda a=a, k=k: shape(L, *a, seed=k, dev=dev, q=q)) for k, a in enumerate(DOWN if kinds is None else [t for k in NK if nm(k) in what for s in kinds for t in some(k, s, odd)])]
    for h, s in ((1, 0), (0, 0)) if kinds is None else [(1, s) for s in kinds]: J += [(nm(k), lambda h=h, k=k, s=s: shape_place(L, h, *k, *SMALL[k], WAY[k], s, dev, q)) for k in NK] + [(nm(k), lambda h=h, k=k, s=s: shape_loud(L, h, *k, *SMALL[k], WAY[k], s, dev, q)) for k in NK]
    for h, s in [(1, s) for s in range(12)] + [(0, 0)] if kinds is None else [(1, s) for s in kinds]: J += [(nm(k), lambda h=h, k=k, s=s: shape_far(L, h, *k, *SMALL[k], WAY[k], s, dev, q)) for k in NK if s < NK[k]]
    if kinds is None: J += [(nm(k), lambda k=k: shape_batch(L, 1, *k, WAY[k], dev, q)) for k in NK]
    return [j for j in J if j[0] in what]
def card(L, what):
    global bad, count; bad = count = 0
    for n, g in jobs(L, 'cuda', torch.cuda.current_stream().cuda_stream, what): g()
    print('ALL GOOD' if not bad else f'{bad} BAD', 'of', count, flush=True)
def every(L, part=(0, 1), dev='cpu', q=None, ways=((0, 0),), what=('stem', '16', '32', '48', '49', '96')):
    n = 0
    for wy in ways:
        for _, g in jobs(L, dev, q, what):
            if n % part[1] == part[0]:
                if dev == 'cpu': L.emu_ways(*wy); print('way', *wy, end=' ')
                g()
            n += 1
    print('ALL GOOD' if not bad else f'{bad} BAD', count, flush=True); return bad
WAYS = ((0, 0), (1, 0), (2, 1), (3, 2), (1, 3))
if __name__ == '__main__' and sys.argv[2] == 'card': card(ctypes.CDLL(__import__('os').path.abspath(sys.argv[1])), sys.argv[3].split(',')); sys.exit(bad > 0)
if __name__ == '__main__': a, b = map(int, sys.argv[2].split('/')); w = sys.argv[3:]; sys.exit(every(ctypes.CDLL(__import__('os').path.abspath(sys.argv[1])), (a, b), ways=WAYS if w[:1] == ['all'] else [tuple(map(int, x.split(','))) for x in w] or ((0, 0),)) > 0)
