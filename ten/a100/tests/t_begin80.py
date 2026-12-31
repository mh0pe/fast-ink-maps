"""the volumetric start on Ampere cards (begin80.cu) against 64-bit arithmetic: python t80.py library.so step,step [lazy order | card]"""
import sys, os, ctypes, torch, torch.nn.functional as F
from t_begin import P, i, f, p, low, total, near, picture, table
from begin80 import *
bad = 0
def load(so):
    N = ctypes.CDLL(os.path.abspath(so))
    if hasattr(N, 'fallx'): N.fallx.argtypes = [P] + [i] * 5 + [f] + [P] * 6 + [i, P, i] + [P] * 3
    return N
def step(y, half, least=.1): return 2. ** (torch.floor(torch.log2(y.abs().clamp(min=least))) - (10 if half else 7))
def bent(y, G, g, b):
    """norm and SiLU in 64 bits: y (B, 16, layers, H, W)"""
    v = y.reshape(len(y), G, -1); v = ((v - v.mean(-1, keepdim=True)) / (v.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view_as(y); s = (1, -1, 1, 1, 1); return F.silu(v * g.double().view(s) + b.double().view(s))
def deep(x, w3, zb):
    """the depth convolution: x (B, 16, 16 layers, H, W) -> the same shape"""
    s = F.pad(x.permute(0, 3, 4, 2, 1), (0, 0, 1, 1)); return (sum(s[..., k:k + 16, :] @ w3[k].double().T for k in range(3)) + zb.double()).permute(0, 4, 3, 1, 2)
def tell(ok, wrong, s):
    global bad; good = ok != bool(wrong); bad += not good; print('ok ' if good else 'BAD', s + (' (planted error)' if wrong else ''), flush=True)
def first(so='./start_80.so'):
    """the averages of the first convolution alone: planar's step, with 16 layers"""
    A = ctypes.CDLL(os.path.abspath(so)); A.alonex.argtypes = [P] + [i] * 6 + [P] * 4; return A
def alone(A, half, H, W, B=2, G=16, seed=0, q=None, wrong=0, out=False):
    from start80 import alone_table
    r, x, w, X, y = picture(half, H, W, B, seed, 'cuda', out=out); wt = w.clone()
    if wrong: wt[3, 1, 0, 0] += .01
    V = alone_table(wt).cuda(); T = torch.zeros((B, G, 3), dtype=torch.int64, device='cuda'); over = torch.zeros(B, dtype=torch.int32, device='cuda'); e = A.alonex(q, int(half), B, H, W, 16, G, p(X), p(V), p(T), p(over)); assert e == 0, e
    torch.cuda.synchronize(); a, c = near(T, y, G); tell(max(a, c) < (3e-5 if out else 4e-6) and int(over.sum()) == 0, wrong, f'averages of the first convolution {B}x{H}x{W} G={G} half={int(half)}: mean off by {a:.1e} spreads, spread^2 by {c:.1e}')
def fall(N, half, H, W, B=2, G=16, G2=16, seed=0, dev='cpu', q=None, wrong=0, out=False):
    r, x, w, X, y = picture(half, H, W, B, seed, dev, out=out); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); g, b, w3, zb, w2 = R(16).abs() + .5, R(16) * .3, low(R(3, 16, 16) / 7, half), R(16, 16) * .2, low(R(48, 16, 3, 3, 3) / 20, half)
    wt, w3t, w2t, zt = w.clone(), w3.clone(), w2.clone(), zb.clone()
    if wrong == 1: w2t[7, 3, 0, 1, 0] += .03
    if wrong == 2: w3t[1, 3, 5] += .05
    if wrong == 3: wt[3, 2, 0, 1] += .02
    if wrong == 4: zt[5, 3] += .1
    V, Px, gd, bd = up(fall80(wt, w3t, w2t)), up(table(y, G)), up(g), up(b); Y = torch.full((B * 8, 3, H // 2, W // 2, 16), 7., dtype=x.dtype, device=dev); T1 = torch.zeros((B, 16, 3), dtype=torch.int64, device=dev); T2 = torch.zeros((B, G2, 3), dtype=torch.int64, device=dev); over = torch.zeros(B, dtype=torch.int32, device=dev)
    e = N.fallx(q, int(half), B, H, W, G, 1e-5, p(gd), p(bd), p(X), p(Px), p(V), p(zt.contiguous()), 16, p(T1), G2, p(Y), p(T2), p(over)); assert e == 0, e
    if dev != 'cpu': torch.cuda.synchronize()
    fb = low(bent(y, G, g, b), half).double(); d = deep(fb, w3, zb); y2 = F.conv3d(fb.to(dev), w2.double().to(dev), stride=2, padding=1).cpu(); got = Y.cpu().double().view(B, 8, 3, H // 2, W // 2, 16).permute(0, 2, 5, 1, 3, 4).reshape(B, 48, 8, H // 2, W // 2)
    size = F.conv3d(fb.abs().to(dev), w2.double().abs().to(dev), stride=2, padding=1).cpu(); far = float(((got - y2).abs() / (step(y2, half) + size * 2. ** -(11 if half else 8))).max()); other = float((got != low(y2, half).double()).double().mean()); a, c = near(T1, d, 16); a2, c2 = near(T2, y2, G2)
    tell(far < 1 and other < .05 and max(a, c, a2, c2) < (3e-5 if out else 1e-6 if dev == 'cpu' else 4e-6) and int(over.sum()) == 0, wrong, f'first look and step down {B}x{H}x{W} G={G},{G2} half={int(half)}: answers at most {far:.2f} steps off, {other:.1e} with another last digit; averages of the depth convolution: mean off by {a:.1e} spreads, spread^2 by {c:.1e}; of the answers: {a2:.1e}, {c2:.1e}'); return Y, T1, T2
def places(N, dev='cpu', q=None, H=32, W=64, B=5):
    """the same square gives the same bytes at every place of a batch"""
    global bad; r, x, w, X, y = picture(True, H, W, 1, 3, dev); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); V = up(fall80(w, low(R(3, 16, 16) / 7, True), low(R(48, 16, 3, 3, 3) / 20, True))); X = up(X.expand(B, -1, -1, -1)); Px = up(table(y, 16).expand(B, -1, -1)); one, no, zb = up(torch.ones(16)), up(torch.zeros(16)), R(16, 16) * .1
    Y = torch.empty((B, 8 * 3 * (H // 2) * (W // 2) * 16), dtype=torch.float16, device=dev); T1, T2 = (torch.zeros((B, 16, 3), dtype=torch.int64, device=dev) for _ in (0, 1)); over = torch.zeros(B, dtype=torch.int32, device=dev); e = N.fallx(q, 1, B, H, W, 16, 1e-5, p(one), p(no), p(X), p(Px), p(V), p(zb), 16, p(T1), 16, p(Y), p(T2), p(over)); assert e == 0, e
    if dev != 'cpu': torch.cuda.synchronize()
    same = all(torch.equal(t[0].view(torch.uint8).cpu(), t[k].view(torch.uint8).cpu()) for t in (Y, T1, T2) for k in range(B)); bad += not same; print('ok ' if same else 'BAD', f'{B} times the same square: the same bytes {same}', flush=True)
def odd(N, dev='cpu', q=None):
    """NaN, inf and numbers too large are counted for their own square only"""
    global bad
    for what, v in (('NaN', float('nan')), ('inf', float('inf')), ('large', 60000.)):
        r, x, w, X, y = picture(True, 32, 64, 3, 5, dev); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); Px = up(table(y, 16)); Px0 = Px.clone(); X[1, 7, 20, 5] = v; V = up(fall80(w, low(R(3, 16, 16) / 7, True), low(R(48, 16, 3, 3, 3) * (30. if what == 'large' else .05), True))); one, no, zb = up(torch.ones(16)), up(torch.zeros(16)), R(16, 16) * .1; Y = torch.empty((24, 3, 16, 32, 16), dtype=torch.float16, device=dev); T1, T2 = (torch.zeros((3, 16, 3), dtype=torch.int64, device=dev) for _ in (0, 1)); over = torch.zeros(3, dtype=torch.int32, device=dev)
        e = N.fallx(q, 1, 3, 32, 64, 16, 1e-5, p(one), p(no), p(X), p(Px), p(V), p(zb), 16, p(T1), 16, p(Y), p(T2), p(over)); assert e == 0, e
        if dev != 'cpu': torch.cuda.synchronize()
        o = [int(k) > 0 for k in over.cpu()]; good = o == [False, True, False]; bad += not good; print('ok ' if good else 'BAD', f'{what} in the middle square: counted {over.cpu().tolist()}', flush=True)
def on_card(N, what, q):
    for w in what:
        if w == 'alone':
            A = first(); alone(A, True, 384, 384, seed=1, q=q); alone(A, False, 64, 96, 3, 4, seed=2, q=q); alone(A, True, 128, 64, 1, 16, seed=3, q=q, out=2); alone(A, True, 32, 32, seed=4, q=q, wrong=1)
        if w == 'fall':
            for h in (True, False): fall(N, h, 128, 128, seed=int(h), dev='cuda', q=q)
            fall(N, True, 48, 96, B=3, G=4, G2=8, seed=5, dev='cuda', q=q); fall(N, True, 64, 64, seed=6, dev='cuda', q=q, out=True); fall(N, True, 64, 64, seed=7, dev='cuda', q=q, out=2)
            for k in (1, 2, 3, 4): fall(N, True, 32, 32, seed=7 + k, dev='cuda', q=q, wrong=k)
            fall(N, True, 384, 384, B=1, seed=20, dev='cuda', q=q); places(N, 'cuda', q, 128, 128); odd(N, 'cuda', q)
def here(N, what):
    for w in what:
        if w == 'fall':
            fall(N, True, 32, 64, seed=1); fall(N, False, 32, 32, seed=2); fall(N, True, 16, 32, B=3, G=4, G2=8, seed=3); fall(N, True, 48, 64, B=1, seed=4, out=True); fall(N, True, 32, 32, B=1, seed=5, out=2)
            for k in (1, 2, 3, 4): fall(N, True, 32, 32, B=1, seed=7 + k, wrong=k)
            places(N, B=3); odd(N)
if __name__ == '__main__':
    N = load(sys.argv[1]); what = sys.argv[2].split(',')
    if sys.argv[3:4] == ['card']: torch.set_num_threads(4); on_card(N, what, torch.cuda.current_stream().cuda_stream)
    else: torch.set_num_threads(1); N.emu_ways(int(sys.argv[3]) if len(sys.argv) > 3 else 0, int(sys.argv[4]) if len(sys.argv) > 4 else 0); here(N, what)
    print('ALL GOOD' if not bad else f'{bad} BAD')
