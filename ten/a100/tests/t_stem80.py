"""the first convolution of the focus nets on the A100 (stem80.cu) against 64-bit arithmetic. t_stem80.py lib.so card | lib.so part/of [ways]"""
import sys, os, ctypes, time, torch, torch.nn.functional as F, t_down80 as T
from stem80 import lens
from t_down80 import tab, off, one_way, ulp, low, say, NM
P, i = ctypes.c_void_p, ctypes.c_int; p = lambda t: t.data_ptr()
def setup(L): L.stem5x.argtypes = [P] + [i] * 6 + [P] * 5; return L
def run(L, half, x, w, dev, q, spoil=0):
    """x: (B, D, 2H, 2W), w: (16, 3, 5, 5), both 16 bits wide -> answers, sums, over"""
    B, D, H, W = *x.shape[:2], x.shape[2] // 2, x.shape[3] // 2; up = lambda t: t.contiguous().to(dev); X = torch.zeros((B, 2 * H, 2 * W, 24), dtype=x.dtype); X[..., 1:1 + D] = x.permute(0, 2, 3, 1); V = lens(w).clone()
    if spoil: V[((0, 0, 0, 0, 0), (1, 1, 1, 3, 2), (2, 1, 1, 7, 15), (2, 1, 0, 2, 8))[spoil - 1]] += .02
    X, V, over = up(X), up(V), torch.zeros(B, dtype=torch.int32, device=dev); Y = torch.full((B * D, H, W, 16), 7., dtype=x.dtype, device=dev); Q = torch.zeros((B, 4, 3), dtype=torch.int64, device=dev); e = L.stem5x(q, int(half), B, H, W, D, 4, p(X), p(V), p(Y), p(Q), p(over)); assert e == 0, e; T.wait(dev); return Y.cpu(), Q.cpu(), over.cpu()
def pictures(half, B, D, H, W, seed): r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); return low(R(B, D, 2 * H, 2 * W), half), low(R(16, 3, 5, 5) * .2, half)
conv = lambda x, w: F.conv3d(x[:, None].double(), w[:, None].double(), stride=(1, 2, 2), padding=(1, 2, 2)); last = lambda y: y.permute(0, 2, 3, 4, 1).flatten(0, 1)
def one(L, half, D, H, W, B, spoil, seed=0, dev='cpu', q=None, size=1.):
    """allowed: half a last digit, and what the 32-bit sums lose (measured by the sum of the sizes of all products)"""
    x, w = pictures(half, B, D, H, W, seed); x = x * size; Y, Q, over = run(L, half, x, w, dev, q, spoil); y = conv(x, w); o = last(y); r = last(conv(x.double().abs(), w.double().abs())); u = ulp(o / size, half) * size; d = (Y.double() - o).abs(); more = float(((d - .5 * u).clamp(min=0) / r).max()) * 2 ** 24; other = float((Y != low(o, half)).double().mean()); a, c = off(Q, tab(y.reshape(B, 16, -1), 4), H * W * D * 4)
    say(more < 24 and other < .03 and a < 2e-6 and c < 1e-5 and int(over.sum()) == 0, spoil, f'stem {NM[half]} D={D} {H}x{W} B={B}: at most {float((d / u).max()):.3f} steps off, {more:.1f} parts in 2^24 of the products\' sizes beyond half a step; {other:.1e} with another last digit; averages off by {a:.1e}, squares {c:.1e}')
def place(L, half, D, H, W, dev, q, B=5):
    x, w = pictures(half, B, D, H, W, 5); out = []
    for k in range(B): z = x.clone(); z[k] = x[0]; Y, Q, _ = run(L, half, z, w, dev, q); out.append([one_way(Q[k]), Y[k * D:k * D + D]])
    say(all(torch.equal(a, b) for o in out[1:] for a, b in zip(o, out[0])), 0, f'stem {NM[half]}: the same square in {B} places of a batch, {H}x{W}')
def batch(L, half, D, H, W, dev, q, sizes=(1, 2, 3, 5)):
    x, w = pictures(half, max(sizes), D, H, W, 5); out = []
    for n in sizes: Y, Q, _ = run(L, half, x[:n], w, dev, q); out.append([one_way(Q[0]), Y[:D]])
    say(all(torch.equal(a, b) for o in out[1:] for a, b in zip(o, out[0])), 0, f'stem {NM[half]}: the same square in batches of {sizes}')
def loud(L, half, D, H, W, dev, q, B=4):
    """numbers that are too large, or none, are counted for their own square only, and the others stay as they are"""
    x, w = pictures(half, B, D, H, W, 6); w = low(w.double() * 8, half); Y2, Q2, o2 = run(L, half, x, w, dev, q); z = x.clone(); z[1, 3, 5, 6] = 6e4 if half else 1e30; z[3, D - 1, 2 * H - 1, 2 * W - 1] = float('inf') if half else float('nan'); Y, Q, o = run(L, half, z, w, dev, q)
    say(int(o2.sum()) == 0 and o[1] > 0 and o[3] > 0 and o[0] == 0 and o[2] == 0 and all(torch.equal(Y[k * D:k * D + D], Y2[k * D:k * D + D]) and torch.equal(one_way(Q[k]), one_way(Q2[k])) for k in (0, 2)), 0, f'stem {NM[half]}: numbers too large in two of {B} squares: over = {o.tolist()}')
def jobs(L, dev='cpu', q=None):
    J = [lambda a=a, k=k: one(L, *a, seed=k, dev=dev, q=q) for k, a in enumerate(((1, 21, 16, 32, 2, 0), (1, 21, 16, 48, 3, 0), (0, 21, 32, 16, 1, 0), (1, 22, 4, 16, 1, 0), (1, 17, 10, 16, 2, 0), (1, 21, 8, 16, 1, 1), (1, 21, 8, 16, 1, 2), (1, 21, 8, 16, 1, 3), (1, 21, 8, 16, 1, 4), (0, 20, 8, 32, 5, 0)))]; J.append(lambda: one(L, 1, 21, 8, 16, 2, 0, 11, dev, q, 32.))
    for h in (1, 0): J += [lambda h=h: place(L, h, 21, 8, 16, dev, q), lambda h=h: loud(L, h, 21, 8, 16, dev, q), lambda h=h: batch(L, h, 21, 16, 16, dev, q)]
    return J
WAYS = ((0, 0), (1, 12), (5, 13), (3, 1), (6, 14), (0, 15), (5, 102), (1, 16))
if __name__ == '__main__':
    L = setup(ctypes.CDLL(os.path.abspath(sys.argv[1]))); t0 = time.time(); card = sys.argv[2] == 'card'; a, b = (0, 1) if card else map(int, sys.argv[2].split('/')); n = 0; assert L.stem5x(None, 1, 1, 16, 16, 21, 4, None, None, None, None, None) == 80
    if not card: torch.set_num_threads(1)
    for k, g in enumerate(jobs(L, 'cuda', torch.cuda.current_stream().cuda_stream) if card else jobs(L)):
        if k % b != a: continue
        if not card: v = WAYS[(k + (int(sys.argv[3]) if len(sys.argv) > 3 else 0)) % 8]; L.emu_ways(*v); print(v, end=' ')
        g(); n += 1
    print('ALL GOOD' if not T.bad else f'{T.bad} BAD', 'of', n, f'{time.time() - t0:.0f} s', flush=True); sys.exit(T.bad > 0)
