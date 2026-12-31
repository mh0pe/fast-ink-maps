"""the 3D layers 64 -> 64 (mid80.cu) against 64-bit arithmetic. t_mid80.py lib.so card | lib.so part/of"""
import sys, os, ctypes, time, torch, torch.nn.functional as F, t_down80 as T
from mid80 import *
from t_down80 import tab, off, one_way, ulp, low, say, NM
def numbers(half, B, D, H, W, kd, seed): r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); return low(R(B, 64, D, H, W) * (R(1, 64, 1, 1, 1).abs() + .3), half), low(R(B, 64, D, H, W) * .7, half), low(R(64, 64, kd, 3, 3) / (576 * kd) ** .5, half), R(64).abs() + .5, R(64) * .3
last = lambda t: t.permute(0, 2, 3, 4, 1); first = lambda t: t.permute(0, 4, 1, 2, 3)
def run(L, half, x, r, w, g, b, Ga, kd, dil, nrm, dev, q, spoil=0, Px=None):
    B, _, D, H, W = x.shape; up = lambda t: t.contiguous().to(dev); V = heavy(w).clone().flatten()
    if spoil: V[(5, len(V) // 2 + 3, -1)[spoil - 1]] += .1
    X = up(last(x)); R = up(last(r)) if r is not None else None; U = torch.full_like(X, 7.) if r is not None else None; Y = torch.full_like(X, 7.); P = up(tab(x.double().reshape(B, 64, -1), Ga) if Px is None else Px) if nrm else None; Q = torch.zeros((B, 8, 3), dtype=torch.int64, device=dev); over = torch.zeros(B, dtype=torch.int32, device=dev); V, g, b = up(V), up(g), up(b)
    layer(L, q, half, X, P, (Ga, g, b, 1e-5) if nrm else None, R, U, V, Y, Q, over, kd, dil); T.wait(dev); return Y.cpu(), Q.cpu(), over.cpu(), None if U is None else U.cpu()
def bent(x, r, g, b, Ga, nrm, unit=False):
    B = len(x); z = x.double()
    if not nrm: return z
    z = z.reshape(B, Ga, -1); mu, va = (z.mean(-1), z.var(-1, unbiased=False)) if not unit else (z.new_zeros(B, Ga), z.new_ones(B, Ga)); z = ((z - mu[..., None]) / (va[..., None] + 1e-5).sqrt()).view_as(x) * g.double().view(1, -1, 1, 1, 1) + b.double().view(1, -1, 1, 1, 1); return F.silu(z + r.double() if r is not None else z)
conv = lambda z, w, kd, dil: F.conv3d(z, w, padding=(kd // 2, dil, dil), dilation=(1, dil, dil))
def one(L, half, kd, dil, nrm, res, H, W, D, B, Ga, spoil=0, seed=0, dev='cpu', q=None):
    x, r, w, g, b = numbers(half, B, D, H, W, kd, seed); r = r if res else None; Y, Q, over, U = run(L, half, x, r, w, g, b, Ga, kd, dil, nrm, dev, q, spoil); z = bent(x, r, g, b, Ga, nrm); y = conv(low(z, half).double(), w.double(), kd, dil); o = last(y); u = ulp(o, half); d = (Y.double() - o).abs()
    slack = float(z.abs().amax() * w.double().abs().amax()) * 2. ** -(10 if half else 7) * 2; most = float((d - .5 * u).clamp(min=0).max()) / slack; other = float((Y != low(o, half)).double().mean()); a, c = off(Q, tab(y.reshape(B, 64, -1), 8), H * W * D * 8); ul = float((U.double() - last(z)).abs().div(ulp(last(z).abs().clamp(min=.25), half)).max()) if res else 0.
    say(most < 1 and other < .03 and a < 3e-6 and c < 1e-5 and int(over.sum()) == 0 and ul < .55, spoil, f'64->64 {kd}x3x3 {NM[half]} apart {dil} averages {int(nrm)} added {int(res)} {H}x{W}x{D} Ga={Ga} B={B}: {other:.1e} with another last digit, most {float((d / u).max()):.2f} steps ({most:.2f} of what one other digit going in explains); averages off by {a:.1e}, squares {c:.1e}; bent numbers {ul:.3f} steps')
def place(L, half, kd, dil, H, W, dev, q, B=5):
    x, r, w, g, b = numbers(half, B, 21, H, W, kd, 9); out = []
    for k in range(B): z, s = x.clone(), r.clone(); z[k], s[k] = x[0], r[0]; Y, Q, _, U = run(L, half, z, s, w, g, b, 8, kd, dil, True, dev, q); out.append([one_way(Q[k]), Y[k], U[k]])
    say(all(torch.equal(a, c) for o in out[1:] for a, c in zip(o, out[0])), 0, f'64->64 {kd}x3x3 {NM[half]} apart {dil}: the same square in {B} places of a batch')
def far(L, half, kd, dil, H, W, dev, q, B=4):
    """numbers from -5000 to 5000 after the averages in one square, not a number and an infinite one in another: only the last is counted, the others keep their bytes"""
    x, r, w, g, b = numbers(half, B, 21, H, W, kd, 8); g[:] = 1; b[:] = 0; w = low(w.double() * .25, half); one_ = torch.zeros((B, 8, 3), dtype=torch.int64); one_[..., 2] = H * W * 21 * 8; go = lambda t: run(L, half, t, r, w, g, b, 8, kd, dil, True, dev, q, Px=one_); Y0, Q0, o0, _ = go(x); s = torch.Generator().manual_seed(5); R = lambda: torch.rand(x[1].shape, generator=s); z = x.clone(); z[1] = low(torch.where(R() < .5, -1., 1.) * (10 ** (R() * 4.7 - 1)).clamp(max=5000), half); z[2, 3, 1, 2, 2] = float('nan'); z[2, 63, 20, H - 1, W - 1] = float('inf'); Y, Q, o, _ = go(z)
    t = bent(z[1:2], r[1:2], g, b, 8, True, True) if False else F.silu(z[1:2].double() / (1 + 1e-5) ** .5 + r[1:2].double()); y = conv(low(t, half).double(), w.double(), kd, dil); d = (Y[1:2].double() - last(y)).abs(); sl = float(t.abs().amax() * w.double().abs().amax()) * 2. ** -(10 if half else 7) * 2; m = float((d - .5 * ulp(last(y), half)).clamp(min=0).max()) / sl; a, c = off(Q[1:2], tab(y.reshape(1, 64, -1), 8), H * W * 21 * 8)
    say(int(o0.sum()) == 0 and o[0] == 0 and o[1] == 0 and o[3] == 0 and o[2] > 0 and m < 1 and a < 3e-4 and c < 3e-4 and all(torch.equal(Y[k], Y0[k]) and torch.equal(one_way(Q[k]), one_way(Q0[k])) for k in (0, 3)), 0, f'64->64 {kd}x3x3 {NM[half]} apart {dil}: far-out numbers: {m:.2f} of what one other digit explains, averages {a:.1e}, squares {c:.1e}; over {o.tolist()}')
def whole(L, half, dev, q, B=2):
    """middle(): four layers one after the other with a tensor as Reader V5 has it, (squares, 64, 21, 24, 24) with the channels last, against 64-bit arithmetic: how far off, in parts of the spread of the answers"""
    from types import SimpleNamespace as N; r = torch.Generator().manual_seed(11); R = lambda *s: torch.randn(s, generator=r); x = low(R(B, 64, 21, 24, 24), half); w = [low(R(64, 64, k, 3, 3) / (576 * k) ** .5, half) for k in (5, 5, 5, 3)]; n = [(8, R(64).abs() + .5, R(64) * .3, 1e-5) for _ in range(3)]; c = [N(w=a.to(dev), kind='3d') for a in w]; m = [(a, g.to(dev), b.to(dev), e) for a, g, b, e in n]
    C = core(dict(b1=(c[0], m[0], c[1], m[1]), b2=(c[2], m[2], c[3], None))); pool = []; over = torch.zeros(B, dtype=torch.int32, device=dev)
    def sums(b, g): pool.append(torch.zeros((b, g, 3), dtype=torch.int64, device=dev)); return pool[-1].data_ptr()
    f = x.to(dev).contiguous(memory_format=torch.channels_last_3d); (y, U, P), = middle(L, q, half, [C], [f], sums, over); T.wait(dev); z = x.double(); keep = None; norm = lambda z, n: F.group_norm(z, n[0], n[1].double(), n[2].double(), n[3])
    a = conv(z, w[0].double(), 5, 1); a = conv(low(F.silu(norm(low(a, half).double(), n[0])), half).double(), w[1].double(), 5, 1); u = F.silu(norm(low(a, half).double(), n[1]) + z); a = conv(low(u, half).double(), w[2].double(), 5, 2); a = conv(low(F.silu(norm(low(a, half).double(), n[2])), half).double(), w[3].double(), 3, 1)
    e = float((y.cpu().double() - a).abs().max() / a.std()); eu = float((U.cpu().double() - u).abs().max() / u.std()); s, k = off(pool[-1].cpu(), tab(a.reshape(B, 64, -1), 8), 21 * 576 * 8); say(e < (.02 if half else .15) and eu < (.01 if half else .08) and s < 1e-4 and k < 1e-3 and P == pool[-1].data_ptr() and int(over.sum()) == 0 and y.shape == x.shape, 0, f'the four layers of a net, {NM[half]}: answers off by {e:.1e} of their spread, what goes on beside them {eu:.1e}; averages {s:.1e}, squares {k:.1e}')
def jobs(L, dev='cpu', q=None):
    J = []; k = 0
    for kd, dil in ((5, 1), (5, 2), (3, 1)):
        for h, nrm, res, H, W, D, B, Ga, sp in ((1, 1, 0, 8, 8, 21, 2, 8, 0), (1, 1, 1, 16, 24, 21, 2, 8, 0), (1, 0, 0, 24, 8, 21, 2, 8, 0), (0, 1, 1, 8, 16, 21, 2, 8, 0), (1, 1, 1, 24, 24, 14, 1, 4, 0), (1, 1, 0, 8, 8, 21, 1, 8, 1), (1, 1, 1, 8, 8, 21, 1, 8, 2), (1, 1, 0, 8, 8, 21, 1, 8, 3)): k += 1; J.append(lambda a=(h, kd, dil, nrm, res, H, W, D, B, Ga, sp, k): one(L, *a, dev, q))
        J.append(lambda kd=kd, dil=dil: place(L, 1, kd, dil, 8, 8, dev, q)); J.append(lambda kd=kd, dil=dil: far(L, 1, kd, dil, 16, 8, dev, q))
    J.append(lambda: whole(L, 1, dev, q)); J.append(lambda: whole(L, 0, dev, q)); return J
WAYS = ((0, 0), (1, 12), (5, 13), (3, 1), (6, 14), (0, 15), (5, 102), (1, 16))
if __name__ == '__main__':
    L = setup(ctypes.CDLL(os.path.abspath(sys.argv[1]))); t0 = time.time(); card = sys.argv[2] == 'card'; a, b = (0, 1) if card else map(int, sys.argv[2].split('/')); n = 0
    if not card: torch.set_num_threads(1)
    for k, g in enumerate(jobs(L, 'cuda', torch.cuda.current_stream().cuda_stream) if card else jobs(L)):
        if k % b != a: continue
        if not card: w = WAYS[k % 8]; L.emu_ways(*w); print(w, end=' ')
        g(); n += 1
    print('ALL GOOD' if not T.bad else f'{T.bad} BAD', 'of', n, f'{time.time() - t0:.0f} s', flush=True); sys.exit(T.bad > 0)
