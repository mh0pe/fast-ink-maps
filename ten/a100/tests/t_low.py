"""the lower depth choices on Ampere cards (mid80.cu) against 64-bit arithmetic: python t_mid.py library.so step,step [lazy order | card]"""
import sys, os, ctypes, torch, torch.nn.functional as F
from t_begin import P, i, f, p, low, near, spikes
import t_rise; from t_rise import tab, step, tell, z3, done
from mid80 import *
def load(so):
    N = ctypes.CDLL(os.path.abspath(so)); N.lookmid.argtypes = [P] + [i] * 4 + [P] * 5; N.choosemid.argtypes = [P] + [i] * 4 + [f] + [P] * 12; N.choosey.argtypes = [P] + [i] * 7 + [P, P, P, P, i, f] + [P] * 5 + [i] + [P] * 9; return N
SIZE = {1: (8, 48, 12), 2: (4, 96, 16), 3: (2, 256, 16)}
def level(N, half, kind, HW, B=2, seed=0, dev='cpu', q=None, wrong=0, out=False, steep=1.):
    """the look (levels 1 and 2) and the choice of one level, with the roundings to 16 bits where the network has them (the bent numbers keep 11 digits in the step for bf16 as well)"""
    GP = 16
    D, C, G = SIZE[kind]; M = C // 2; r = torch.Generator().manual_seed(int(seed)); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); x = R(B, D, HW, C); x = low(spikes(x, r) if out else x, half); w3, zb, gn, bn, hd, pr = low(R(3, M, C) / 9, half), R(D, M) * .2, R(M).abs() + .5, R(M) * .3, low(R(4, M) / 4 * steep, half), low(R(C, 2 * C) / C ** .5, half)
    X = x.double(); s = F.pad(X, (0, 0, 0, 0, 1, 1)); d = sum(s[:, k:k + D] @ w3[k].double().T for k in range(3)); d = low(d, half).double() if kind == 3 else d; nn = d; d = (d + zb.double()[None, :, None]).permute(0, 3, 1, 2); v = d.reshape(B, G, -1); v = ((v - v.mean(-1, keepdim=True)) / (v.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view_as(d) * gn.double().view(1, -1, 1, 1) + bn.double().view(1, -1, 1, 1); a = low(F.silu(v), True).double()
    sm = torch.softmax(torch.einsum('hm,bmzp->bhzp', hd.double(), a), 2); tz = torch.linspace(-1, 1, D, dtype=torch.float64).view(1, 1, -1, 1); m = (sm * tz).sum(2); sp = (sm * (tz - m[:, :, None]) ** 2).sum(2); xc = X.permute(0, 3, 1, 2); mix = low((xc * sm.repeat_interleave(C // 4, 1)).sum(2), half); top = low(xc.amax(2), half); J = torch.cat([mix, top], 1).double(); y = torch.einsum('oc,bcp->bpo', pr.double(), J); size = torch.einsum('oc,bcp->bpo', pr.double().abs(), J.abs())
    t = dict(w=w3.clone(), h=hd.clone(), q=pr.clone(), z=zb.clone(), b=bn.clone())
    if wrong == 1: t['w'][1, 3, 5] += .05
    if wrong == 2: t['h'][2, 5] += .05
    if wrong == 3: t['q'][C - 3, C + 7] += .02
    if wrong == 4: t['z'][D - 1, M - 2] += .05
    if wrong == 5: t['b'][M // 2] += .05
    Tn = tab(d, G); over = torch.zeros(B, dtype=torch.int32, device=dev); Q = z3(B, GP, dev); Y = torch.full((B, HW, C), 7., dtype=x.dtype, device=dev); Fo = torch.full((B, HW, 8), 7., device=dev); a1 = c1 = 0.; rest = [up(t['h'].float()), up(joined80(t['q'])), up(gn), up(t['b']), up(Tn)]; H, V, g_, b_, Pn = rest
    if kind == 3: Nd, Xd, z = up(nn.permute(0, 2, 1, 3).reshape(B, HW, 256).to(x.dtype)), up(x.permute(0, 2, 1, 3).reshape(B, HW, 512)), up(t['z']); done(N.choosey(q, int(half), 3, B, HW, 2, 1, 0, p(Nd), p(Xd), None, None, 16, 1e-5, None, None, None, p(z), p(Pn), G, p(g_), p(b_), p(H), None, p(V), p(Q), p(Y), p(Fo), p(over)), dev)
    else:
        Xd, W, z, T = up(x), up(deep80(t['w'])), t['z'].contiguous(), z3(B, G, dev); done(N.lookmid(q, int(half), kind, B, HW, p(Xd), p(W), p(z), p(T), p(over)), dev); a1, c1 = near(T, d[..., None], G)
        done(N.choosemid(q, int(half), kind, B, HW, 1e-5, p(Xd), p(W), p(z), p(Pn), p(g_), p(b_), p(H), p(V), p(Q), p(Y), p(Fo), p(over)), dev)
    got = Y.cpu().double(); lim = max(1., steep / 4) * (20 if out else 1); fz = (got - y).abs() / (step(y, half) + size * 2. ** -(10 if half else 7)); far, many = float(fz.max()), float((fz > 1).double().mean()); other = float((got != low(y, half).double()).double().mean()); st = torch.cat([m, sp], 1).permute(0, 2, 1); e = (Fo.cpu().double() - st).abs(); fs, fm = float(e.mean()), float(e.max()); aq, cq = near(Q, y.permute(0, 2, 1)[..., None], GP)
    tell(far < 1 * lim and other < .06 * lim and max(a1, c1) < 4e-6 * lim and fs < 2e-5 * lim and fm < 2e-3 * lim and max(aq, cq) < 2e-5 * lim and int(over.sum()) == 0, wrong, f'level {kind}, {B}x{HW} half={int(half)}{" steep" if steep > 1 else ""}{" far out" if out else ""}: look: mean off by {a1:.1e} spreads, spread^2 by {c1:.1e}; answers at most {far:.2f} steps off (more than 1: {many:.1e}), {other:.1e} with another last digit; depth off by {fs:.1e}, at most {fm:.1e}; averages: mean off by {aq:.1e}, spread^2 by {cq:.1e}')
def places(N, dev='cpu', q=None, HW=256, B=5):
    """the same square gives the same bytes at every place of a batch"""
    r = torch.Generator().manual_seed(9); R = lambda *s: torch.randn(s, generator=r); many = lambda t: t[None].expand(B, *t.shape).contiguous().to(dev); up = lambda t: t.contiguous().to(dev); h16 = lambda t: low(t, True); over = torch.zeros(B, dtype=torch.int32, device=dev); out = []; one, no = torch.ones(256, device=dev), torch.zeros(256, device=dev)
    for kind, (D, C, G) in SIZE.items():
        M = C // 2; H, V = up(h16(R(4, M) / 4).float()), up(joined80(h16(R(C, 2 * C) / C ** .5))); Q = z3(B, 16, dev); Y = torch.empty((B, HW, C), dtype=torch.float16, device=dev); Fo = torch.empty((B, HW, 8), device=dev)
        if kind == 3: n = h16(R(HW, 256)); X = many(h16(R(HW, 512))); Nd = many(n); Pn = many(tab(n.double().view(HW, 2, 128).permute(2, 1, 0)[None], G)[0]); done(N.choosey(q, 1, 3, B, HW, 2, 1, 0, p(Nd), p(X), None, None, 16, 1e-5, None, None, None, p(no), p(Pn), G, p(one), p(no), p(H), None, p(V), p(Q), p(Y), p(Fo), p(over)), dev)
        else: X, W, z, T = many(h16(R(D, HW, C))), up(deep80(h16(R(3, M, C) / 9))), torch.zeros(192), z3(B, G, dev); done(N.lookmid(q, 1, kind, B, HW, p(X), p(W), p(z), p(T), p(over)), dev); out.append(T); done(N.choosemid(q, 1, kind, B, HW, 1e-5, p(X), p(W), p(z), p(T), p(one), p(no), p(H), p(V), p(Q), p(Y), p(Fo), p(over)), dev)
        out += [Q, Y, Fo]
    same = all(torch.equal(t[0].view(torch.uint8).cpu(), t[k].view(torch.uint8).cpu()) for t in out for k in range(B)); t_rise.bad += not same; print('ok ' if same else 'BAD', f'{B} times the same square, all levels: the same bytes {same}', flush=True)
def odd(N, dev='cpu', q=None, HW=256, B=3):
    """NaN, inf and numbers too large are counted for their own square only"""
    one, no = torch.ones(256, device=dev), torch.zeros(256, device=dev); up = lambda t: t.contiguous().to(dev)
    for what, v in (('NaN', float('nan')), ('inf', float('inf')), ('large', 60000.)):
        r = torch.Generator().manual_seed(3); R = lambda *s: torch.randn(s, generator=r); got = {}
        for kind, (D, C, G) in SIZE.items():
            M = C // 2; H, V = up(low(R(4, M) / 4, True).float()), up(joined80(low(R(C, 2 * C), True))); new = lambda: torch.zeros(B, dtype=torch.int32, device=dev); Y = torch.empty((B, HW, C), dtype=torch.float16, device=dev); Fo = torch.empty((B, HW, 8), device=dev); Q = z3(B, 16, dev)
            if kind == 3: n, x = low(R(B, HW, 256), True), low(R(B, HW, 512), True); Pn = up(tab(n.double().view(B, HW, 2, 128).permute(0, 3, 2, 1), G)); x[1, 77, 300] = v; X, Nd, over = up(x), up(n), new(); done(N.choosey(q, 1, 3, B, HW, 2, 1, 0, p(Nd), p(X), None, None, 16, 1e-5, None, None, None, p(no), p(Pn), G, p(one), p(no), p(H), None, p(V), p(Q), p(Y), p(Fo), p(over)), dev)
            else:
                x = low(R(B, D, HW, C), True); x[1, D - 1, 77, C - 4] = v; X, W, z, over, T = up(x), up(deep80(low(R(3, M, C), True))), torch.zeros(192), new(), z3(B, G, dev); done(N.lookmid(q, 1, kind, B, HW, p(X), p(W), p(z), p(T), p(over)), dev); got[f'look {kind}'] = over.cpu().tolist(); T0 = T.clone(); T0[1] = T0[0]; over = new()
                done(N.choosemid(q, 1, kind, B, HW, 1e-5, p(X), p(W), p(z), p(T0), p(one), p(no), p(H), p(V), p(Q), p(Y), p(Fo), p(over)), dev)
            got[f'choice {kind}'] = over.cpu().tolist()
        good = all(o[1] > 0 and o[0] == o[2] == 0 for o in got.values()); t_rise.bad += not good; print('ok ' if good else 'BAD', f'{what} in the middle square is counted there and nowhere else: {good}' + ('' if good else f' {got}'), flush=True)
def every(N, what, dev='cpu', q=None):
    big = dev == 'cuda'; k = dict(dev=dev, q=q)
    for w in what:
        if w == 'odd': places(N, dev, q); odd(N, dev, q); continue
        kind = int(w); HW = {1: 36864, 2: 9216, 3: 2304}[kind] if big else 128
        for h in (True, False): level(N, h, kind, HW, 2, seed=h, **k)
        level(N, True, kind, 64, 5, seed=5, **k); level(N, True, kind, 256, 2, seed=6, out=True, **k); level(N, True, kind, 256, 1, seed=7, steep=60., **k)
        for z in (1, 2, 3, 4, 5):
            if not (kind == 3 and z == 1): level(N, True, kind, 64, 1, seed=20 + z, wrong=z, **k)
if __name__ == '__main__':
    N = load(sys.argv[1]); what = sys.argv[2].split(',')
    if sys.argv[3:4] == ['card']: torch.set_num_threads(4); every(N, what, 'cuda', torch.cuda.current_stream().cuda_stream)
    else: torch.set_num_threads(1); N.emu_ways(int(sys.argv[3]) if len(sys.argv) > 3 else 0, int(sys.argv[4]) if len(sys.argv) > 4 else 0); every(N, what)
    print('ALL GOOD' if not t_rise.bad else f'{t_rise.bad} BAD')
