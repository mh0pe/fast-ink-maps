"""the new first level (begin.cu) against 64-bit arithmetic: python t_begin.py begin_emu.so what [lazy order]"""
import sys, ctypes, torch, math, torch.nn.functional as F
from begin import pieces, firstz, deepz, downz, headz, deepm, headm
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; p = lambda t: None if t is None else t.data_ptr(); bad = 0
def low(t, half): return t.to(torch.float16 if half else torch.bfloat16)
def load(so):
    N = ctypes.CDLL(so if '/' in so else './' + so); N.stemx.argtypes = [P] + [i] * 5 + [P] * 4
    if hasattr(N, 'lookz2'): N.lookz2.argtypes = [P] + [i] * 5 + [f] + [P] * 10
    if hasattr(N, 'downy'): N.downy.argtypes = [P] + [i] * 5 + [P] * 5
    if hasattr(N, 'lookmid'): N.lookmid.argtypes = [P] + [i] * 4 + [P] * 5; N.choosemid.argtypes = [P] + [i] * 4 + [f] + [P] * 12
    if hasattr(N, 'choosez'): N.choosez.argtypes = [P] + [i] * 4 + [f] + [P] * 4 + [i] + [P] * 4 + [i] + [P] * 4
    return N
def total(T): return T[..., 0].double() / 65536, (T[..., 1].double() + T[..., 2].double() * 2. ** 32) / 2. ** 32
def exact(y, G):
    """y: (B, 16, ...) in 64 bits -> sum and sum of squares by group"""
    B = len(y); v = y.reshape(B, G, -1); return v.sum(-1), (v * v).sum(-1)
def near(T, y, G):
    """how far the averages (mean in units of the spread, spread) made from the whole-number sums are from the exact ones"""
    n = y[0].numel() // G; (s, q), (s0, q0) = total(T.cpu()), exact(y, G); v, v0 = q / n - (s / n) ** 2, q0 / n - (s0 / n) ** 2; return float(((s - s0) / n / v0.sqrt()).abs().max()), float((v / v0 - 1).abs().max())
def spikes(x, r, few=False):
    """one number in 500 becomes 300 times as large; with `few` only two in a square, 3000 times as large: then some answers lie 90 spreads and more below zero, where 1/x of two numbers together would be too small"""
    if few: v = x.reshape(len(x), -1).clone(); k = torch.randint(v.shape[1], (len(x), 2), generator=r); return v.scatter(1, k, 3000.).view_as(x)
    return torch.where(torch.rand(x.shape, generator=r) < .002, x * 300, x)
def picture(half, H, W, B, seed, dev='cpu', scale=1., out=False):
    r = torch.Generator().manual_seed(int(seed)); x = torch.randn((B, 16, H, W), generator=r) * scale + .2; x = low(spikes(x, r, out == 2) if out else x, half); w = low(torch.randn((16, 3, 3, 3), generator=r) * .3, half); X = torch.zeros((B, H, W, 24), dtype=x.dtype); X[..., 1:17] = x.permute(0, 2, 3, 1); y = F.conv3d(x[:, None].double(), w[:, None].double(), padding=1); return r, x, w, X.contiguous().to(dev), y
def stem(N, half, H, W, B=2, G=16, seed=0, dev='cpu', q=None, wrong=0):
    global bad; r, x, w, X, y = picture(half, H, W, B, seed, dev); wt = w.clone()
    if wrong: wt[3, 1, 0, 0] += .01
    V = firstz(wt).to(dev); T = torch.zeros((B, G, 3), dtype=torch.int64, device=dev); over = torch.zeros(B, dtype=torch.int32, device=dev); e = N.stemx(q, int(half), B, H, W, G, p(X), p(V), p(T), p(over)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    a, b = near(T, y, G); good = (a < 1e-6 and b < 1e-6 and int(over.sum()) == 0) != bool(wrong); bad += not good; print('ok ' if good else 'BAD', f'stem averages {B}x{H}x{W} G={G} half={int(half)}: mean off by {a:.1e} spreads, spread^2 by {b:.1e}' + (' (planted error)' if wrong else ''))
def table(y, G):
    """exact three numbers a group for a step that takes averages; y in 64 bits: (B, 16, ...)"""
    B = len(y); v = y.reshape(B, G, -1); m = (v.sum(-1) * 65536).round().long(); q = (v * v).sum(-1) * 2. ** 32; h = (q / 2. ** 32).floor(); return torch.stack([m, (q - h * 2. ** 32).round().long(), h.long()], -1)
def layers(B, H, W, dt, dev, fill=7.):
    """room for the bent layers and, behind them, the largest values: (all numbers, view of the layers)"""
    r = torch.full((B * 18 * 16 * H * W,), fill, dtype=dt, device=dev); return r, r[:B * 256 * H * W].view(B, 16, 2, 2, W // 16, H, 8, 8)
def tops(r, B, H, W):
    """the largest values as look 0 leaves them (a tile: the second part of the layers before the first, 8 channels, 128 places, 8 numbers) -> (B, 2 parts, 16 channels, H, W)"""
    v = r[B * 256 * H * W:].view(B, H // 16, 2 * (W // 16), 2, 2, 128, 8).flip(3).permute(0, 1, 2, 5, 3, 4, 6).reshape(B, H // 16, 2 * (W // 16), 128, 2, 16); return v.view(B, H // 16, W // 16, 2, 16, 8, 2, 16).permute(0, 6, 7, 1, 4, 2, 5, 3).reshape(B, 2, 16, H, W)
def with_tops(f, dev):
    """(B, 16, 16 layers, H, W) -> the room as look 0 fills it"""
    B, C, D, H, W = f.shape; part = torch.stack([f[:, :, [0, 1, 2, 3, 8, 9, 10, 11]].amax(2), f[:, :, [4, 5, 6, 7, 12, 13, 14, 15]].amax(2)], 1); v = part.view(B, 2, 16, H // 16, 16, W // 16, 8, 2).permute(0, 3, 5, 7, 4, 6, 1, 2).reshape(B, H // 16, 2 * (W // 16), 128, 2, 2, 8).permute(0, 1, 2, 4, 5, 3, 6).flip(3).reshape(-1); return torch.cat([laid(f).reshape(-1), v]).to(dev)
def laid(f):
    """(B, 16, 16 layers, H, W) -> as F lies: (B, layers, half, parity, strips, H, 8 places, 8)"""
    B, C, D, H, W = f.shape; return f.permute(0, 2, 1, 3, 4).reshape(B, D, 2, 8, H, W // 16, 8, 2).permute(0, 1, 2, 7, 5, 4, 6, 3).contiguous()
def back(F_):
    """and back"""
    B, D, _, _, S, H, _, _ = F_.shape; return F_.permute(0, 1, 2, 7, 5, 4, 6, 3).reshape(B, D, 16, H, S * 16).permute(0, 2, 1, 3, 4)
def look(N, half, H, W, B=2, G=16, seed=0, dev='cpu', q=None, wrong=0, out=False):
    global bad; r, x, w, X, y = picture(half, H, W, B, seed, dev, out=out); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); gn, bn, w3, zb = R(16).abs() + .5, R(16) * .3, low(R(3, 16, 16) / 7, half), R(16, 16) * .2; wt = w3.clone()
    if wrong: wt[1, 3, 5] += .05
    Px = up(table(y, G)); T = torch.zeros((B, 16, 3), dtype=torch.int64, device=dev); over = torch.zeros(B, dtype=torch.int32, device=dev); Fr, Fo = layers(B, H, W, x.dtype, dev); V, Wd, g, b, z = up(firstz(w)), up(deepz(wt)), up(gn), up(bn), zb.contiguous()
    e = N.lookz2(q, int(half), B, H, W, G, 1e-5, p(g), p(b), p(X), p(V), p(Px), p(Wd), p(z), p(T), p(Fr), p(over)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    v = y.reshape(B, G, -1); mu, va = v.mean(-1), v.var(-1, unbiased=False); v = ((v - mu[..., None]) / (va[..., None] + 1e-5).sqrt()).view_as(y) * gn.double().view(1, -1, 1, 1, 1) + bn.double().view(1, -1, 1, 1, 1); vb = v; v = F.silu(v); got = back(Fo.cpu()).double(); u = 2. ** (torch.floor(torch.log2(v.abs().clamp(min=1e-2))) - (10 if half else 7)); far = float(((got - v).abs() / u).max()); other = float((got != low(v, half).double()).double().mean())
    s = got.permute(0, 3, 4, 2, 1); same = torch.equal(tops(Fr, B, H, W).cpu().double(), tops(with_tops(low(got, half), 'cpu'), B, H, W).double()) and torch.equal(tops(Fr, B, H, W).cpu().double().amax(1), got.amax(2)); s = F.pad(s, (0, 0, 1, 1)); d = sum(s[..., k:k + 16, :] @ w3[k].double().T for k in range(3)) + zb.double(); a, c = near(T, d.permute(0, 4, 3, 1, 2), 16); good = (same and far < (.6 if half else .52) and other < .01 and a < 1e-6 and c < 1e-6 and int(over.sum()) == 0) != bool(wrong); bad += not good
    print('ok ' if good else 'BAD', f'first look {B}x{H}x{W} G={G} half={int(half)}: bent numbers at most {far:.3f} steps off, {other:.1e} with another last digit; averages of the depth convolution: mean off by {a:.1e} spreads, spread^2 by {c:.1e}; largest values {"right" if same else "WRONG"}; smallest number before the bend {float(vb.min()):.0f}' + (' (planted error)' if wrong else ''), flush=True); return Fo, T
def down(N, half, H, W, B=2, G=16, seed=0, dev='cpu', q=None, wrong=0):
    """H, W: of the answer"""
    global bad; r = torch.Generator().manual_seed(int(seed)); x = low(torch.randn((B, 16, 16, 2 * H, 2 * W), generator=r), half); w = low(torch.randn((48, 16, 3, 3, 3), generator=r) / 20, half); wt = w.clone()
    if wrong: wt[7, 3, 0, 1, 0] += .03
    F_ = laid(x).to(dev); V = downz(wt).to(dev); Y = torch.full((B * 8, 3, H, W, 16), 7., dtype=x.dtype, device=dev); T = torch.zeros((B, G, 3), dtype=torch.int64, device=dev); over = torch.zeros(B, dtype=torch.int32, device=dev); e = N.downy(q, int(half), B, H, W, G, p(F_), p(V), p(Y), p(T), p(over)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    y = F.conv3d(x.to(dev).double(), w.to(dev).double(), stride=2, padding=1).cpu(); got = Y.cpu().double().view(B, 8, 3, H, W, 16).permute(0, 2, 5, 1, 3, 4).reshape(B, 48, 8, H, W); u = 2. ** (torch.floor(torch.log2(y.abs().clamp(min=1e-1))) - (10 if half else 7)); far = float(((got - y).abs() / u).max()); other = float((got != low(y, half).double()).double().mean()); n = y[0].numel() // G; v = y.reshape(B, G, n); s, q2 = total(T.cpu()); m0, v0 = v.mean(-1), v.var(-1, unbiased=False); a, c = float(((s / n - m0) / v0.sqrt()).abs().max()), float(((q2 / n - (s / n) ** 2) / v0 - 1).abs().max())
    good = (far < .6 and other < .01 and a < 1e-6 and c < 1e-6 and int(over.sum()) == 0) != bool(wrong); bad += not good; print('ok ' if good else 'BAD', f'down {B}x{H}x{W} G={G} half={int(half)}: at most {far:.3f} steps off, {other:.1e} with another last digit; mean off by {a:.1e} spreads, spread^2 by {c:.1e}' + (' (planted error)' if wrong else ''), flush=True)
def choose(N, half, H, W, B=2, Gn=16, GP=16, seed=0, dev='cpu', q=None, wrong=0, out=False):
    """the second look and the pick against 64-bit arithmetic (with the roundings to 16 bits where the network has them)"""
    global bad; r = torch.Generator().manual_seed(int(seed)); R = lambda *s: torch.randn(s, generator=r); x = F.silu(R(B, 16, 16, H, W)); x = low(spikes(x, r) if out else x, half); w3, zb, gn, bn, hd, pr = low(R(3, 16, 16) / 7, half), R(16, 16) * .2, R(16).abs() + .5, R(16) * .3, low(R(4, 16) / 3, half), low(R(16, 32) / 6, half); up = lambda t: t.contiguous().to(dev)
    D = x.permute(0, 3, 4, 2, 1).double(); s = F.pad(D, (0, 0, 1, 1)); d = (sum(s[..., k:k + 16, :] @ w3[k].double().T for k in range(3)) + zb.double()).permute(0, 4, 3, 1, 2); T = up(table(d, Gn)); v = d.reshape(B, Gn, -1); v = ((v - v.mean(-1, keepdim=True)) / (v.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view_as(d) * gn.double().view(1, -1, 1, 1, 1) + bn.double().view(1, -1, 1, 1, 1); a = low(F.silu(v), half).double()
    sm = torch.softmax(torch.einsum('hc,bczyx->bhzyx', hd.double(), a), 2); tz = torch.linspace(-1, 1, 16, dtype=torch.float64).view(1, 1, -1, 1, 1); m = (sm * tz).sum(2); sp = (sm * (tz - m[:, :, None]) ** 2).sum(2); X = x.double(); mix = low((X * sm.repeat_interleave(4, 1)).sum(2), half); top = low(X.amax(2), half); y = torch.einsum('oc,bcyx->boyx', pr.double(), torch.cat([mix, top], 1).double()); size = torch.einsum('oc,bcyx->boyx', pr.double().abs(), torch.cat([mix, top], 1).double().abs()).permute(0, 2, 3, 1).reshape(B, -1, 16) * 2. ** -(11 if half else 8)
    hw, zw = hd.clone(), zb.contiguous()
    if wrong: hw[2, 5] += .05
    F_ = with_tops(x, dev); Y = torch.full((B, H * W, 16), 7., dtype=x.dtype, device=dev); Fo = torch.full((B, H * W, 8), 7., device=dev); Q = torch.zeros((B, GP, 3), dtype=torch.int64, device=dev); over = torch.zeros(B, dtype=torch.int32, device=dev); Wd, g, b, Hd, Qd = up(deepz(w3)), up(gn), up(bn), up(headz(hw)), up(pieces(pr))
    e = N.choosez(q, int(half), B, H, W, 1e-5, p(F_), p(Wd), p(zw), p(T), Gn, p(g), p(b), p(Hd), p(Qd), GP, p(Q), p(Y), p(Fo), p(over)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    ref = y.permute(0, 2, 3, 1).reshape(B, -1, 16); got = Y.cpu().double(); u = 2. ** (torch.floor(torch.log2(ref.abs().clamp(min=.25))) - (10 if half else 7)) + out * size; far = float(((got - ref).abs() / u).max()); other = float((got != low(ref, half).double()).double().mean()); st = torch.cat([m, sp], 1).permute(0, 2, 3, 1).reshape(B, -1, 8); fs = float((Fo.cpu().double() - st).abs().max()); aq, cq = near(Q, y[:, :, None], GP)
    good = (far < 3 and other < .03 and fs < (4e-3 if not half else 1e-3) and aq < 1e-4 and cq < 1e-4 and int(over.sum()) == 0) != bool(wrong); bad += not good; print('ok ' if good else 'BAD', f'choose {B}x{H}x{W} G={Gn},{GP} half={int(half)}: answers at most {far:.2f} steps off, {other:.1e} with another last digit; depth mean and spread off by {fs:.1e}; averages: mean off by {aq:.1e} spreads, spread^2 by {cq:.1e}' + (' (planted error)' if wrong else ''), flush=True)
def speed_choose(N, q, o, B, Fo, T, ov, ms, rn, told=None):
    dt = Fo.dtype; Wd, Hd, Qd = deepz(rn(3, 16, 16) * .1), headz(rn(4, 16) * .3), pieces(rn(16, 32) * .2); one, zero, z = torch.ones(16, device='cuda'), torch.zeros(16, device='cuda'), torch.zeros(256); Y = torch.empty((B, 384 * 384, 16), dtype=dt, device='cuda'); St = torch.empty((B, 384 * 384, 8), device='cuda'); Q = torch.zeros((B, 16, 3), dtype=torch.int64, device='cuda'); T = T[:, :16].contiguous()
    h = int(dt == torch.float16); f = lambda: N.choosez(q, h, B, 384, 384, 1e-5, p(Fo), p(Wd), p(z), p(T), 16, p(one), p(zero), p(Hd), p(Qd), 16, p(Q), p(Y), p(St), p(ov))
    if told: told('choose', f, (16, 8, 1, 1, 1))
    else: o[f'choose, {B} passes'] = ms(f)
def mid(N, half, kind, HW, B=2, seed=0, dev='cpu', q=None, wrong=0, out=False):
    """look and pick of the levels with 8 x 48 and 4 x 96 channels against 64-bit arithmetic"""
    global bad; D, C, G = (8, 48, 12) if kind == 1 else (4, 96, 16); M = C // 2; r = torch.Generator().manual_seed(int(seed)); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); x = R(B, D, HW, C); x = low(spikes(x, r) if out else x, half); w3, zb, gn, bn, hd, pr = low(R(3, M, C) / 9, half), R(D, M) * .2, R(M).abs() + .5, R(M) * .3, low(R(4, M) / 4, half), low(R(C, 2 * C) / 9, half)
    X = x.double(); s = F.pad(X, (0, 0, 0, 0, 1, 1)); d = sum(s[:, k:k + D] @ w3[k].double().T for k in range(3)) + zb.double()[None, :, None]; d = d.permute(0, 3, 1, 2); v = d.reshape(B, G, -1); v = ((v - v.mean(-1, keepdim=True)) / (v.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view_as(d) * gn.double().view(1, -1, 1, 1) + bn.double().view(1, -1, 1, 1); a = low(F.silu(v), half).double()
    sm = torch.softmax(torch.einsum('hm,bmzp->bhzp', hd.double(), a), 2); tz = torch.linspace(-1, 1, D, dtype=torch.float64).view(1, 1, -1, 1); m = (sm * tz).sum(2); sp = (sm * (tz - m[:, :, None]) ** 2).sum(2); xc = X.permute(0, 3, 1, 2); mix = low((xc * sm.repeat_interleave(C // 4, 1)).sum(2), half); top = low(xc.amax(2), half); y = torch.einsum('oc,bcp->bop', pr.double(), torch.cat([mix, top], 1).double()); size = torch.einsum('oc,bcp->bop', pr.double().abs(), torch.cat([mix, top], 1).double().abs()).permute(0, 2, 1) * 2. ** -(11 if half else 8)
    hw, wt = hd.clone(), w3.clone()
    if wrong == 1: wt[1, 3, 5] += .05
    if wrong == 2: hw[2, 5] += .05
    T, Q = (torch.zeros((B, g, 3), dtype=torch.int64, device=dev) for g in (G, 16)); over = torch.zeros(B, dtype=torch.int32, device=dev); Xd, Wd, Wr, Hd, Qd, g_, b_ = up(x), up(deepm(w3)), up(deepm(wt)), up(headm(hw)), up(pieces(pr)), up(gn), up(bn); z = zb.contiguous(); Y = torch.full((B, HW, C), 7., dtype=x.dtype, device=dev); Fo = torch.full((B, HW, 8), 7., device=dev)
    e = N.lookmid(q, int(half), kind, B, HW, p(Xd), p(Wr), p(z), p(T), p(over)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    a1, c1 = near(T, d[..., None], G); T2 = up(table(d[..., None], G)); e = N.choosemid(q, int(half), kind, B, HW, 1e-5, p(Xd), p(Wd), p(z), p(T2), p(g_), p(b_), p(Hd), p(Qd), p(Q), p(Y), p(Fo), p(over)); assert e == 0, e
    if dev == 'cuda': torch.cuda.synchronize()
    ref = y.permute(0, 2, 1); got = Y.cpu().double(); u = 2. ** (torch.floor(torch.log2(ref.abs().clamp(min=.25))) - (10 if half else 7)) + out * size; dv = (got - ref).abs() / u; far = float(dv.max()); many = float((dv > 3).double().mean()); other = float((got != low(ref, half).double()).double().mean()); st = torch.cat([m, sp], 1).permute(0, 2, 1); fs = float((Fo.cpu().double() - st).abs().max()); aq, cq = near(Q, y[..., None], 16)
    g1 = a1 < 1e-6 and c1 < 1e-6; g2 = far < 30 and many < 3e-5 and other < .03 and fs < 4e-3 and aq < 1e-4 and cq < 1e-4; good = int(over.sum()) == 0 and (g1 and g2 if not wrong else g2 and not g1 if wrong == 1 else g1 and not g2); bad += not good
    print('ok ' if good else 'BAD', f'level {kind + 1}, {B}x{HW} half={int(half)}: averages of the look: mean off by {a1:.1e} spreads, spread^2 by {c1:.1e}; answers at most {far:.2f} steps off (more than 3: {many:.1e}), {other:.1e} with another last digit; depth mean and spread off by {fs:.1e}; averages: mean off by {aq:.1e} spreads, spread^2 by {cq:.1e}' + (' (planted error)' if wrong else ''), flush=True)
def on_card(N, what, q, full=False):
    """the same tests on the card; full: at the size of the reader's squares"""
    S, D = (384, 192) if full else (128, 96)
    if what == 'stem':
        for h in (False, True): stem(N, h, S, S, B=2, seed=h, dev='cuda', q=q)
        stem(N, True, 64, 32, seed=4, dev='cuda', q=q, wrong=1)
    if what == 'look':
        for h in (False, True): look(N, h, S, S, B=2, seed=h, dev='cuda', q=q)
        look(N, True, 64, 64, B=5, seed=3, dev='cuda', q=q); look(N, True, 96, 64, B=2, seed=9, dev='cuda', q=q, out=True); look(N, True, 96, 64, B=2, seed=10, dev='cuda', q=q, out=2); look(N, True, 32, 32, seed=4, dev='cuda', q=q, wrong=1)
    if what == 'choose':
        for h in (False, True): choose(N, h, S, S, B=2, seed=h, dev='cuda', q=q)
        choose(N, True, 64, 64, B=5, GP=4, seed=3, dev='cuda', q=q); choose(N, True, 96, 64, B=2, seed=9, dev='cuda', q=q, out=True); choose(N, True, 32, 32, seed=4, dev='cuda', q=q, wrong=1)
    if what == 'mid':
        for h in (False, True): mid(N, h, 1, 36864 if full else 9216, B=2, seed=h, dev='cuda', q=q); mid(N, h, 2, 9216, B=3, seed=2 + h, dev='cuda', q=q)
        mid(N, True, 1, 4096, B=2, seed=9, dev='cuda', q=q, out=True); mid(N, True, 2, 4096, B=2, seed=9, dev='cuda', q=q, out=True); mid(N, True, 1, 1024, B=5, seed=5, dev='cuda', q=q, wrong=1); mid(N, True, 2, 512, B=5, seed=6, dev='cuda', q=q, wrong=2)
    if what == 'down':
        for h in (False, True): down(N, h, D, D, B=2, seed=h, dev='cuda', q=q)
        down(N, True, 32, 48, B=5, seed=3, dev='cuda', q=q); down(N, True, 32, 32, seed=4, dev='cuda', q=q, wrong=1)
def speed_mid(N, q, o, B, ov, ms, rn, told=None):
    one, zero = torch.ones(64, device='cuda'), torch.zeros(64, device='cuda'); z = torch.zeros(192)
    for kind, D, C, HW, G in ((1, 8, 48, 36864, 12), (2, 4, 96, 9216, 16)):
        M = C // 2; X = rn(B * D, HW, C); Wd, Hd, Qd = deepm(rn(3, M, C) * .1), headm(rn(4, M) * .2), pieces(rn(C, 2 * C) * .1); T = torch.zeros((B, G, 3), dtype=torch.int64, device='cuda'); T2 = T.clone(); T2[..., 2] = HW * D * (M // G); Q = torch.zeros((B, 16, 3), dtype=torch.int64, device='cuda'); Y = torch.empty((B, HW, C), dtype=X.dtype, device='cuda'); Fo = torch.empty((B, HW, 8), device='cuda')
        h = int(X.dtype == torch.float16); f = lambda: N.lookmid(q, h, kind, B, HW, p(X), p(Wd), p(z), p(T), p(ov)); g = lambda: N.choosemid(q, h, kind, B, HW, 1e-5, p(X), p(Wd), p(z), p(T2), p(one), p(zero), p(Hd), p(Qd), p(Q), p(Y), p(Fo), p(ov))
        if told: told(f'look level {kind + 1}', f, (8, 8, 1)); told(f'choose level {kind + 1}', g, (12, 8, 4, 1, 1))
        else: o[f'look level {kind + 1}'] = ms(f); o[f'choose level {kind + 1}'] = ms(g)
def main(a):
    global bad; torch.set_num_threads(1); N = load(a[0])
    if len(a) > 3: N.emu_ways(int(a[2]), int(a[3]))
    if a[1] == 'stem':
        for h in (False, True): stem(N, h, 64, 32, seed=h); stem(N, h, 32, 48, B=3, G=4, seed=2 + h); stem(N, h, 32, 16, seed=4, wrong=1)
    if a[1] == 'look':
        for h in (False, True): look(N, h, 32, 64, seed=6 + h, out=True); look(N, h, 32, 64, seed=8 + h, out=2); look(N, h, 32, 32, seed=h); look(N, h, 16, 96, B=3, G=4, seed=2 + h); look(N, h, 16, 32, seed=4, wrong=1)
    if a[1] == 'mid':
        for h in (False, True):
            for k in (1, 2): mid(N, h, k, 1024, B=2, seed=6 + h, out=True); mid(N, h, k, 1024, B=3, seed=h); mid(N, h, k, 256, B=2, seed=3, wrong=1); mid(N, h, k, 256, B=2, seed=4, wrong=2)
    if a[1] == 'choose':
        for h in (False, True): choose(N, h, 32, 64, seed=6 + h, out=True); choose(N, h, 32, 32, seed=h); choose(N, h, 16, 96, B=3, Gn=4, GP=4, seed=2 + h); choose(N, h, 16, 32, seed=4, wrong=1)
    if a[1] == 'down':
        for h in (False, True): down(N, h, 32, 24, B=3, seed=h); down(N, h, 16, 40, G=4, seed=2 + h); down(N, h, 16, 8, B=1, seed=4, wrong=1)
    print('ALL GOOD' if not bad else f'{bad} BAD'); return bad
if __name__ == '__main__': sys.exit(main(sys.argv[1:]) > 0)
