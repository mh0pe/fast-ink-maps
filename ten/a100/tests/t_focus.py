"""focus.cu against 64-bit arithmetic. python t_focus.py library [part/parts] [all]"""
import sys, ctypes, torch, torch.nn.functional as F
import focus as Q
bad = 0; low = lambda t, half: t.to(torch.float16 if half else torch.bfloat16)
def step(o, half, least=1e-3): return 2. ** (torch.floor(torch.log2(o.abs().clamp(min=least))) - (10 if half else 7))
def say(ok, wrong, text):
    global bad; good = bool(ok) != bool(wrong); bad += not good; print('ok ' if good else 'BAD', text + (' (planted error)' if wrong else ''), flush=True)
def tab(y, G):
    """whole-number averages as gather() leaves them: y (B, places, C) in 64-bit"""
    B, _, C = y.shape; z = y.reshape(B, -1, G, C // G).transpose(1, 2).reshape(B, G, -1); m = (z * 65536).round().sum(-1).long(); q = (z * 65536).round().square().sum(-1); hi = (q / 4294967296.).floor(); return torch.stack([m, (q - hi * 4294967296.).long(), hi.long()], -1)
def net(r, half, dev):
    R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.to(dev); n = lambda G, C: (G, up(R(C).abs() + .5), up(R(C) * .3), 1e-5)
    return dict(b2=(None, None, None, n(8, 64)), dl=up(low(R(1, 64, 3, 3, 3) * .05, half)), dlb=up(low(R(1) * .3, half)), sg=torch.tensor(4.7), r=(up(low(R(32, 65, 3, 3) * .06, half)), n(4, 32), up(low(R(1, 32, 3, 3) * .05, half)), up(low(R(1) * .2, half))), m=6.)
def norm(y, n):
    """y: (B, C, ...)"""
    z = y.reshape(len(y), n[0], -1); s = (1, -1) + (1,) * (y.dim() - 2); return ((z - z.mean(-1, keepdim=True)) / (z.var(-1, unbiased=False, keepdim=True) + n[3]).sqrt()).view_as(y) * n[1].double().view(s) + n[2].double().view(s)
def truth(a, y, r, half):
    """-> the two results of the first step, unrounded; and how the second step goes on from any such two"""
    x = low(F.silu(norm(y.double(), a['b2'][3]) + r.double()), half).double()[:, :, 4:17]; sc = F.conv3d(x, a['dl'].double(), a['dlb'].double(), padding=1)[:, 0]; z = torch.arange(-6., 7., device=y.device, dtype=torch.float64).view(1, -1, 1, 1); p = F.softmax(sc - .5 * (z / float(a['sg'])) ** 2, 1); so = (p * z).sum(1, keepdim=True)
    w1, n1, w2, b2 = a['r']
    def on(fe, so): o = so + 2.5 * torch.tanh(F.conv2d(F.silu(norm(F.conv2d(fe, w1.double(), padding=1), n1)), w2.double(), b2.double(), padding=1)); o = a['m'] * torch.tanh(o / a['m']); return F.interpolate(o, size=(384, 384), mode='bicubic', align_corners=False).clamp(-a['m'], a['m'])
    return torch.cat([(x * p[:, None]).sum(2), so], 1), so, on
def inputs(r, B, half, dev, k=1.): c3 = lambda t: low(t, half).to(dev).contiguous(memory_format=torch.channels_last_3d); return c3(torch.randn((B, 64, 21, 24, 24), generator=r) * k + .4), c3(torch.randn((B, 64, 21, 24, 24), generator=r) * .7)
def one(L, half, B, nets, seed=0, dev='cpu', q=None, wrong=0):
    Q.setup(L); r = torch.Generator().manual_seed(seed); A = [net(r, half, dev) for _ in range(nets)]; X = [inputs(r, B, half, dev, 1 + .5 * k) for k in range(nets)]; T = [Q.tail(a) for a in A]; P = [tab(y.double().flatten(2).transpose(1, 2), 8).to(dev) for y, _ in X]; over = torch.zeros(B, dtype=torch.int32, device=dev); k, o = T[-1]
    if wrong == 1: k['dl'][3, 1, 26, 7] += .02
    if wrong == 2: k['w1'][8, 4, 0, 31, 0] += .02                             # the weight of the middle layer's place, the 65th number
    if wrong == 3: k['w2'][8, 31] += .003
    if wrong == 4: o['b2'] += 1e-3
    if wrong == 5: o['sg'] *= 1.02
    if wrong == 6: P[-1][0, 7, 0] += int(65536 * 96768 * 2e-2)
    room = (torch.full((nets * B, 576, 9, 8), 3., dtype=X[0][0].dtype, device=dev), torch.full((nets * B, 576), 3., device=dev), torch.full((nets, B, 1, 384, 384), 99., device=dev)); D = Q.ends(L, q, half, T, [(y, v, p) for (y, v), p in zip(X, P)], over, room=room)
    if dev == 'cuda': torch.cuda.synchronize()
    ok = int(over.sum()) == 0; msg = []
    for j, (a, (y, v)) in enumerate(zip(A, X)):
        fe, so, on = truth(a, y, v, half); got = room[0][j * B:j * B + B].reshape(B, 24, 24, 72).permute(0, 3, 1, 2); O = room[1][j * B:j * B + B].view(B, 1, 24, 24); d = (got[:, :65].double() - fe).abs() / step(fe, half, .25); other = float((got[:, :65] != low(fe, half)).double().mean()); far = float(d.max()); eo = float((O.double() - so).abs().max()); d = (D[j].double() - on(got[:, :65].double(), O.double())).abs(); e = float(d.max()); whole = float((D[j].double() - on(low(fe, half).double(), so)).abs().max())
        ok &= other < .02 and far < 1.6 and eo < (2e-3 if half else 5e-3) and e < 1.5e-5 and float(got[:, 65:].abs().max()) == 0; msg.append(f'sums: {other:.1e} with another last digit, most {far:.2f} steps; middle off by {eo:.1e}, shift by {e:.1e} (from the start {whole:.1e})')
    say(ok, wrong, f'end of a focus net half={int(half)} B={B} nets={nets} | ' + ' | '.join(msg)); return D
def place(L, half, B=3, dev='cpu', q=None):
    """the same square in every place of a batch and as either net: the same bytes; a number too large is counted for its square alone"""
    Q.setup(L); r = torch.Generator().manual_seed(9); a = net(r, half, dev); T = [Q.tail(a)] * 2; y, v = inputs(r, B, half, dev); y2, v2 = inputs(r, B, half, dev); out = []
    for k in range(B):
        for j in range(2):
            z, u = [y2.clone(), y2.clone()], [v2.clone(), v2.clone()]; z[j][k], u[j][k] = y[0], v[0]; P = [tab(t.double().flatten(2).transpose(1, 2), 8).to(dev) for t in z]; over = torch.zeros(B, dtype=torch.int32, device=dev); D = Q.ends(L, q, half, T, list(zip(z, u, P)), over)
            if dev == 'cuda': torch.cuda.synchronize()
            out.append(D[j, k].cpu())
    say(all(torch.equal(o, out[0]) for o in out[1:]), 0, f'the same square in {B} places of a batch and as either net, half={int(half)}')
def batch(L, half, sizes=(1, 2, 3), dev='cpu', q=None):
    """the same square in batches of different sizes: the same bytes"""
    Q.setup(L); r = torch.Generator().manual_seed(9); a = net(r, half, dev); y, v = inputs(r, max(sizes), half, dev); out = []
    for B in sizes:
        over = torch.zeros(B, dtype=torch.int32, device=dev); D = Q.ends(L, q, half, [Q.tail(a)], [(y[:B].contiguous(memory_format=torch.channels_last_3d), v[:B].contiguous(memory_format=torch.channels_last_3d), tab(y[:B].double().flatten(2).transpose(1, 2), 8).to(dev))], over)
        if dev == 'cuda': torch.cuda.synchronize()
        out.append(D[0, 0].cpu())
    say(all(torch.equal(o, out[0]) for o in out[1:]), 0, f'the same square in batches of {sizes}, half={int(half)}')
JOBS = [(False, 1, 2, 0), (True, 1, 2, 0), (False, 2, 1, 0)] + [(False, 1, 1, k) for k in (1, 2, 3, 4, 5, 6)]
def every(L, part=(0, 1), dev='cpu', q=None, ways=((0, 0),)):
    n = 0; todo = [(k, a, wy) for k, a in enumerate(JOBS) for wy in (ways[:1] if a[3] else ways)]
    for k, a, wy in [(n_, h, (0, 0)) for n_ in ('place', 'batch') for h in (False, True)] + todo:
        if n % part[1] == part[0]:
            if dev == 'cpu': L.emu_ways(*wy)
            place(L, a, 2 if dev == 'cpu' else 3, dev, q) if k == 'place' else batch(L, a, (1, 2, 3), dev, q) if k == 'batch' else one(L, *a[:3], seed=k, dev=dev, q=q, wrong=a[3])
        n += 1
    print('ALL GOOD' if not bad else f'{bad} BAD', flush=True); return bad
if __name__ == '__main__': a, b = map(int, (sys.argv[2] if len(sys.argv) > 2 else '0/1').split('/')); sys.exit(every(ctypes.CDLL(__import__('os').path.abspath(sys.argv[1])), (a, b), ways=((0, 0), (1, 0), (2, 1), (3, 2), (1, 3)) if len(sys.argv) > 3 else ((0, 0),)) > 0)
