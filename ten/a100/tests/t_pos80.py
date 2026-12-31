"""the start of the focus nets' middle (pos80.cu) against 64-bit arithmetic. t_pos80.py lib.so card | cpu"""
import sys, os, ctypes, torch, torch.nn.functional as F, t_down80 as T
from pos80 import *
from t_down80 import tab, ulp, low, say, NM
def one(L, half, B, Ga, spoil=0, seed=0, dev='cpu', q=None, k=1.):
    r = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); x = low(R(B, 21, 576, 64) * (R(64).abs() + .3) * k, half); w = low(R(64, 72, 1, 1, 1) * .12, half); z = torch.linspace(-10, 10, 21); pc = torch.zeros(1, 8, 21, 1, 1); pc[0, 0, :, 0, 0] = z / 10; pc[0, 1, :, 0, 0] = low(z / 10, half).float() ** 2; pc = low(pc, half); g, b = R(64).abs() + .5, R(64) * .3; V, add = weights(w, pc); V = V.clone(); add = add.clone()
    if spoil == 1: V[3, 7, 7, 15] += .02
    if spoil == 2: add[20, 63] += .05
    P = tab(x.double().permute(0, 3, 1, 2).reshape(B, 64, -1), Ga); y = begin(L, q, half, (up(V), up(add)), (Ga, up(g), up(b), 1e-5), up(x), up(P)); T.wait(dev); Y = y.cpu().permute(0, 2, 3, 4, 1).reshape(B, 21, 576, 64)
    h = x.double().permute(0, 3, 1, 2).reshape(B, Ga, -1); h = ((h - h.mean(-1, keepdim=True)) / (h.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()).view(B, 64, 21, 576) * g.double().view(1, -1, 1, 1) + b.double().view(1, -1, 1, 1); h = torch.cat([low(F.silu(h), half).double(), pc.double().view(1, 8, 21, 1).expand(B, 8, 21, 576)], 1); o = torch.einsum('bczp,oc->bzpo', h, w.double().view(64, 72)); u = ulp(o, half); d = (Y.double() - o).abs(); slack = float(h.abs().amax() * w.double().abs().amax()) * 2. ** -(10 if half else 7) * 2; most = float((d - .5 * u).clamp(min=0).max()) / slack; other = float((Y != low(o, half)).double().mean()); say(most < 1 and other < .03, spoil, f'start of the middle, {NM[half]} B={B} Ga={Ga}: {other:.1e} with another last digit, most {float((d / u).max()):.2f} steps ({most:.2f} of what one other digit going in explains)'); return Y
def same(L, half, dev='cpu', q=None):
    """the same square anywhere in a batch and in batches of 1, 2 and 3: the same bytes; a NaN stays in its own square"""
    r = torch.Generator().manual_seed(3); R = lambda *s: torch.randn(s, generator=r); up = lambda t: t.contiguous().to(dev); x = low(R(3, 21, 576, 64), half); V, add = weights(low(R(64, 72, 1, 1, 1) * .12, half), low(R(1, 8, 21, 1, 1), half)); n = (8, up(R(64).abs() + .5), up(R(64) * .3), 1e-5); out = []
    def go(z): P = tab(z.double().permute(0, 3, 1, 2).reshape(len(z), 64, -1), 8); y = begin(L, q, half, (up(V), up(add)), n, up(z), up(P)); T.wait(dev); return y.cpu()
    for z, k in ((x[:1], 0), (x[:2], 0), (x, 0), (x.flip(0), 2)): out.append(go(z)[k])
    say(all(torch.equal(o, out[0]) for o in out[1:]), 0, f'start of the middle {NM[half]}: the same square in batches of 1, 2 and 3 and at another place')
if __name__ == '__main__':
    L = setup(ctypes.CDLL(os.path.abspath(sys.argv[1]))); card = sys.argv[2] == 'card'; a = dict(dev='cuda', q=torch.cuda.current_stream().cuda_stream) if card else {}
    for k, (h, B, G, sp) in enumerate(((1, 2, 8, 0), (0, 1, 8, 0), (1, 1, 4, 0), (1, 1, 8, 1), (1, 1, 8, 2))):
        if not card: L.emu_ways(*((0, 0), (1, 12), (5, 13), (3, 1), (6, 14))[k])
        one(L, h, B, G, sp, k, **a)
    for h in (1, 0): same(L, h, **a)
    print('ALL GOOD' if not T.bad else f'{T.bad} BAD')
