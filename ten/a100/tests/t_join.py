"""the joined step for wide layers (join.cu) against 64-bit arithmetic: python t_join.py join_emu.so part/parts"""
import sys, os, ctypes, torch, torch.nn.functional as F
from t_pool import sums
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; p = lambda t: None if t is None else t.data_ptr(); bad = 0
low = lambda t, half: t.to(torch.float16 if half else torch.bfloat16)
call = 'joinx'                                                                   # or 'flowx'
def pack_w(w): CO, C, KD = w.shape[:3]; CI = (C + 15) // 16; W = torch.zeros((CO, CI * 16, KD * 9), dtype=w.dtype, device=w.device); W[:, :C] = w.reshape(CO, C, KD * 9); return W
def pack(w, N, rk=1):
    """weights (CO, C, KD, 3, 3) as the unit wants them: [part][16 inputs][layer step][neighbour][half][output][8]; rk 3: [part][16 inputs][neighbour][half][layer step, last first][output][8]"""
    CO, C, KD = w.shape[:3]; CI = (C + 15) // 16; W = torch.zeros((CO, CI * 16, KD, 9), dtype=w.dtype, device=w.device); W[:, :C] = w.reshape(CO, C, KD, 9); W = W.view(CO // N, N, CI, 2, 8, KD, 9)
    if rk == 6:                                                                 # flat80.cu: [16 inputs][neighbour][16 outputs][two groups: 0,1,4,5,.. and 2,3,6,7,..][half][output][8 inputs]; a last single group in its own order
        W = pack_w(w); o = torch.tensor([b * 16 + (r >> 1) * 4 + z * 2 + (r & 1) for b in range(CO // 16) for z in (0, 1) for r in range(8)] + list(range(CO // 16 * 16, CO)), device=w.device); return W[o].view(CO // 8, 8, CI, 2, 8, 9).permute(2, 5, 0, 3, 1, 4).contiguous()
    if rk == 5: return W.reshape(CO // N, N // 8, 8, CI, 2, 8, KD, 9).permute(0, 3, 7, 6, 1, 4, 2, 5).contiguous()          # for the A100's step: [part][16 inputs][neighbour][layer][8 outputs][half][output][8 inputs]
    return (W.permute(0, 2, 5, 6, 3, 1, 4) if rk == 1 else W.flip(5).permute(0, 2, 6, 3, 5, 1, 4)).contiguous()
def blocks(x):
    """(B, D, H, W, C) in blocks of 16 channels, each a whole picture"""
    C = x.shape[-1]; x = F.pad(x, (0, -C % 16)); return x.view(*x.shape[:4], -1, 16).permute(0, 1, 4, 2, 3, 5).contiguous()
def pairs(x):
    """(B, D, H, W, C): two layers side by side in a picture"""
    B, D, H, W, C = x.shape; return x.view(B, D // 2, 2, H, W, C).permute(0, 1, 3, 4, 2, 5).contiguous()
def unblocks(x, C): return x.permute(0, 1, 3, 4, 2, 5).flatten(4)[..., :C].contiguous()
def one_way(t):
    """a table of sums with the carry between its two halves done: equal numbers look equal"""
    return torch.stack([t[..., 0], t[..., 1] & 0xffffffff, t[..., 2] + (t[..., 1] >> 32)], -1)
def part(CO, kd): return {256: 128, 320: 160}.get(CO, CO)
def one(L_, half, act, B, H, W, D, C, CO, kd, Ga, Gb, R=False, S=False, plain=False, seed=0, dev='cpu', q=None, wrong=0, way=0, turn=False):
    """turn: also with the squares in other places of a longer batch: the same bytes must come out"""
    global bad; L = getattr(L_, call); L.argtypes = [P] + [i] * 12 + [f] + [P] * 11; rk = max(1, L(None, int(half), act, way, B, H, W, D, C, CO, kd, Ga, Gb, 1e-5, None, None, None, 1 if R else None, None, None, 1 if S else None, None, None, None, None)) if call == 'flowx' else 1; r = torch.Generator().manual_seed(seed); rn = lambda *s: torch.randn(s, generator=r); up = lambda t: None if t is None else t.contiguous().to(dev)
    x = low(rn(B, D, H, W, C) + rn(C) * .3, half); res = low(rn(B, D, H, W, C) * .5, half) if R else None; add = low(rn(B, D, H, W, CO), half) if S else None; w = low(rn(CO, C, kd, 3, 3) / (C * 9 * kd) ** .5, half); g, b = rn(C) * .3 + 1, rn(C) * .3; T = None if plain else sums(x.float().view(B, -1, C), Ga)
    u = x.double()
    if not plain: m = u.view(B, -1, Ga, C // Ga); mu, va = m.mean((1, 3)), m.transpose(1, 2).reshape(B, Ga, -1).var(-1, unbiased=False); e = lambda t: t.repeat_interleave(C // Ga, 1)[:, None, None, None]; u = (u - e(mu)) / (e(va) + 1e-5).sqrt() * g.double() + b.double()
    if R: u = u + res.double()
    u = F.silu(u) if act == 1 else F.leaky_relu(u, .01) if act == 2 else u; u = low(u.float(), half).double(); y = F.conv3d(u.permute(0, 4, 1, 2, 3), w.double(), padding=(kd // 2, 1, 1)).permute(0, 2, 3, 4, 1)
    if S: y = y + add.double()
    wt = w.clone()
    if wrong == 1: wt[CO - 1, C - 1, 0, 2, 2] += .1
    lx, lr, lu, ls, ly = (way >> b & 1 for b in range(8, 13)); in_ = lambda t, b: None if t is None else blocks(t) if b else t; V, gd, bd = map(up, (pack(wt, part(CO, kd), rk), g, b))
    def go(o):
        n = len(o); s = lambda t: None if t is None else t[o]; Y = up(in_(torch.full((n, D, H, W, CO), 77., dtype=x.dtype), ly)); U = up(in_(torch.full_like(x[o], 55.), lu)) if R else None; Pn = torch.zeros((n, Gb, 3), dtype=torch.int64, device=dev); over = torch.zeros(n, dtype=torch.int32, device=dev); Xd, Rd, Sd, Td = map(up, (pairs(s(x)) if way >> 13 & 1 else in_(s(x), lx), in_(s(res), lr), pairs(s(add)) if way >> 14 & 1 and S else in_(s(add), ls), s(T)))
        e = L(q, int(half), act, way, n, H, W, D, C, CO, kd, Ga, Gb, 1e-5, p(gd), p(bd), p(Xd), p(Rd), p(Td), p(V), p(Sd), p(Y), p(U), p(Pn), p(over)); assert e == 0, e
        if dev == 'cuda': torch.cuda.synchronize()
        return Y, U, Pn, over
    Y, U, Pn, over = go(list(range(B))); moved = ''
    if turn:
        o = [B - 1] + list(range(B)) + [0]; Y2, U2, P2, _ = go(o); used = lambda t: unblocks(t, CO) if ly else t; eq = torch.equal(used(Y2), used(Y)[o]) and torch.equal(one_way(P2), one_way(Pn)[o]); moved = f'; in other places of a batch the same bytes {eq}'
        if not eq: bad += 1; print('BAD another place in the batch changes the answer')
    Y, Pn = Y.cpu(), Pn.cpu(); Y = unblocks(Y, CO) if ly else Y; U = unblocks(U.cpu(), C) if lu and U is not None else U; scale = float(y.abs().mean()); d = (Y.double() - y).abs(); step = 2. ** (torch.floor(torch.log2(y.abs().clamp(min=1e-4))) - (10 if half else 7)); most = float((d / (.5 * step + scale * (2e-3 if half else 6e-3))).max()); mean = float(d.mean()) / scale; Sx = sums(Y.float().view(B, -1, CO), Gb); tot = lambda t: [(int(a[0]), int(a[1]) + (int(a[2]) << 32)) for a in t.view(-1, 3)]; n1 = Y.shape[1:4].numel() * CO // Gb; near = max(max(abs(a[0] - b[0]) / 65536 / n1 / (b[1] / 2 ** 32 / n1) ** .5, abs(a[1] - b[1]) / b[1]) for a, b in zip(tot(Pn), tot(Sx))); same = near < 1e-6; ok = most < 1 and same and int(over.sum()) == 0; msg = ''
    if R: du = (U.cpu().double() - u).abs(); uo = float((du / (u.abs() * 2. ** -(10 if half else 7) + 2e-5)).max()); ok &= uo < 1.6; msg = f', bent numbers kept, most {uo:.2f} steps off'
    good = ok != bool(wrong); bad += not good; print(('ok ' if good else 'BAD'), f'{call[:4]} way {way} half={int(half)} act={act} {B}x{D}x{H}x{W} {C}->{CO} deep {kd} R={int(R)} S={int(S)} plain={int(plain)} | off by {mean:.1e} on average, most {most:.2f} of what is allowed; averages off by {near:.1e}{msg}{moved}' + (' (planted error)' if wrong else ''), flush=True)
J = [(False, 1, 2, 32, 48, 8, 48, 48, 3, 16, 16), (False, 1, 1, 48, 32, 8, 48, 48, 3, 16, 16, False, True), (False, 1, 1, 32, 16, 4, 96, 96, 3, 16, 16, False, True), (False, 1, 1, 16, 16, 2, 256, 256, 3, 16, 16, False, True), (False, 1, 2, 48, 32, 1, 24, 24, 1, 12, 12, False, True), (False, 1, 1, 32, 32, 1, 48, 48, 1, 16, 16), (False, 1, 1, 24, 24, 1, 96, 96, 1, 16, 16, False, True), (False, 1, 1, 16, 24, 1, 256, 256, 1, 16, 16),
     (True, 2, 2, 48, 32, 1, 32, 32, 1, 32, 32, True), (False, 2, 1, 32, 40, 1, 32, 32, 1, 32, 32), (False, 0, 1, 32, 32, 1, 32, 32, 1, 32, 32, False, False, True), (True, 2, 1, 32, 32, 1, 64, 64, 1, 64, 64, True), (False, 2, 1, 32, 24, 1, 128, 128, 1, 128, 128, True), (True, 2, 1, 16, 16, 1, 256, 256, 1, 256, 256, True), (False, 2, 1, 24, 24, 1, 320, 320, 1, 320, 320, True), (True, 2, 2, 12, 12, 1, 320, 320, 1, 320, 320), (False, 1, 1, 32, 16, 8, 48, 48, 3, 16, 16, False, False, False, 1), (True, 0, 1, 32, 32, 1, 64, 32, 1, 64, 32, False, False, True)]
LAY = (0x1f00, 0, 0x1f00, 0x0f00, 0x1000, 0x0300, 0x1c00, 0x1000)                      # which arrays lie in blocks of 16 channels
def every(L, pt=(0, 1), dev='cpu', q=None, ways=((0, 0),)):
    """ways: for the stand-in, (matrix unit as late as possible, which threads come first: see emu.h)"""
    n = 0
    for k, a in enumerate(J):
        for way in ((0, 1) if call == 'flowx' and a[7] == 96 and a[8] == 3 else (0,)):
            for i_, (lz, bk) in enumerate(ways):
                lay = LAY[(k + i_) % len(LAY)] if call == 'flowx' else 0; lay |= (0x2000 if k + i_ & 1 and not lay & 256 else 0) | (0x4000 if k + i_ & 2 and not lay & 2048 and a[10] is not None else 0) if a[7] == 48 and a[8] == 3 else 0
                if n % pt[1] == pt[0]:
                    if dev == 'cpu': L.emu_ways(lz, bk)
                    one(L, *a[:14], seed=k, dev=dev, q=q, wrong=a[14] if len(a) > 14 else 0, way=way + lay, turn=dev != 'cpu' or i_ == k % len(ways))
                n += 1
    print('ALL GOOD' if not bad else f'{bad} BAD'); return bad
if __name__ == '__main__': a, b = map(int, sys.argv[2].split('/')); call = sys.argv[3] if len(sys.argv) > 3 else call; sys.exit(every(ctypes.CDLL(os.path.abspath(sys.argv[1])), (a, b), ways=((0, 1), (1, 0), (0, 3), (2, 2), (3, 0)) if call == 'flowx' else ((0, 0),)) > 0)
