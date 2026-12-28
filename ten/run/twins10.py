"""Squares that neighbouring windows of a sheet share are drawn once. Two squares are twins when their 21 layers and their brightness table are the same, byte for byte (four random sums over the layers, chance of a mistake below 1 in 2^120; the table itself is part of the name), and the same reader draws them the same way round. The second one's answer is the first one's, laid down again: a reader gives a square the same bytes wherever it stands in a batch, so the finished maps don't change by a byte.
Only squares on a window's rim can have a twin in a window that shares a strip of 384 places. Their answers stay on the card (V5 1.2 MB, V3 .6 MB each) until `room` is full, oldest first out.
In both10.py: patch_twins.py puts the few lines in."""
import collections, hashlib, torch
T = 384; R = None
def weights(D):
    global R
    if R is None or R.shape[1] < D: g = torch.Generator('cuda').manual_seed(20261224); R = torch.randint(-2 ** 63, 2 ** 63 - 1, (4, D, T, T // 4), dtype=torch.int64, device='cuda', generator=g)
    return R[:, :D]
@torch.inference_mode()
def rim(v, yx):
    """v: a window's layers (whole numbers, on the card); yx: places of squares. -> {place: name of its content} for the squares on the window's rim"""
    D, H, W = v.shape; P = sorted({(int(y), int(x)) for y, x in yx if y == 0 or x == 0 or y == H - T or x == W - T}); r = weights(D); o = []
    for a in range(0, len(P), 8):
        x = torch.stack([v[:, y:y + T, q:q + T] for y, q in P[a:a + 8]]).contiguous().view(torch.int32).long() & 0xffffffff; o.append(torch.stack([(x * w).sum((1, 2, 3)) >> 32 for w in r], 1)); del x
    return dict(zip(P, map(tuple, torch.cat(o).tolist()))) if P else {}
def names(z, nm, K):
    """z: a side of a window, nm: which reader and side. -> {number of the square: name}"""
    n = [k for k, (y, x) in enumerate(z.yx.tolist()) if (y, x) in K]
    if not n: return {}
    L = z.L[n].cpu().numpy(); return {k: (nm, K[tuple(z.yx[k].tolist())], hashlib.blake2b(l.tobytes(), digest_size=16).digest(), k in z.odd) for k, l in zip(n, L)}
class One: __slots__ = 'y flag ev more'.split(); __init__ = lambda s: (setattr(s, 'y', None), setattr(s, 'more', []), None)[-1]
class Known(collections.OrderedDict):
    """name -> One: a square that waits, is under way, or is done"""
    def __init__(s, room): super().__init__(); s.room, s.used, s.twice = room, 0, 0
    def new(s, name): o = s[name] = One(); return o
    def done(s, o, y, flag, q):
        """y: the answer (maps, T, T), on stream q; copied, because the next batch writes over it"""
        with torch.cuda.stream(q): o.y = y.clone(); o.ev = q.record_event()
        o.flag = flag; s.used += o.y.numel() * 4
        while s.used > s.room:
            k = next((k for k, a in s.items() if a.y is not None), None)
            if k is None: break
            s.used -= s.pop(k).y.numel() * 4
