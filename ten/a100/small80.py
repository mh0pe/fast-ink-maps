"""the bottom's blocks on Ampere cards (small80.cu): weights and calls"""
import ctypes as c, torch, eights as F
from small import dws
def setup(L): P, i, f = c.c_void_p, c.c_int, c.c_float; L.dwnx.argtypes = [P] + [i] * 3 + [f] + [P] * 7; L.curvex.argtypes = [P, i, i, P, P]; L.backx.argtypes = [P] + [i] * 4 + [P] * 5; return L
def blocks(bl):
    """weights as Ten holds them (dw, db, (groups, g, b, eps), p1, b1, p2, b2, gamma)"""
    for dw, db, n, p1, b1, p2, b2, g in bl: assert n[0] == 16 and dw.shape[0] == 384 and p1.shape[:2] == (1152, 384) and p2.shape[:2] == (384, 1152) and db is not None
    return [(dws(dw), db.contiguous(), n[1], n[2], n[3], p1, b1.float().contiguous(), p2, b2.float().contiguous(), g.contiguous()) for dw, db, n, p1, b1, p2, b2, g in bl]
def wide(L, q, half, x, W, over):
    """x: (pictures, 384, 24, 24), 16-bit, channels last -> the same through all blocks W; between the blocks the numbers stay in 32 bits"""
    B = len(x); assert x.shape[1:] == (384, 24, 24) and x.is_contiguous(memory_format=torch.channels_last); Z = torch.empty_like(x); y = torch.empty((B, 384, 24, 24), device=x.device, memory_format=torch.channels_last); o = torch.empty_like(x); a = x; d = lambda t: t.data_ptr(); half = int(half)
    for k, (dw, db, g, b, eps, p1, b1, p2, b2, gam) in enumerate(W):
        first, last = int(k == 0), int(k == len(W) - 1); to = o if last else y; e = L.dwnx(q, half, B, first, eps, d(a), d(dw), d(db), d(g), d(b), d(Z), d(over)); assert e == 0, e
        h = F.conv2d(Z, p1); assert h.is_contiguous(memory_format=torch.channels_last); e = L.curvex(q, half, B, d(b1), d(h)); assert e == 0, e; u = F.conv2d(h, p2); assert u.is_contiguous(memory_format=torch.channels_last); e = L.backx(q, half, B, first, last, d(b2), d(gam), d(u), d(a), d(to)); assert e == 0, e; a = to
    return o
