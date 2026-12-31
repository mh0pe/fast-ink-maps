"""weights and calls for the 3D layers 64 -> 64 of the focus nets on Ampere cards (mid80.cu). Same names as middle.py: C = [core(a) for a in the two dicts of Ten.foc]; Y = middle(L, q, half, C, [f1, f2], sums, over)"""
import ctypes, torch
P_, i_, f_ = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
def setup(L): L.midx.argtypes = [P_] + [i_] * 8 + [f_] + [P_] * 10; return L
at = lambda t: None if t is None else t if isinstance(t, int) else t.data_ptr()
def heavy(w):
    """(64, 64, KD, 3, 3), 16-bit -> [run of 16 inputs][layer of the kernel][neighbour][8 answers][half][answer][8 inputs]"""
    return w.reshape(8, 8, 4, 2, 8, w.shape[2], 9).permute(2, 5, 6, 0, 3, 1, 4).contiguous()
def layer(L, q, half, X, P, n, R, U, V, Y, Q, over, kd, dil, size=None):
    """X, R, U, Y: (B, D, H, W, 64), or in any other shape with size = (B, D, H, W); P, n = (groups, g, b, eps): averages of X and what follows them, or None"""
    B, D, H, W = size or X.shape[:4]; G, g, b, eps = n if n else (8, None, None, 0.); e = L.midx(q, int(half), B, D, H, W, kd, dil, G, eps, at(g), at(b), at(X), at(P), at(R), at(U), at(V), at(Y), at(Q), at(over)); assert e == 0, e
def core(a):
    w = lambda c: heavy(c.w.contiguous()); (c1, n1, c2, n2), (c3, n3, c4, n4) = a['b1'], a['b2']; assert all(c.kind == '3d' for c in (c1, c2, c3, c4)); return [(w(c1), 5, 1), (w(c2), 5, 1), (w(c3), 5, 2), (w(c4), 3, 1)], (n1, n2, n3)
def middle(L, q, half, C, f, sums, over):
    out = []
    for (V, n), x in zip(C, f):
        new = lambda: torch.empty_like(x); y, P, U = x, None, new(); size = (len(x), 21, 24, 24)
        for j, (v, kd, dil) in enumerate(V): z, Q = new(), sums(len(x), 8); layer(L, q, half, y, P, n[j - 1] if j else None, x if j == 2 else None, U if j == 2 else None, v, z, Q, over, kd, dil, size); y, P = z, Q
        out.append((y, U, P))
    return out
