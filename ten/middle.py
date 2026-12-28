"""the middle of the focus nets (deep.cu): weights as it wants them, and the calls.
    L = setup(library); C = [core(a) for a in the two dicts of Ten.foc]; Y = middle(L, q, half, C, [f1, f2], sums, over)     # one or both nets at once
f: what goes into the first block: 16-bit, (squares, 64, 21, 24, 24), channels last; sums(squares, groups): address of a cleared piece of the whole-number table (Steps.sums). Gives for every net (y, r, P) as focus.ends() wants it"""
import ctypes, torch
P_, i_ = ctypes.c_void_p, ctypes.c_int
class Lay3(ctypes.Structure): _fields_ = [(k, P_) for k in 'y r P g b X U'.split()] + [('eps', ctypes.c_float)]
class Deep3(ctypes.Structure): _fields_ = [(k, P_) for k in 'X V Y P'.split()]
def setup(L): L.layx.argtypes = [P_] + [i_] * 6 + [P_] * 2; L.deepx.argtypes = [P_] + [i_] * 5 + [P_] * 3; return L
at = lambda t: None if t is None else t if isinstance(t, int) else t.data_ptr()
def deeps(w):
    """(64, 64, KD, 3, 3), 16-bit -> (KD + 1 layers, 4 runs of 16 inputs, 9 places, half, 128 rows: 64 answers of one layer and 64 of the next, 8 inputs)"""
    K = w.shape[2]; z = torch.zeros_like(w[:, :, 0]); return torch.stack([torch.cat([w[:, :, e] if e < K else z, w[:, :, e - 1] if e else z]).reshape(128, 4, 2, 8, 9).permute(1, 4, 2, 0, 3) for e in range(K + 1)]).contiguous()
def size(B, dil): return B * 63 * (8 + 2 * dil) * (24 + 2 * dil) * 64                                                                          # numbers
def lay(L, q, half, I, dil):
    """I: for every net (y, r or None, P or None, (groups, g, b, eps) or None, X, U or None)"""
    N = [Lay3(y=at(y), r=at(r), P=at(p), g=at(n[1]) if n else None, b=at(n[2]) if n else None, X=at(X), U=at(U), eps=n[3] if n else 0.) for y, r, p, n, X, U in I]; e = L.layx(q, int(half), len(I), len(I[0][0]), int(I[0][3] is not None), int(I[0][1] is not None), dil, ctypes.byref(N[0]), ctypes.byref(N[-1])); assert e == 0, e
def deep(L, q, half, I, B, kd, dil, over):
    """I: for every net (X, V, Y, P)"""
    N = [Deep3(*map(at, v)) for v in I]; e = L.deepx(q, int(half), len(I), B, kd, dil, ctypes.byref(N[0]), ctypes.byref(N[-1]), at(over)); assert e == 0, e
def core(a):
    """a: one net as Ten.foc holds it. b1 = (Conv, norm, Conv, norm), b2 the same; their weights as they were before they were laid flat: Conv.w is (64, 64, KD, 3, 3) for the '3d' kind"""
    w = lambda c: deeps(c.w.contiguous()); (c1, n1, c2, n2), (c3, n3, c4, n4) = a['b1'], a['b2']; assert all(c.kind == '3d' for c in (c1, c2, c3, c4)); return [(w(c1), 5, 1), (w(c2), 5, 1), (w(c3), 5, 2), (w(c4), 3, 1)], (n1, n2, n3)
def middle(L, q, half, C, f, sums, over):
    B, dt, dv = len(f[0]), f[0].dtype, f[0].device; k = range(len(C)); X = [torch.empty(size(B, 2), dtype=dt, device=dv) for _ in k]; new = lambda: [torch.empty_like(t) for t in f]; y, U, P = new(), new(), None; r = [None] * len(C)
    for j in range(4):
        n = [c[1][j - 1] if j else None for c in C]; d = C[0][0][j][2]; lay(L, q, half, [(f[i] if j == 0 else y[i], f[i] if j == 2 else None, P[i] if j else None, n[i], X[i], U[i] if j == 2 else None) for i in k], d); y = new() if j else y; P = [sums(B, 8) for _ in k]; deep(L, q, half, [(X[i], C[i][0][j][0], y[i], P[i]) for i in k], B, C[0][0][j][1], d, over)
    return [(y[i], U[i], P[i]) for i in k]
