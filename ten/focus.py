"""the end of the focus nets (focus.cu): weights as it wants them, and the call.
    L = setup(library); T = [tail(a) for a in the two dicts of Ten.foc]; dz = ends(L, q, half, T, [(y, r, P), (y, r, P)], over)     # one or both nets at once
y: what the last convolution gave, r: what is added before the bend, both 16-bit, (squares, 64, 21, 24, 24), channels last; P: address of y's averages (squares, 8 groups, 3), done or on their way in the same stream; dz: (nets, squares, 1, 384, 384)"""
import ctypes, torch, torch.nn.functional as F
P_, i_, f_ = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
class Net(ctypes.Structure): _fields_ = [(k, P_) for k in 'y r P g b dl w1 g1 b1 w2'.split()] + [(k, f_) for k in 'eps eps1 dlb sg b2 m'.split()]
def setup(L): L.tailx.argtypes = [P_] + [i_] * 4 + [P_] * 6; return L
def tail(a):
    """a: one net as Ten.foc holds it"""
    dl = a['dl'].contiguous(); w1, n1, w2, b2 = a['r']; n = a['b2'][3]; assert n[0] == 8 and n1[0] == 4 and dl.shape == (1, 64, 3, 3, 3) and w1.shape == (32, 65, 3, 3); up = lambda t: t.contiguous().to(a['dl'].device)
    d = F.pad(dl.reshape(64, 27).T, (0, 0, 0, 5)).reshape(32, 4, 2, 8).permute(1, 2, 0, 3)                                                     # (run of 16 channels, half, 27 neighbours + 5 empty, 8 channels)
    w = F.pad(w1.contiguous().permute(2, 3, 0, 1).reshape(9, 32, 65), (0, 15)).reshape(9, 32, 5, 2, 8).permute(0, 2, 3, 1, 4)              # (neighbour, run, half, 32 answers, 8 channels)
    keep = dict(g=up(n[1]), b=up(n[2]), dl=up(d), w1=up(w), g1=up(n1[1]), b1=up(n1[2]), w2=up(w2.contiguous().float().reshape(32, 9).T)); one = dict(eps=n[3], eps1=n1[3], dlb=float(a['dlb'].float()), sg=float(a['sg']), b2=float(b2.float()), m=float(a['m'])); return keep, one
def ends(L, q, half, T, X, over, part=3, room=None):
    B, dv = len(X[0][0]), X[0][0].device; Fe, O, D = room or (torch.empty((len(T) * B, 576, 9, 8), dtype=X[0][0].dtype, device=dv), torch.empty((len(T) * B, 576), device=dv), torch.empty((len(T), B, 1, 384, 384), device=dv)); N = [Net(y=y.data_ptr(), r=r.data_ptr(), P=p if isinstance(p, int) else p.data_ptr(), **{k: v.data_ptr() for k, v in keep.items()}, **one) for (keep, one), (y, r, p) in zip(T, X)]
    e = L.tailx(q, int(half), part, len(T), B, ctypes.byref(N[0]), ctypes.byref(N[-1]), Fe.data_ptr(), O.data_ptr(), D.data_ptr(), over.data_ptr()); assert e == 0, e; return D
