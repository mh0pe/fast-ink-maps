"""the planar nets' middle levels of the way up (rise.cu): weights as it wants them, and the calls.
    L = setup(library); W = level(entry of Planar.d)      # (1x1 weights (4 C, CI, 1, 1), shift, (3x3 weights, shift, norm, 1)): 320 -> 256 -> 256 at 48x48 or 256 -> 128 -> 128 at 96x96
    S, P = up(L, q, half, x, P, n, W, k, sums, over)      # x: the level below, 16-bit, channels last: raw answers with averages P and norm n = (groups, g, b, eps), or already bent (P = None); k: what comes across (bent); sums(B, groups): address of a cleared piece of the averages' table
S: raw answers at twice the size with their averages P; their norm is W['n']. The 3x3 convolution's own shift falls out, because every channel has its own average"""
import ctypes, torch
P_, i_ = ctypes.c_void_p, ctypes.c_int
class Lift3(ctypes.Structure): _fields_ = [(k, P_) for k in 'X P g b sh V U'.split()] + [('eps', ctypes.c_float)]
class Cross3(ctypes.Structure): _fields_ = [(k, P_) for k in 'X0 X1 V S P'.split()]
def setup(L): L.liftx.argtypes = [P_] + [i_] * 6 + [P_]; L.crossx.argtypes = [P_] + [i_] * 5 + [P_, P_]; return L
at = lambda t: None if t is None else t if isinstance(t, int) else t.data_ptr()
last = lambda x: x.is_contiguous(memory_format=torch.channels_last)
def lifts(w):
    """(4 C, CI): the places in the order (0,0) (0,1) (1,0) (1,1) -> (parts of 512 outputs, CI/16, 2 x 256 outputs, half, 256, 8)"""
    O, I = w.shape[:2]; return w.reshape(O // 512, 2, 256, I // 16, 2, 8).permute(0, 3, 1, 4, 2, 5).contiguous()
def crosses(w):
    """(CO, 2 C, 3, 3) -> (CO/128, C/8, 9 neighbours, half, 128 answers, 8 inputs)"""
    O, I = w.shape[:2]; return w.reshape(O // 128, 128, I // 16, 2, 8, 9).permute(0, 2, 5, 3, 1, 4).contiguous()
def level(d): w, sh, c = d; return dict(V1=lifts(w), sh=sh, V3=crosses(c[0]), n=c[2], C=len(sh), CI=w.shape[1])
def lift(L, q, half, x, P, n, W):
    B, CI, h = x.shape[:3]; C = W['C']; assert last(x) and CI == W['CI'] and x.shape[3] == h and (n is None or n[0] == CI); U = torch.empty((B, C, 2 * h, 2 * h), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    a = Lift3(X=at(x), P=at(P), g=at(n[1]) if n else None, b=at(n[2]) if n else None, sh=at(W['sh']), V=at(W['V1']), U=at(U), eps=n[3] if n else 0.); e = L.liftx(q, int(half), int(P is not None), B, h, CI, C, ctypes.byref(a)); assert e == 0, e; return U
def cross(L, q, half, u, k, W, P, over):
    B, C, H = u.shape[:3]; CO = W['V3'].shape[0] * 128; assert last(u) and last(k) and u.shape == k.shape and u.dtype == k.dtype and W['V3'].shape[1] * 8 == C; S = torch.empty((B, CO, H, H), dtype=u.dtype, device=u.device, memory_format=torch.channels_last)
    a = Cross3(X0=at(u), X1=at(k), V=at(W['V3']), S=at(S), P=at(P)); e = L.crossx(q, int(half), B, H, C, CO, ctypes.byref(a), at(over)); assert e == 0, e; return S
def up(L, q, half, x, P, n, W, k, sums, over): Q = sums(len(x), W['V3'].shape[0] * 128); return cross(L, q, half, lift(L, q, half, x, P, n if P is not None else None, W), k, W, Q, over), Q
