"""weights and call for the start of the focus nets' middle on Ampere cards (pos80.cu), in place of apply + conv3d(pos).
    L = setup(library); S = start(a) for a dict of Ten.foc, after its averages' norm n; f = begin(L, q, half, S, n, x, P)"""
import ctypes, torch
P_, i_, f_ = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
def setup(L): L.posx.argtypes = [P_] + [i_] * 5 + [f_] + [P_] * 7; return L
at = lambda t: t if isinstance(t, int) else t.data_ptr()
def weights(w, pc):
    """w: (64, 72, 1, 1, 1), pc: (1, 8, D, 1, 1), both 16-bit -> [16 inputs][8 answers][answer][16 inputs], and what the last 8 inputs give in every layer, 32-bit"""
    w = w.reshape(64, 72); V = w[:, :64].reshape(8, 8, 4, 16).permute(2, 0, 1, 3).contiguous(); return V, (pc.reshape(8, -1).T.double() @ w[:, 64:].T.double()).float().contiguous()
start = lambda a: weights(a['pos'].contiguous(), a['pc'])
def begin(L, q, half, S, n, x, P, B=None, D=21, HW=576):
    """x: 16-bit, a place's 64 channels side by side, B squares x D layers x HW places; n = (groups, g, b, eps); P: address of x's averages -> the same shape, (B, 64, D, 24, 24) with the channels last"""
    B = B or x.numel() // (D * HW * 64); s = int(HW ** .5); y = torch.empty((B, 64, D, s, HW // s), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d); e = L.posx(q, int(half), B, D, HW, n[0], n[3], at(n[1]), at(n[2]), at(x), at(P), at(S[0]), at(S[1]), at(y)); assert e == 0, e; return y
