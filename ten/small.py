"""weights for small.cu: how each step wants them laid down"""
import torch, torch.nn.functional as F
def pieces(w):
    """(outputs, inputs) with both multiples of 16 -> (outputs/128, inputs/16) matrices of 128 outputs x 16 inputs as the matrix unit reads them: 8 numbers a row of 16 bytes, all 128 rows of the first 8 inputs, then of the other 8"""
    O, I = w.shape; return w.reshape(O // 128, 128, I // 16, 2, 8).permute(0, 2, 3, 1, 4)                                                    # (part, run of 16 inputs, half, row, 8)
def dws(dw): return F.pad(dw.reshape(len(dw), 7, 7).float(), (0, 1)).contiguous()                                                       # 7x7 weights, 32-bit, 8 numbers a line
def mlps(p1, p2):
    """384 -> 1152 and 1152 -> 384 in the order mlp() uses them: run 0 up, 1 up, 0 back, 2 up, 1 back ... 8 back"""
    a, b, R = pieces(p1.reshape(1152, 384)), pieces(p2.reshape(384, 1152)), 9; up = lambda j: a[j].reshape(-1); back = lambda j: b[:, 8 * j:8 * j + 8].transpose(0, 1).reshape(-1); o = [up(0)]
    for j in range(1, R): o += [up(j), back(j - 1)]
    return torch.cat(o + [back(R - 1)]).contiguous()
# ---- how the readers call small.cu
def setup(L):
    import ctypes as c; P, i, f = c.c_void_p, c.c_int, c.c_float; L.widex.argtypes = [P] + [i] * 6 + [f] + [P] * 12; return L
def blocks(bl):
    """weights of the bottom's blocks as Ten holds them (dw, db, (groups, g, b, eps), p1, b1, p2, b2, gamma) -> as widex wants them. 384 channels in 16 groups, all on one card"""
    o = []
    for dw, db, n, p1, b1, p2, b2, g in bl: assert n[0] == 16 and dw.shape[0] == 384 and p1.shape[0] == 1152 and db is not None; o.append((dws(dw), db.contiguous(), n[1], n[2], mlps(p1.contiguous().view(1152, 384), p2.contiguous().view(384, 1152)), b1.float().contiguous(), b2.float().contiguous(), g.contiguous(), n[3]))
    return o
def wide(L, q, half, x, W, over):
    """x: (pictures, 384, 24, 24), 16-bit, channels last -> the same through all blocks W; between the blocks the numbers stay in 32 bits. over: a counter a picture for numbers too large"""
    B = len(x); Z = torch.empty(((B * 576 + 127) // 128, 48, 128, 8), dtype=x.dtype, device=x.device); y = torch.empty((B, 576, 384), device=x.device); o = torch.empty_like(x); a = x
    for k, w in enumerate(W): last = k == len(W) - 1; to = o if last else y; e = L.widex(q, int(half), 3, B, int(k == 0), int(last), 5, w[8], a.data_ptr(), *[t.data_ptr() for t in w[:8]], Z.data_ptr(), to.data_ptr(), over.data_ptr()); assert e == 0, e; a = to
    return o
