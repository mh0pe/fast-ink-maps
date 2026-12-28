"""weights laid out for the matrix units: every lane of a warp finds the 4 weights it holds in one 8-byte read"""
import torch
def lanes(w):
    """w: (steps, outputs O, inputs C) -> (steps, C/16, O/8, 32, 4), numbers as in ten.cu"""
    S, O, C = w.shape; t = torch.arange(32); n, j = t // 4, t % 4; h = torch.arange(O // 8)[:, None]; b = torch.arange(C // 16)[:, None, None]; i = torch.arange(4)
    o = (n // 2) * (O // 4) + 2 * h + n % 2; c = (j[:, None] * (C // 4) + 4 * b + i)                       # (O/8, 32), (C/16, 32, 4)
    return w[:, o[None, :, :, None], c[:, None]].contiguous()
def heads(w):
    """w: (4 heads, M) -> (pieces, 32, 4): head k answers in output column 2k, the odd columns are 0"""
    M = w.shape[1]; K = (M + 15) // 16; q = torch.zeros((K, 32, 4), dtype=w.dtype)
    for t in range(32):
        n, j = t // 4, t % 4
        if n % 2 == 0:
            for k in range(K):
                for i in range(4):
                    if 4 * k + i < M // 4: q[k, t, i] = w[n // 2, j * (M // 4) + 4 * k + i]
    return q.contiguous()
def firsts(w):
    """w: (16 outputs, 3 layers, KH, KH), one input: the first convolution's weights by lane, numbers as in first16(): 4 weights are 3 layers of one neighbour and a 0"""
    O, D, KH, _ = w.shape; NB = (KH * KH + 3) // 4; v = torch.zeros((1, O, 16 * NB), dtype=w.dtype)
    for q in range(KH * KH): i, j = q // 4, q % 4; c = j * (4 * NB) + 4 * i; v[0, :, c:c + 3] = w[:, :, q // KH, q % KH]
    return lanes(v)[0]
