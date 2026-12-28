"""weights for the way up (up.cu), as the matrix unit wants them"""
import torch
def stat(w):
    """w: (16, 16, 3, 3) -> (9 neighbours, 2 halves, 16 outputs, 8)"""
    return w.permute(2, 3, 0, 1).reshape(9, 16, 2, 8).permute(0, 2, 1, 3).contiguous()
def joined(w):
    """w: (N outputs, C inputs), C a multiple of 16 -> (shares of 128 outputs, C/16, 2 halves, outputs, 8)"""
    N, C = w.shape; one = 128 if N > 96 else N; return w.reshape(N // one, one, C // 16, 2, 8).permute(0, 2, 3, 1, 4).contiguous()
