"""weights for the planar start on Ampere cards (start80.cu)"""
import torch
def grids(v):
    """v: (..., 16 outputs, 16 inputs) -> as the steps read them, four grids of 8 x 8: outputs 0..7 with inputs 0..7, the same outputs with inputs 8..15, then outputs 8..15"""
    s = v.shape[:-2]; return v.reshape(*s, 2, 8, 2, 8).transpose(-3, -2).contiguous()
def firsts(w):
    """w: (16, 3, 3, 3), one input. For even and odd layers two matrices of 16 numbers x 16 outputs: pairs 0..8 are the nine neighbours' whole words, 9..13 the half words of two neighbours each"""
    v = torch.zeros((2, 32, 16), dtype=w.dtype); f = w.reshape(16, 3, 9).cpu()
    for odd in range(2):
        for q in range(9):
            for u in range(2): v[odd, 2 * q + u] = f[:, u + odd, q]
            v[odd, 18 + q] = f[:, 0 if odd else 2, q]
    return grids(v.view(2, 2, 16, 16).transpose(2, 3))
def seconds(w):
    """w: (16, 16, 3, 3, 3). For every neighbour the weights from one layer of input z to the answers z-1, z, z+1"""
    f = w.reshape(16, 16, 3, 9).cpu(); return grids(torch.stack([torch.stack([f[:, :, 2 - k, d] for k in range(3)]) for d in range(9)]))
def alone_table(w, D=17): return firsts(w)
def two_table(w, w2): return torch.cat([seconds(w2).flatten(), firsts(w).flatten()])
def same_table(w):
    """w: (32, 32, 3, 3) -> 2 x 16 inputs, 9 neighbours, 32 outputs in two pairs of eights"""
    return grids(w.reshape(32, 2, 16, 9).permute(1, 3, 0, 2).reshape(2, 9, 2, 16, 16))
def turn_table(a, b):
    """the two convolutions with step 2 that begin the second stage, a: (64, 32, 3, 3), b: (64, 32, 2, 2): 16 outputs after the other, 2 x 16 inputs, neighbours"""
    f = lambda w: grids(w.reshape(4, 16, 2, 16, -1).permute(0, 2, 4, 1, 3)).flatten().cpu(); return torch.cat([f(a), f(b)])
