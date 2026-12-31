"""weights of the first convolution of the focus nets for Ampere cards (stem80.cu), layout 80"""
import torch
TAP = [*range(16), *range(16, 24), *range(17, 25)]                              # the neighbour (5 lines of 5) at each of the 32 inputs of the two matrix instructions; 17 to 23 come twice and count once
def lens(w):
    """w: (16, 3, 5, 5), one input, 16-bit -> [layer of the kernel][16 neighbours][8 answers][answer][16 neighbours]"""
    t = torch.zeros((3, 32, 16), dtype=w.dtype); f = w.reshape(16, 3, 25).permute(1, 2, 0)
    for k, n in enumerate(TAP):
        if k < 24 or n == 24: t[:, k] = f[:, n]
    return t.reshape(3, 2, 16, 2, 8).permute(0, 1, 3, 4, 2).contiguous()
