"""weights for the lower depth choices on Ampere cards (mid80.cu); on the processor, then .cuda()"""
import torch
from begin80 import grids
from rise80 import joined80
def deep80(w):
    """w: (3 layers, M answers, C inputs), C 48 (8 layers) or 96 (4 layers): the depth convolution, 8 or 16 answers at a time: for each 16 inputs and each layer a matrix of 8 x 16 numbers, two of them to a piece of four grids"""
    K, M, C = w.shape; w = w.cpu(); A = 8 if C == 48 else 16; v = w.reshape(3, M // A, A, C // 16, 16).permute(1, 3, 0, 2, 4).reshape(M // A, 3 * C // 16 * A, 16)          # [answers' piece][16 inputs][layer]
    if A == 8: v = torch.cat([v, torch.zeros_like(v[:, :8])], 1)
    return grids(v.contiguous())
