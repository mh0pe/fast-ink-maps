"""weights for the way up on Ampere cards (rise80.cu); on the processor, then .cuda()"""
import torch
from begin80 import grids
def stat80(w):
    """w: (16, 16, 3, 3) -> for each of the 9 neighbours the four grids of 8 x 8, a word for every lane"""
    return grids(w.cpu().reshape(16, 16, 9).permute(2, 0, 1))
def joined80(w):
    """w: (N outputs, J inputs) -> shares of the outputs (all, or 128 at a time), for each 16 inputs and 16 outputs the four grids; 24 outputs are filled up with zeros to 32"""
    N, J = w.shape; w = w.cpu(); one = 128 if N > 128 else N
    if N % 16: w = torch.cat([w, torch.zeros((16 - N % 16, J), dtype=w.dtype)]); one = N = len(w)
    return grids(w.reshape(N // one, one // 16, 16, J // 16, 16).permute(0, 3, 1, 2, 4))
