"""weights for the planar net's changes between picture sizes (sizes.cu), as the matrix unit wants them"""
import torch
def ones(w):
    """w: (N outputs, C inputs), a 1x1 convolution -> (C/16, 2 halves, N, 8)"""
    N, C = w.shape; return w.reshape(N, C // 16, 2, 8).permute(1, 2, 0, 3).contiguous()
def pairs(w):
    """w: (N outputs, C inputs, 3, 3), a 3x3 convolution for two places side by side at once, from 3 x 4 neighbours -> (C/16, 12 neighbours, 2 halves, 2 N, 8)"""
    N, C = w.shape[:2]; v = w.new_zeros(2, N, C, 3, 4); v[0, :, :, :, :3] = w; v[1, :, :, :, 1:] = w; return v.reshape(2 * N, C // 16, 2, 8, 12).permute(1, 4, 2, 0, 3).contiguous()
