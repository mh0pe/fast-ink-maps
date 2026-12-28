"""weights for deepx (deep.cu)"""
import torch
def deep_weights(w):
    """weights (CO, C, 3, 3, 3) of a 3x3x3 layer as deepx wants them: [part][16 inputs][neighbour][layer step][half][output][8]; parts of 128 outputs for 256 channels, one part for 96"""
    CO, C = w.shape[:2]; N = 128 if CO == 256 else CO
    return w.reshape(CO // N, N, C // 16, 2, 8, 3, 9).permute(0, 2, 6, 5, 3, 1, 4).contiguous()
