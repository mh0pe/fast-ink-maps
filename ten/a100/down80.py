"""weights for the convolutions with step 2 on Ampere cards (down80.cu, layout 80)"""
import torch
PART = {(16, 32, 1): 32, (32, 48, 1): 48, (48, 64, 1): 32, (48, 96, 2): 96, (96, 256, 2): 128}          # answers a part
def shrink(w, sd, part=None):
    """w: (CO, C, 3, 3, 3). Step 1 in depth: [part][16 inputs][neighbour][layer of answers z-1, z, z+1][8 answers][half][answer][8 inputs]; step 2: [part][16 inputs][layer of the kernel][neighbour][8 answers][half][answer][8 inputs]"""
    CO, C = w.shape[:2]; N = part or PART[C, CO, sd]; v = w.reshape(CO // N, N // 8, 8, C // 16, 2, 8, 3, 9)          # part, eight, answer, run, half, input, depth, neighbour
    return (v.flip(6).permute(0, 3, 7, 6, 1, 4, 2, 5) if sd == 1 else v.permute(0, 3, 6, 7, 1, 4, 2, 5)).contiguous().flatten()
