"""weights for the convolutions with step 2 (down.cu), as the matrix unit wants them: 8 of the 16 inputs after the other 8, every output 8 numbers side by side"""
import torch
NEAR = [(y, x) for ys, xs in (((-2, 0, 2), (-2, 0, 2)), ((-2, 0, 2), (-1, 1)), ((-1, 1), (-2, 0, 2)), ((-1, 1), (-1, 1))) for y in ys for x in xs]     # the 25 neighbours as near5() in down.cu has them
def lens(w):
    """w: (16, 3, 5, 5), one input. 6 layers of answers x 16 channels from 8 layers at two neighbours: layer r takes layers r, r+1, r+2 of the 8 -> (13, 2, 96, 8); the 26th neighbour is none"""
    t = torch.zeros((26, 96, 8), dtype=w.dtype)
    for q, (y, x) in enumerate(NEAR):
        for r in range(6): t[q, r * 16:r * 16 + 16, r:r + 3] = w[:, :, y + 2, x + 2]
    return t.view(13, 2, 96, 8).contiguous()
def shrink(w, sd):
    """w: (CO, C, 3, 3, 3), step 2 in the plane. For every 16 inputs: sd 1: 3 CO outputs (answer layers z-1, z, z+1 for input layer z); sd 2: 2 CO outputs for the odd input layers (answers (z-1)/2, (z+1)/2), then CO for the even ones"""
    CO, C = w.shape[:2]
    if sd == 2 and CO == 256: return torch.cat([w[:, c:c + 16, k, y, x].reshape(CO, 2, 8).transpose(0, 1).flatten() for c in range(0, C, 16) for k in (1, 2, 0) for y in range(3) for x in range(3)])           # 256 answers: 8 KB a neighbour, in the order they are used
    lay = lambda ks, c: (lambda t: t.permute(2, 1, 0).reshape(9, 2, 8, -1).transpose(2, 3).contiguous())(torch.cat([w[:, c:c + 16, k].reshape(CO, 16, 9) for k in ks])); return torch.cat([lay(ks, c).flatten() for c in range(0, C, 16) for ks in (((2, 1, 0),) if sd == 1 else ((2, 0), (1,)))])
