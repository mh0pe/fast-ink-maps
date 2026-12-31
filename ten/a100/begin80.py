"""weights for the volumetric start on Ampere cards (begin80.cu); on the processor, then .cuda()"""
import torch
def grids(v):
    """v: (..., 16 k outputs, 16 inputs) -> as the steps read them: for every 16 outputs four grids of 8 x 8, outputs 0..7 with inputs 0..7, the same outputs with inputs 8..15, then outputs 8..15"""
    s = v.shape[:-2]; return v.reshape(*s, v.shape[-2] // 8, 8, 2, 8).transpose(-3, -2).contiguous()
def first80(w):
    """w: (16 outputs, 3 layers, 3, 3), one input. For even and odd layers two matrices of 16 numbers x 16 outputs. Word k of the 16 pairs a row holds: 0..7 the neighbours' pairs, 8..10 the thirds of neighbours 0..2, 11 those of 3 and 7, 12, 13 of 4 and 5, 14 of 6 and 8, 15 the pair of neighbour 8"""
    f = w.reshape(16, 3, 9).cpu(); v = torch.zeros((2, 32, 16), dtype=f.dtype)
    for odd in (0, 1):
        for k, q in [(q, q) for q in range(8)] + [(15, 8)]: v[odd, 2 * k], v[odd, 2 * k + 1] = f[:, odd, q], f[:, odd + 1, q]
        third = f[:, 0 if odd else 2]
        for k, q in ((8, 0), (9, 1), (10, 2), (12, 4), (13, 5)): v[odd, 2 * k + odd] = third[:, q]
        for k, a, b in ((11, 3, 7), (14, 6, 8)): v[odd, 2 * k], v[odd, 2 * k + 1] = third[:, a], third[:, b]
    return grids(v.view(2, 2, 16, 16).transpose(2, 3))
def fall80(w1, w3, w2):
    """w1: (16, 3, 3, 3) the first convolution; w3: (3 layers, 16 outputs, 16 inputs) the depth convolution; w2: (48, 16, 3, 3, 3) the step down"""
    return torch.cat([grids(w2.reshape(48, 16, 27).permute(2, 0, 1).cpu()).flatten(), first80(w1).flatten(), grids(w3.cpu()).flatten()])
def pick80(w1, w3, heads, pr):
    """for the depth choice: w1, w3 as above, heads: (4, 16), pr: (16, 32), the 1x1 convolution (weighted sums before largest values). A word for every lane: (72, 32); behind the first convolution 32-bit floats, and at the end the depth convolution once more in 16 bits"""
    f = lambda t: t.float().contiguous().view(torch.int32).reshape(-1, 32); w16 = w3.cpu(); w3, h, q = w3.cpu().float(), heads.cpu().float()[[0, 2, 0, 2, 1, 3, 1, 3]], pr.cpu().float()
    return torch.cat([first80(w1).contiguous().view(torch.int32).reshape(16, 32), f(w3.view(3, 2, 8, 2, 4, 2).permute(0, 3, 1, 5, 2, 4)), f(h.view(8, 2, 4, 2).permute(1, 3, 0, 2)), f(q.view(2, 8, 4, 4, 2).permute(2, 0, 4, 1, 3)), grids(w16).view(torch.int32).reshape(-1, 32)])
