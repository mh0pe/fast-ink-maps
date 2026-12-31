"""weights of a flat 3x3 layer as flat80_80.so wants them (layout number 6): [16 inputs][neighbour][16 outputs][two groups: outputs 0,1,4,5,8,9,12,13 and 2,3,6,7,10,11,14,15][half][output][8 inputs]; a last single group of 8 outputs in its own order; inputs filled up with zeros to a multiple of 16"""
import torch
def pack6(w):
    """w: (outputs, inputs, 3, 3) or (outputs, inputs, 1, 3, 3), any type; the same type comes back"""
    CO, C = w.shape[:2]; CI = (C + 15) // 16; W = torch.zeros((CO, CI * 16, 9), dtype=w.dtype, device=w.device); W[:, :C] = w.reshape(CO, C, 9)
    order = [b * 16 + (r >> 1) * 4 + z * 2 + (r & 1) for b in range(CO // 16) for z in (0, 1) for r in range(8)] + list(range(CO // 16 * 16, CO))
    return W[torch.tensor(order, device=w.device)].view(CO // 8, 8, CI, 2, 8, 9).permute(2, 5, 0, 3, 1, 4).contiguous()
if __name__ == '__main__':                                                       # the same as in the test
    import t_join
    for CO, C in ((24, 24), (32, 32), (32, 64), (64, 64), (128, 256), (256, 256), (320, 640)): w = torch.randn(CO, C, 3, 3); assert torch.equal(pack6(w), t_join.pack(w[:, :, None], CO, 6)), (CO, C)
    print('ALL GOOD')
