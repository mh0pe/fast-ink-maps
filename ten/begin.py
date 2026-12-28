"""weights as the matrix unit of a Blackwell card wants them (begin.cu)"""
import torch
def pieces(w):
    """w: (outputs O, inputs C) -> (C/16, 2, O, 8): for every 16 inputs one matrix, its two halves one after the other"""
    O, C = w.shape; return w.reshape(O, C // 16, 2, 8).permute(1, 2, 0, 3).contiguous()
def firstz(w):
    """w: (16 outputs, 3 layers, 3, 3), one input: the first convolution for 8 layers of answers at once from 16 numbers side by side: (9 neighbours, 2 halves, 8 layers x 16 outputs, 8)"""
    v = torch.zeros((9, 128, 16), dtype=w.dtype, device=w.device)
    for q in range(9):
        for l in range(8):
            for k in range(3): v[q, l * 16:l * 16 + 16, l + k] = w[:, k, q // 3, q % 3]
    return v.view(9, 128, 2, 8).permute(0, 2, 1, 3).contiguous()
def deepz(w):
    """w: (3 layers k, 16 outputs, 16 inputs): the depth convolution as 48 outputs of one input layer z: answer layers z-1 (k=2), z (k=1), z+1 (k=0), zeros before and behind -> (2 halves, 144, 8)"""
    v = torch.zeros((144, 16), dtype=w.dtype, device=w.device); v[48:96] = torch.cat([w[2], w[1], w[0]]); return v.reshape(144, 2, 8).permute(1, 0, 2).contiguous()
def downz(w):
    """w: (48 outputs, 16 inputs, 3, 3, 3), step 2 every way: (9 neighbours, 2 halves, 3 x 48 outputs, 8): layer k=1 for even input layers, then k=2 (answer (z-1)/2) and k=0 (answer (z+1)/2) for odd ones"""
    v = torch.cat([w[:, :, k] for k in (1, 2, 0)]).reshape(144, 16, 9); return v.permute(2, 1, 0).reshape(9, 2, 8, 144).permute(0, 1, 3, 2).contiguous()
def headz(h):
    """h: (4 heads, 16 inputs) -> (2 halves, 12 outputs, 8): the heads, zeros, the heads again. 8 outputs from the start: this layer's in the first four columns; from output 4: in the last four"""
    v = torch.zeros((12, 16), dtype=h.dtype, device=h.device); v[:4] = v[8:] = h; return v.reshape(12, 2, 8).permute(1, 0, 2).contiguous()
def deepm(w):
    """w: (3 layers k, M outputs, C inputs), C 48 (8 layers) or 96 (4 layers): the depth convolution as answers around one input layer, zeros outside: (C/16, 2 halves, (2a+1) M columns, 8), a answers a window"""
    K, M, C = w.shape; a = 96 // C; v = torch.zeros(((2 * a + 1) * M, C), dtype=w.dtype, device=w.device); v[(a - 1) * M:(a + 2) * M] = torch.cat([w[2], w[1], w[0]]); return v.reshape(-1, C // 16, 2, 8).permute(1, 2, 0, 3).contiguous()
def headm(h):
    """h: (4 heads, M inputs) -> (M/16 rounded up, 2 halves, 12 outputs, 8), as headz, zeros where nothing is"""
    M = h.shape[1]; K = (M + 15) // 16; v = torch.zeros((12, K * 16), dtype=h.dtype, device=h.device); v[:4, :M] = v[8:, :M] = h; return v.reshape(12, K, 2, 8).permute(1, 2, 0, 3).contiguous()
