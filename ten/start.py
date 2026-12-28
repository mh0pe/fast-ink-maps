"""weights for the planar start (start.cu), as the matrix unit wants them: neighbour by neighbour, 8 of the 16 inputs after the other 8, every output 8 numbers side by side"""
import torch
def runs(D, parts):
    """the runs of layers a step does at once, and how many layers of answers the weight table has to hold for them"""
    a, R = 0, 0
    for n in parts: b = 0 if a + n + 2 <= 16 else 8; assert a + n + 2 <= b + 16; R = max(R, a - b + n); a += n
    assert a == D; return R
def parts(D, gl=None): gl = gl or (D + 1) // 2; return [min(gl, D - k) for k in range(0, D, gl)]
def firsts2(w, R):
    """w: (16, 3, 3, 3), one input. Answer layer r (16 outputs) takes inputs r, r+1, r+2 of the 16"""
    t = torch.zeros((9, 16, R * 16), dtype=w.dtype)
    for r in range(R):
        for k in range(3): t[:, r + k, r * 16:r * 16 + 16] = w[:, k].reshape(16, 9).T
    return t.view(9, 2, 8, R * 16).transpose(2, 3).contiguous()
def seconds2(w):
    """w: (16, 16, 3, 3, 3). 48 outputs for one input layer z: answer layers z-1, z, z+1"""
    t = torch.cat([w[:, :, 2 - j].reshape(16, 16, 9) for j in range(3)]); return t.permute(2, 1, 0).reshape(9, 2, 8, 48).transpose(2, 3).contiguous()
def table(*a): return torch.cat([x.flatten() for x in a]).cuda()
def alone_table(w, D=17):
    """for the averages alone. w: (16, 3, 3, 3), 16 bits: neighbour by neighbour 128 answers (8 layers x 16 outputs) from 16 numbers side by side; with a 17th layer also its small table: 3 runs of 16 numbers, two layers of one neighbour side by side, first the nine neighbours of the even places, then those of the odd ones"""
    v = torch.zeros((9 + (3 if D > 16 else 0), 128, 16), dtype=w.dtype)
    for q in range(9):
        for l in range(8):
            for k in range(3): v[q, l * 16:l * 16 + 16, l + k] = w[:, k, q // 3, q % 3]
        if D > 16:
            for p in range(2):
                for k in range(2): e = p * 9 + q; v[9 + e // 8, p * 16:p * 16 + 16, e % 8 * 2 + k] = w[:, k, q // 3, q % 3]
    return v.view(-1, 128, 2, 8).transpose(1, 2).contiguous()
def two_table(w, w2):
    """for both convolutions, one after the other. w (16, 3, 3, 3): two tables (runs whose first input number is even or odd), each 3 lines (the neighbours up and down) x 48 answers (3 layers x 16) from 16 numbers: of 3 places side by side two pairs of layers each, then the three single ones. w2 (16, 16, 3, 3, 3): seconds2"""
    v = torch.zeros((2, 3, 48, 16), dtype=w.dtype)
    for odd in range(2):
        for dy in range(3):
            for dx in range(3):
                for j in range(5):
                    k = 4 * dx + j - odd if 0 <= j - odd < 4 else 12 + dx
                    for l in range(3):
                        if 0 <= j - l <= 2: v[odd, dy, l * 16:l * 16 + 16, k] = w[:, j - l, dy, dx]
    return torch.cat([v.view(-1, 48, 2, 8).transpose(1, 2).flatten(), seconds2(w2).flatten()])
def turn_table(a, b):
    """weights of the two convolutions with step 2 that begin the second stage, a: (64, 32, 3, 3), b: (64, 32, 2, 2): one matrix of 128 outputs; the 2x2's places are the last two of the 3x3's -> 2 x 16 channels, 9 neighbours, 2 halves of 8 channels, 128 outputs, 8 numbers"""
    W = torch.zeros((128, 32, 3, 3), dtype=a.dtype, device=a.device); W[:64] = a; W[64:, :, 1:, 1:] = b; return W.view(128, 2, 2, 8, 9).permute(1, 4, 2, 0, 3).contiguous()
def same_table(w):
    """weights of a 3x3 convolution 32 -> 32: 2 x 16 channels, 9 neighbours, 2 halves of 8 channels, 32 outputs, 8 numbers"""
    return w.reshape(32, 2, 2, 8, 9).permute(1, 4, 2, 0, 3).contiguous()
