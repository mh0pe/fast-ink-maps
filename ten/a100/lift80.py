"""the planar nets' way up and their end on Ampere cards (lift80.cu): weights as its steps want them, and the calls.
    L = setup(library); W = level(entry of Planar.d)      # (1x1 weights (4 C, CI, 1, 1), shift, (3x3 weights, its shift, norm, 1)) -> what up() needs, or None: no step for this level, the reader takes the general way
    S, P = up(L, q, half, x, P, n, W, k, sums, over)      # x: the level below, 16-bit: raw answers with their averages P and norm n = (groups, g, b, eps), or already bent (P = None); k: what comes across, bent; sums(B, groups): address of a cleared piece of the averages' table
    ink = end(L, q, half, S, P, n, v, shift)              # the last bend and the head, in 32 bits
S: raw answers at twice the size, as these steps pass them on: (B, H, W/16, C/8, even places and odd ones, 8 places, 8 channels); P: their averages; their norm is W['n']. The 3x3 convolution's own shift falls out, because every channel has its own average"""
import ctypes, torch
P_, i_, f_ = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
LC, CLIMB = None, ()                       # climb80.cu and the levels it does
def setup_climb(L, which=((320, 256), (256, 128), (128, 64), (64, 32))): global LC, CLIMB; LC, CLIMB = L, which; L.climbx.argtypes = [P_] + [i_] * 6 + [f_] + [P_] * 10
def setup(L): L.risex.argtypes = [P_] + [i_] * 7 + [f_] + [P_] * 11; L.lastx.argtypes = [P_] + [i_] * 5 + [f_] + [P_] * 5 + [f_, P_]; L.liftx.argtypes = [P_] + [i_] * 7 + [f_] + [P_] * 7; L.crossx.argtypes = [P_] + [i_] * 5 + [P_] * 6; return L
def grids(w):
    """(..., 16 outputs, 16 inputs) -> pieces of 512 bytes, as grid4 reads them: outputs 0-7 with inputs 0-7, with inputs 8-15, outputs 8-15 likewise"""
    s = w.shape[:-2]; return w.reshape(*s, 2, 8, 2, 8).transpose(-3, -2)
def ones(w):
    """w: (4 C, CI), a 1x1 convolution to four places each, in the order (0,0) (0,1) (1,0) (1,1) -> (4 C / 16, CI / 16, 512 bytes). A lane holds four channels of a run side by side: inputs 0 1 4 5 8 9 12 13, then 2 3 6 7 10 11 14 15"""
    O, I = w.shape; k = torch.arange(16).view(4, 2, 2).permute(1, 0, 2).reshape(-1); return grids(w.reshape(O // 16, 16, I // 16, 16)[..., k].transpose(1, 2)).contiguous()
def threes(w):
    """w: (32, 64, 3, 3) -> (2 halves of the inputs, 6 runs and columns, 3 lines (in every second column from below), 2 x 16 outputs, 512 bytes)"""
    O, I = w.shape[:2]; v = w.reshape(O // 16, 16, I // 32, 2, 16, 3, 3).permute(2, 3, 6, 5, 0, 1, 4)      # half, run, column, line, 16 outputs, output, input
    v = v.reshape(I // 32, 6, 3, O // 16, 16, 16).clone(); v[:, 1::2] = v[:, 1::2].flip(2); return grids(v).contiguous()
def lifts(w):
    """w: (4 C, CI) as above -> (4 C / 128, CI / 16, 8 x 16 outputs, 512 bytes)"""
    O, I = w.shape; return grids(w.reshape(O // 128, 8, 16, I // 16, 16).permute(0, 3, 1, 2, 4)).contiguous()
def crosses(w):
    """w: (C, 2 C, 3, 3) -> (C / 64, 2 C / 16, 3 columns, 3 lines, 4 x 16 outputs, 512 bytes)"""
    O, I = w.shape[:2]; return grids(w.reshape(O // 64, 4, 16, I // 16, 16, 3, 3).permute(0, 3, 6, 5, 1, 2, 4)).contiguous()
at = lambda t: None if t is None else t if isinstance(t, int) else t.data_ptr()
def lie(x):
    """how a picture lies, told by its shape: (B, H, W/16, C/8, 2, 8, 8) as these steps write; (B, C/16, H, W, 16) blocks of 16 channels; (B, C, H, W) channels last -> the bit for `half`, channels, height"""
    if x.dim() == 7: return 8, x.shape[3] * 8, x.shape[1]
    if x.dim() == 5: return 2, x.shape[1] * 16, x.shape[2]
    assert x.is_contiguous(memory_format=torch.channels_last); return 0, x.shape[1], x.shape[2]
def joined(w1, w3):
    """the 1x1 convolution (4 C, CI) and the 3x3 convolution over its answers (O, C, 3, 3) as one, in 64 bits -> M[a][b][dy][dx]: (O, CI): the answer at (2 y + a, 2 x + b) takes the place (y + a - 1 + dy, x + b - 1 + dx) below"""
    C = w3.shape[1]; w, v = w1.double().view(2, 2, C, -1), w3.double(); M = torch.zeros((2, 2, 2, 2, len(v), w.shape[-1]), dtype=torch.float64, device=w1.device)
    for a in (0, 1):
        for b in (0, 1):
            for j in (0, 1, 2):
                for l in (0, 1, 2): y, x = a + j - 1, b + l - 1; M[a, b, y // 2 - a + 1, x // 2 - b + 1] += v[:, :, j, l] @ w[y % 2, x % 2]
    return M
def climbs(w1, sh, w3):
    """both convolutions of a level as climb80.cu wants them -> weights (NO answers, runs of 16 inputs: first from below, then from across), what the shift adds to the answers: (NO answers, 3 lines, 3 columns: at the border the neighbours outside are missing)"""
    O, C = len(w3), w3.shape[1] // 2; CI = w1.shape[1]; assert O == C and w1.shape[0] == 4 * C; n = 64 if C % 64 == 0 else 32; og, kg = C // n, n // 16; M = joined(w1, w3[:, :C]); assert float(M.abs().max()) < 6e4
    x = grids(M.reshape(2, 2, 2, 2, og, kg, 16, CI // 16, 16).permute(4, 7, 0, 1, 5, 3, 2, 6, 8)); k = grids(w3[:, C:].reshape(og, kg, 16, C // 16, 16, 3, 3)[:, :, :, :, :, [0, 2, 1]].permute(0, 3, 6, 5, 1, 2, 4)); v = torch.stack([w3[:, :C, j, l].double() @ sh.double() for j in range(3) for l in range(3)]).view(3, 3, C)
    s = torch.stack([v[j][:, l].sum((0, 1)) for j in (slice(1, 3), slice(0, 3), slice(0, 2)) for l in (slice(1, 3), slice(0, 3), slice(0, 2))]); return torch.cat((x.flatten(1).half(), k.flatten(1).half()), 1).contiguous(), s.reshape(9, og, kg, 2, 4, 2).permute(1, 0, 2, 4, 3, 5).float().contiguous()
def level(d):
    w, sh, c = d; C, CI = len(sh), w.shape[1]; w = w.flatten(1).contiguous(); r = dict(sh=sh, n=c[2], C=C, CI=CI)
    if w.dtype != torch.float16 or c[2][0] != C: return None
    if (CI, C) in CLIMB: v = climbs(w, sh, c[0]); r.update(M=v[0], add=v[1]); return r
    if (CI, C) == (128, 64): r.update(V1=lifts(w), V3=crosses(c[0].contiguous())); return r
    if (CI, C) == (64, 32): r.update(V1=ones(w), V3=threes(c[0].contiguous())); return r
def up(L, q, half, x, P, n, W, k, sums, over):
    B = len(x); a, CI, h = lie(x); ka, C, H = lie(k); assert CI == W['CI'] and C == W['C'] and H == 2 * h; new = lambda: torch.empty((B, H, H // 16, C // 8, 2, 8, 8), dtype=x.dtype, device=x.device); S, Q = new(), sums(B, C); G, g, b, eps = n if P is not None else (1, None, None, 0.)
    if 'M' in W: assert P is not None and ka == 0; e = LC.climbx(q, int(half) | a, B, h, CI, C, G, eps, at(g), at(b), at(x), at(P), at(W['M']), at(W['add']), at(k), at(S), at(Q), at(over)); assert e == 0, e; return S, Q
    if C == 32: assert P is not None and G == CI and ka == 0; e = L.risex(q, int(half) | a, B, H, H, CI, C, C, eps, at(g), at(b), at(x), at(P), at(W['V1']), at(W['sh']), at(k), at(W['V3']), at(S), at(Q), at(over)); assert e == 0, e; return S, Q
    U = new(); e = L.liftx(q, int(half) | a, int(P is not None), B, h, CI, C, G, eps, at(g), at(b), at(x), at(P), at(W['V1']), at(W['sh']), at(U)); assert e == 0, e; e = L.crossx(q, int(half) | ka, B, H, H, C, at(U), at(k), at(W['V3']), at(S), at(Q), at(over)); assert e == 0, e; return S, Q
def end(L, q, half, x, P, n, v, shift):
    """x, P from up(), n its norm, v the head's 32 weights (32-bit floats) -> (B, 1, H, W) in 32 bits"""
    a, C, H = lie(x); assert a == 8 and C == 32 and n[0] == 32; o = torch.empty((len(x), 1, H, H), device=x.device); e = L.lastx(q, int(half), len(x), H, H, C, n[3], at(n[1]), at(n[2]), at(x), at(P), at(v), shift, at(o)); assert e == 0, e; return o
