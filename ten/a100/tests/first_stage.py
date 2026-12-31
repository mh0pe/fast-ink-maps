"""the calls for ten.py, class Planar: the stem convolution, the first stage and the start of the second in four launches (samex, samex, samex, turnx) instead of ten.
L3 = start_103.so (start.cu); n = s.nrm(norm) = (G, g, b, eps); s.sums(B, G) = address of a zeroed (B, G, 3) table; all weights in the net's 16-bit kind"""
import ctypes, torch
AMPERE = not torch.cuda.is_available() or torch.cuda.get_device_properties(0).major == 8; DEV = 'cuda' if torch.cuda.is_available() else 'cpu'      # without a card: the stand-in of the Ampere steps
if AMPERE: from start80 import same_table, turn_table                 # start_80.so; the pictures between the four steps lie as places in eights (B, H, W/8, 4, 8, 8), which only these steps read
else: from start import same_table, turn_table                     # Blackwell (start_103.so)
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; p = lambda t: t.data_ptr()
def types(L3): L3.samex.argtypes = [P] + [i] * 7 + [f] + [P] * 7 + [i, P]; L3.turnx.argtypes = [P] + [i] * 5 + [P, P, i, f, P, P] * 2 + [P] * 4 + [i] + [P] * 2 + [i, P]
def weights(s, e):
    """for __init__; e = m.network.shared_encoder"""
    b, c = e.stages[0].blocks[0], e.stages[1].blocks[0]; one = next(q for q in c.skip if hasattr(q, 'conv')); k = lambda w: s.low(w).contiguous()
    s.vs = [same_table(k(w)).contiguous().to(DEV) for w in (e.stem.convs[0].conv.weight, b.conv1.conv.weight, b.conv2.conv.weight)]; s.vt = turn_table(k(c.conv1.conv.weight), k(one.conv.weight.float().expand(-1, -1, 2, 2) / 4)).contiguous().to(DEV)
    s.ns = [s.nrm(q.norm) for q in (e.stem.convs[0], b.conv1, b.conv2, c.conv1, one)]
def first(s, L3, x, last=(0, 1)):
    """x: what mixx wrote, (B, 32, H, W) channels last, bent. -> y = K[0], bent, channels last; the raw answers of the second stage's first convolution and of its way past with their averages. The way past still wants its norm (no bend): applyx, act 0.
    last: how each of the two lies: 1 channels last (B, 64, H/2, W/2), 0 in blocks of 16 channels (B, 4, H/2, W/2, 16) (Sheets with C = 64)"""
    B, _, H, W = x.shape; n = s.ns; blk = lambda C, h, w: torch.empty((B, C // 16, h, w, 16), device=x.device, dtype=s.dt); r, S = [blk(32, H, W) for _ in range(3)], [s.sums(B, q[0]) for q in n]
    def same(act, way, a, Pa, na, k): e = L3.samex(s.q, s.half, act, way, B, H, W, na[0] if na else 1, na[3] if na else 0., p(na[1]) if na else None, p(na[2]) if na else None, p(a), Pa, p(s.vs[k]), p(r[k]), S[k], n[k][0], p(s.over)); assert e == 0, e
    same(0, 32 if AMPERE else 2, x, None, None, 0); same(2, 48 if AMPERE else 3, r[0], S[0], n[0], 1); same(2, 48 if AMPERE else 3, r[1], S[1], n[1], 2)
    y = s.new(B, 32, H, W); y1, y2 = (s.new(B, 64, H // 2, W // 2) if l else blk(64, H // 2, W // 2) for l in last); e = L3.turnx(s.q, s.half, (80 if AMPERE else 1) + 8 * last[0] + 4 * last[1], B, H, W, p(r[2]), S[2], n[2][0], n[2][3], p(n[2][1]), p(n[2][2]), p(r[0]), S[0], n[0][0], n[0][3], p(n[0][1]), p(n[0][2]), p(s.vt), p(y), p(y1), S[3], n[3][0], p(y2), S[4], n[4][0], p(s.over)); assert e == 0, e
    return y, (y1, S[3], n[3]), (y2, S[4], n[4])
