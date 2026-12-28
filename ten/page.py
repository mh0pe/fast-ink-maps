"""the planar nets' layers of 320 channels (page.cu): weights as it wants them, and the calls.
    L = setup(library); V = table(w)      # w: (320, 320 or 640, 3, 3), 16-bit
    x = pieces(L, q, fs, x)               # 16-bit, channels last -> as the layers pass it on; only before the first layer
    y = layer(L, q, half, fs, x, V, (groups, g, b, eps), over, r=None, rp=True, last=False)      # convolution, averages, normalise, + r, LeakyReLU .01. The convolution's own shift falls out, because every channel has its own average. rp: r lies in pieces; last: y comes channels last"""
import ctypes, torch
P_, i_ = ctypes.c_void_p, ctypes.c_int
class Page3(ctypes.Structure): _fields_ = [(k, P_) for k in 'X V R Y g b'.split()] + [('eps', ctypes.c_float), ('how', i_)]
def setup(L): L.piecesx.argtypes = [P_, i_, i_, i_, P_, P_]; L.pagex.argtypes = [P_] + [i_] * 5 + [P_, P_]; return L
def table(w):
    """-> (8 groups of 40 answers, inputs/16, 3 lines, half, 128 rows: 10 answers x 3 neighbours and 2 empty ones, four times, 8 inputs)"""
    C, I = w.shape[:2]; assert C == 320 and I in (320, 640) and w.shape[2:] == (3, 3); o = torch.zeros((8, I // 16, 3, 2, 128, 8), dtype=w.dtype, device=w.device); a = torch.arange(40, device=w.device)[:, None]; r = (a // 10 * 32 + a % 10 * 3 + torch.arange(3, device=w.device)).flatten(); o[:, :, :, :, r] = w.reshape(8, 40, I // 16, 2, 8, 3, 3).permute(0, 2, 5, 3, 1, 6, 4).reshape(8, I // 16, 3, 2, 120, 8); return o.contiguous()
def pieces(L, q, fs, x):
    B, C = x.shape[:2]; assert x.is_contiguous(memory_format=torch.channels_last) and x.shape[2:] == (fs, fs); y = torch.empty((B, C // 8, fs + 2, fs, 8), dtype=x.dtype, device=x.device); e = L.piecesx(q, fs, B, C, x.data_ptr(), y.data_ptr()); assert e == 0, e; return y
def layer(L, q, half, fs, x, V, n, over, r=None, rp=True, last=False, two=None):
    B, C = len(x), x.shape[1] * 8; G, g, b, eps = n; assert G == 320 and x.shape[1:] == (C // 8, fs + 2, fs, 8); two = fs == 12 and B % 2 == 0 and B > 18 if two is None else two
    y = torch.empty((B, 320, fs, fs), dtype=x.dtype, device=x.device, memory_format=torch.channels_last) if last else torch.empty((B, 40, fs + 2, fs, 8), dtype=x.dtype, device=x.device)
    a = Page3(X=x.data_ptr(), V=V.data_ptr(), R=None if r is None else r.data_ptr(), Y=y.data_ptr(), g=g.data_ptr(), b=b.data_ptr(), eps=eps, how=int(rp) + 2 * int(not last)); e = L.pagex(q, int(half), fs, B, C, int(two), ctypes.byref(a), over.data_ptr() if hasattr(over, 'data_ptr') else over); assert e == 0, e; return y
def blocks(st):
    """W for stage(): st is one stage as ten.Planar keeps it in s.e: [(first convolution, second, what goes past)], a convolution = (weights, shift, norm, step)"""
    assert all(o is None and c[3] == 1 for c, _, o in st[1:]); t = lambda c: (table(c[0]), c[2]); return [t(st[0][1])] + [t(c) for a, b, _ in st[1:] for c in (a, b)]
def stage(L, q, half, y, r, W, over):
    """the layers of one stage that keep the picture's size. y: what the first block's first convolution left (bent), r: what goes past the first block, both 16-bit, channels last.
    W: [(table, norm) of the first block's second convolution, then of both convolutions of every further block]. -> channels last"""
    fs = y.shape[-1]; n = len(W); assert r.is_contiguous(memory_format=torch.channels_last) and r.shape == y.shape; x = layer(L, q, half, fs, pieces(L, q, fs, y), *W[0], over, r=r, rp=False, last=n == 1)
    for k in range(1, n, 2): x = layer(L, q, half, fs, layer(L, q, half, fs, x, *W[k], over), *W[k + 1], over, r=x, last=k + 2 == n)
    return x
