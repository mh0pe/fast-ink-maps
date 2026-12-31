"""the flat 3x3 step for the A100 (flat80.cu) against 64-bit arithmetic, with planted mistakes; its times beside today's three steps: python t_flat80.py lib.so right|quick|speed|again|joules channels[,channels] [squares]"""
import sys, os, ctypes, time, subprocess, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import t_join as J; J.call = 'flowx'
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; p = lambda t: None if t is None else t.data_ptr()
# half, act, B, H, W, D, C, CO, kd, groups before, behind, what goes past, added, unbent, planted mistake
CASES = {24: [(1, 1, 384, 384, 24, 24, 12, 12, 0, 0, 0), (1, 1, 384, 384, 24, 24, 3, 3, 0, 1, 0)], 32: [(2, 1, 384, 384, 32, 32, 32, 32, 0, 0, 0), (2, 1, 384, 384, 32, 32, 32, 32, 1, 0, 0), (0, 1, 384, 384, 32, 32, 1, 32, 0, 0, 1), (0, 1, 384, 384, 64, 32, 1, 32, 0, 0, 1)],
    48: [(1, 2, 192, 192, 48, 48, 16, 16, 0, 0, 0), (1, 1, 192, 192, 48, 48, 16, 16, 0, 1, 0)], 64: [(2, 2, 192, 192, 64, 64, 64, 64, 0, 0, 0), (2, 1, 192, 192, 64, 64, 64, 64, 1, 0, 0), (0, 1, 192, 192, 128, 64, 1, 64, 0, 0, 1)],
    96: [(1, 2, 96, 96, 96, 96, 16, 16, 0, 0, 0), (1, 1, 96, 96, 96, 96, 16, 16, 0, 1, 0)], 128: [(2, 2, 96, 96, 128, 128, 128, 128, 0, 0, 0), (2, 1, 96, 96, 128, 128, 128, 128, 1, 0, 0), (0, 1, 96, 96, 256, 128, 1, 128, 0, 0, 1)],
    256: [(1, 2, 48, 48, 256, 256, 16, 16, 0, 0, 0), (1, 1, 48, 48, 256, 256, 16, 16, 0, 1, 0), (2, 2, 48, 48, 256, 256, 256, 256, 0, 0, 0), (2, 1, 48, 48, 256, 256, 256, 256, 1, 0, 0), (0, 1, 48, 48, 512, 256, 1, 256, 0, 0, 1)], 320: [(2, 2, 24, 24, 320, 320, 320, 320, 0, 0, 0), (2, 1, 24, 24, 320, 320, 320, 320, 1, 0, 0), (0, 1, 24, 24, 640, 320, 1, 320, 0, 0, 1)], 12: [(2, 3, 12, 12, 320, 320, 320, 320, 0, 0, 0), (2, 1, 12, 12, 320, 320, 320, 320, 1, 0, 0)]}
def odd(L, ch, dev='cuda', ways=((0, 0),)):
    """no number, endless and too large numbers are counted for their own square, and only there; the other squares keep their bytes; 20000 is still right"""
    from t_pool import sums
    q = torch.cuda.current_stream().cuda_stream if dev == 'cuda' else None; z_ = (lambda n: n) if dev == 'cuda' else SMALL.get; r = torch.Generator().manual_seed(5); rn = lambda *s: torch.randn(s, generator=r); L.flowx.argtypes = [P] + [i] * 12 + [f] + [P] * 11; n = bad = 0
    for act, _, H, W, C, CO, Ga, Gb, R, S, plain in CASES[ch]:
        H, W = z_(H), z_(W); nb = C // 16 + (C % 16 > 0); bl = lambda c: torch.zeros((3, c // 16 + (c % 16 > 0), H, W, 16), dtype=torch.float16); at_ = lambda t, z, y, x, c: t.__setitem__((z, c // 16, y, x, c % 16), 0)
        rk = L.flowx(None, 1, act, 0x1f00, 3, H, W, 1, C, CO, 1, Ga, Gb, 1e-5, None, None, None, 1 if R else None, None, None, 1 if S else None, None, None, None, None)
        if rk < 0: continue
        V = J.pack((rn(CO, C, 1, 3, 3) / (C * 9) ** .5).half(), CO, rk).to(dev); X0 = (rn(3, H, W, C) * .5).half(); T = None if plain else sums(X0.float().view(3, -1, C), Ga).to(dev); S0 = (rn(3, H, W, CO) * .5).half() if S else None; R0 = (rn(3, H, W, C) * .5).half() if R else None; g, b = torch.ones(C, device=dev), torch.zeros(C, device=dev)
        def go(x, s, o):
            D = lambda t: None if t is None else J.blocks(t[:, None]).contiguous().to(dev); Y = torch.zeros((3, (CO + 15) // 16, H, W, 16), dtype=torch.float16, device=dev); U = torch.zeros((3, nb, H, W, 16), dtype=torch.float16, device=dev) if R else None; Q = torch.zeros((3, Gb, 3), dtype=torch.int64, device=dev); over = torch.zeros(3, dtype=torch.int32, device=dev); K_ = D(x), D(o), D(s)
            e = L.flowx(q, 1, act, 0x1f00, 3, H, W, 1, C, CO, 1, Ga, Gb, 1e-5, p(g), p(b), p(K_[0]), p(K_[1]), p(T), p(V), p(K_[2]), p(Y), p(U), p(Q), p(over)); assert e == 0, e
            if dev == 'cuda': torch.cuda.synchronize()
            return Y.cpu(), J.one_way(Q.cpu()), over.cpu()
        Y0, Q0, o0 = go(X0, S0, R0); assert int(o0.sum()) == 0
        for what, v, where in (('none', float('nan'), 'X'), ('endless', float('inf'), 'X'), ('-endless', float('-inf'), 'X'), ('none', float('nan'), 'S'), ('endless', float('inf'), 'S'), ('40000', 40000., 'S'), ('-40000', -40000., 'S'), ('20000', 20000., 'S'), ('none', float('nan'), 'R'), ('endless', float('inf'), 'R')):
            if where == 'S' and not S or where == 'R' and not R: continue
            for z in (range(3) if dev == 'cpu' else (n % 3,)):
                if dev == 'cpu': L.emu_ways(*ways[n % len(ways)]); L.set_units((5, 3, 7, 108)[n % 4])
                x, s, o = X0.clone(), None if S0 is None else S0.clone(), None if R0 is None else R0.clone(); t = {'X': x, 'S': s, 'R': o}[where]; t[(z,) + tuple(int(rn(1).abs() * 1000) % k for k in t.shape[1:])] = v; Y, Q, ov = go(x, s, o); hit = what != '20000'; keep = [k for k in range(3) if k != z]; n += 1
                if [k > 0 for k in ov.tolist()] != [hit and k == z for k in range(3)] or not torch.equal(Y[keep], Y0[keep]) or not torch.equal(Q[keep], Q0[keep]): bad += 1; print('BAD', ch, act, R, S, what, where, z, ov.tolist())
    J.bad += bad; print(f'ok  {ch}: {n} cases of odd numbers counted for their own square, the others unchanged' if not bad else f'BAD {bad} of {n} odd cases', flush=True)
SMALL = {384: 64, 192: 64, 96: 32, 48: 32, 24: 24, 12: 12}                         # sizes on the stand-in
def right(L, ch, quick=False, dev='cuda', ways=((0, 0),), only=None):
    q = torch.cuda.current_stream().cuda_stream if dev == 'cuda' else None; z = (lambda n: n) if dev == 'cuda' else SMALL.get; n = 0
    for k, (act, B, H, W, C, CO, Ga, Gb, R, S, plain) in enumerate(CASES[ch]):
        if only is not None and k not in only: continue
        for w, lay in enumerate((0x1f00, 0, 0x0f00, 0x1000) if not quick else ((0x1f00, 0, 0x0f00, 0x1000)[k % 4],)):
            if dev == 'cpu': L.emu_ways(*ways[n % len(ways)]); L.set_units((5, 3, 7, 108)[n % 4]); n += 1
            J.one(L, True, act, B, z(H), z(W), 1, C, CO, 1, Ga, Gb, bool(R), bool(S), bool(plain), seed=k + w, dev=dev, q=q, wrong=0, way=lay, turn=True)
        if not k: J.one(L, True, act, B, z(H), z(W), 1, C, CO, 1, Ga, Gb, bool(R), bool(S), bool(plain), seed=9, dev=dev, q=q, wrong=1, way=0x1f00)
class Set:
    def __init__(s, L, B, H, W, C, CO, act, R, S, plain, lay=0x1f00):
        dt = torch.float16; bl = lambda c: torch.randn((B, c // 16 + (c % 16 > 0), H, W, 16), device='cuda').to(dt); s.L, s.X, s.S, s.Y, s.R, s.U = L, bl(C), bl(CO) if S else None, bl(CO), bl(C) if R else None, bl(C) if R else None
        w = (torch.randn((CO, C, 1, 3, 3), device='cuda') / (C * 9) ** .5).to(dt); s.V = J.pack(w, CO, 6); s.g, s.b = torch.ones(C, device='cuda'), torch.zeros(C, device='cuda'); Ga, Gb = (12, 12) if act == 1 and C == 24 else (16, 16) if act == 1 else (C, CO); n1 = H * W * C // Ga
        s.T = None if plain else torch.tensor([0, 0, n1], dtype=torch.int64, device='cuda').expand(B, Ga, 3).contiguous(); s.Q = torch.zeros((B, Gb, 3), dtype=torch.int64, device='cuda'); s.over = torch.zeros(B, dtype=torch.int32, device='cuda'); s.a = (act, lay, B, H, W, 1, C, CO, 1, Ga, Gb, 1e-5); L.flowx.argtypes = [P] + [i] * 12 + [f] + [P] * 11
    def __call__(s): e = s.L.flowx(torch.cuda.current_stream().cuda_stream, 1, *s.a, p(s.g), p(s.b), p(s.X), p(s.R), p(s.T), p(s.V), p(s.S), p(s.Y), p(s.U), p(s.Q), p(s.over)); assert e == 0, e
N = None
def meter():
    global N, H
    if N is None: N = ctypes.CDLL('libnvidia-ml.so.1'); N.nvmlInit_v2(); H = ctypes.c_void_p(); N.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(H))
    e = ctypes.c_ulonglong(); assert N.nvmlDeviceGetTotalEnergyConsumption(H, ctypes.byref(e)) == 0; c = ctypes.c_uint(); N.nvmlDeviceGetClockInfo(H, 1, ctypes.byref(c)); return e.value / 1000, c.value
def joule(go, each, sec=.8, warm=.35):                                                    # again and again: ms, joules, watts, MHz
    k = max(4, int(5e-3 / each)); t0 = time.time()
    while time.time() - t0 < warm: [go() for _ in range(k)]; torch.cuda.synchronize()
    e0, _ = meter(); e1 = e0
    while e1 == e0: [go() for _ in range(k)]; torch.cuda.synchronize(); e1, _ = meter()                       # from one step of the meter to another
    e0, t0, n = e1, time.time(), 0
    while time.time() - t0 < sec: [go() for _ in range(k)]; torch.cuda.synchronize(); n += k
    e1, _ = meter(); e2 = e1
    while e2 == e1: [go() for _ in range(k)]; torch.cuda.synchronize(); n += k; e2, c = meter()
    t = time.time() - t0; return t / n * 1000, (e2 - e0) / n, (e2 - e0) / t, c
def ms(go, n=8, warm=4):
    for _ in range(warm): go()
    torch.cuda.synchronize(); a, z = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); [go() for _ in range(n)]; z.record(); z.synchronize(); return a.elapsed_time(z) / n
# grid, pictures a square, and what the three steps take today for 8 squares (V3, trace0.txt): plain, with what goes past / with an addition
SP = {24: (384, 2), 32: (384, 1), 48: (192, 2), 64: (192, 1), 96: (96, 2), 128: (96, 1), 256: (48, 1), 320: (24, 1), 12: (12, 1)}; NOW = {'32': .4137, '32 past': .4696, '64': .230, '64 past': .2636, '128': .1540, '128 past': .1758, '256': .1320, '256 past': .1420, '320': .1050, '320 past': .1060, '12': .0360, '12 past': .0365}
def speed(L, ch, sq=8, again=False):
    HW, m = SP[ch]; CO = 320 if ch == 12 else ch
    V = ([(1, 0, 0, 0, 'SiLU'), (1, 0, 1, 0, 'SiLU, added')] if ch in (24, 48, 96, 256) else []) + ([(2, 0, 0, 0, ''), (2, 1, 0, 0, 'past')] if ch not in (24, 48, 96) else []) + ([(0, 0, 0, 1, 'unbent')] if ch == 32 else [])
    for act, R, S, plain, nm in V:
        B = sq * (2 if act == 1 else 1); s = Set(L, B, HW, HW, CO, CO, act, R, S, plain); full = B * HW * HW * 9 * CO * CO / (108 * 1024 * 1410e6) * 1000; mem = B * HW * HW * 2 * CO * (2 + S + 2 * R) / 1.555e12 * 1000; t = min(ms(s) for _ in range(3)); k = f'{ch} {nm}'.strip(); o = f'{ch} channels {nm or "LeakyReLU"}, {B}x{HW}x{HW}: {t:.4f} ms; matrix alone {full:.4f} ({100 * full / t:.0f}%), memory alone {mem:.4f} ({100 * mem / t:.0f}%)' + (f'; now {NOW[k] * sq / 8:.3f}' if k in NOW else '')
        if again: a_, j, w, c = joule(s, t / 1000); o += f' | again and again {a_:.4f} ms, {j * 1000:.1f} mJ, {w:.0f} W, {c} MHz'
        print(o, flush=True); assert int(s.over.sum()) == 0
def lib(ch, sq=8):                                                              # the library's convolution alone, for comparison
    HW, m = SP[ch]; CO = 320 if ch == 12 else ch; B = sq * m; X = torch.randn((B, CO, HW, HW), device='cuda').half(); w = (torch.randn((CO, CO, 3, 3), device='cuda') / (CO * 9) ** .5).half(); go = lambda: torch.nn.functional.conv2d(X, w, padding=1)
    t = min(ms(go) for _ in range(3)); a_, j, W, c = joule(go, t / 1000); print(f"{ch} channels, the library's convolution alone, {B}x{HW}x{HW}: {t:.4f} ms | again and again {a_:.4f} ms, {j * 1000:.1f} mJ, {W:.0f} W, {c} MHz", flush=True)
if __name__ == '__main__':
    L = ctypes.CDLL(os.path.abspath(sys.argv[1])); what = sys.argv[2]
    for ch in map(int, sys.argv[3].split(',')):
        if what in ('right', 'quick'): right(L, ch, what == 'quick')
        elif what == 'emu': right(L, ch, len(sys.argv) > 4 and sys.argv[4] == 'quick', 'cpu', ((0, 0), (0, 1), (0, 11), (0, 23), (0, 117), (0, 131), (0, 45)))
        elif what == 'odd': odd(L, ch)
        elif what == 'emuodd': odd(L, ch, 'cpu', ((0, 0), (0, 1), (0, 11), (0, 23), (0, 117)))
        elif what == 'lib': lib(ch, int(sys.argv[4]) if len(sys.argv) > 4 else 8)
        else: speed(L, ch, int(sys.argv[4]) if len(sys.argv) > 4 else 8, what == 'again')
    if what in ('right', 'quick', 'emu', 'odd', 'emuodd'): print('ALL GOOD' if not J.bad else f'{J.bad} BAD')
