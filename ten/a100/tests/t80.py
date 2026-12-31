"""the A100's fused step for wide layers against 64-bit arithmetic, then its time beside today's way (the library's convolution between two of our own steps)"""
import sys, os, ctypes, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import t_join as J; J.call = 'flowx'
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; p = lambda t: None if t is None else t.data_ptr()
def right(L, CO, kd, n=6):
    q = torch.cuda.current_stream().cuda_stream
    for k, a in enumerate(J.J):
        if a[7] != CO or a[8] != kd or (len(a) > 11 and a[11]): continue
        for half in (True, False) if a[1] == 1 else (True,):
            for w, lay in enumerate((0x1f00, 0, 0x0f00, 0x1000)):
                J.one(L, half, *a[1:], *([False] * (14 - len(a)) if len(a) < 14 else []), seed=k + w, dev='cuda', q=q, wrong=0, way=lay, turn=True) if len(a) <= 14 else None
def speed(L, B, H, W, D, C, CO, kd, Ga, Gb, act=1, add=True, half=True, lay=0x1f00, n=8):
    q = torch.cuda.current_stream().cuda_stream; dt = torch.float16 if half else torch.bfloat16; N = J.part(CO, kd); bl = lambda c: torch.randn((B * D, c // 16 + (c % 16 > 0), H, W, 16), device='cuda').to(dt); X, S, Y = bl(C), bl(CO), bl(CO); w = (torch.randn((CO, C, kd, 3, 3), device='cuda') / (C * 9 * kd) ** .5).to(dt); V = J.pack(w, N, L.flowx(None, int(half), act, lay, B, H, W, D, C, CO, kd, Ga, Gb, 1e-5, *[None] * 11)); g, b = torch.ones(C, device='cuda'), torch.zeros(C, device='cuda')
    n1 = H * W * D * C // Ga; T = torch.tensor([0, 0, n1], dtype=torch.int64, device='cuda').expand(B, Ga, 3).contiguous(); Q = torch.zeros((B, Gb, 3), dtype=torch.int64, device='cuda'); over = torch.zeros(B, dtype=torch.int32, device='cuda')
    def go(): e = L.flowx(q, int(half), act, lay, B, H, W, D, C, CO, kd, Ga, Gb, 1e-5, p(g), p(b), p(X), None, p(T), p(V), p(S) if add else None, p(Y), None, p(Q), p(over)); assert e == 0, e
    t0 = time.time()
    while time.time() - t0 < .4: go(); torch.cuda.synchronize()
    torch.cuda.synchronize(); a, z = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); [go() for _ in range(n)]; z.record(); z.synchronize(); t = a.elapsed_time(z) / n; full = B * H * W * 9 * C * CO * (3 * D - 2 if kd == 3 else D) / (108 * 1024 * 1410e6) * 1000
    print(f'{CO} channels, {B}x{D}x{H}x{W}, added {int(add)}: {t:.3f} ms, {100 * full / t:.0f}% of the matrix units at full clock; {(B * D * H * W * 2 * (C + CO * (1 + add))) / t / 1e9:.2f} TB/s', flush=True); return t
def clock():
    import subprocess; return subprocess.run('nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
if __name__ == '__main__':
    L = ctypes.CDLL(os.path.abspath(sys.argv[1])); what = sys.argv[2]
    A = {'48': ((48, 3), [(16, 192, 192, 8, 48, 48, 3, 16, 16)]), '96': ((96, 3), [(16, 96, 96, 4, 96, 96, 3, 16, 16)]), '256': ((256, 3), [(16, 48, 48, 2, 256, 256, 3, 16, 16)])}
    if what in A:
        (CO, kd), sp = A[what]; L.flowx.argtypes = [P] + [i] * 12 + [f] + [P] * 11
        if 'quick' not in sys.argv: right(L, CO, kd)
        for s in sp: [speed(L, *s, add=a) for a in (False, True)]
        print(clock())
    print('ALL GOOD' if not J.bad else f'{J.bad} BAD')
