"""a step again and again for two seconds: ms, joules, clock, as the card settles (it may run into its 400 W)"""
import sys, os, ctypes, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import t80, t_join as J
N = ctypes.CDLL('libnvidia-ml.so.1'); N.nvmlInit_v2(); H = ctypes.c_void_p(); N.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(H))
def energy(): e = ctypes.c_ulonglong(); assert N.nvmlDeviceGetTotalEnergyConsumption(H, ctypes.byref(e)) == 0; return e.value / 1000
def clock(): c = ctypes.c_uint(); N.nvmlDeviceGetClockInfo(H, 1, ctypes.byref(c)); return c.value
def step(L, B, H_, W, D, C, CO, kd, Ga, Gb, act=1, add=True, half=True, lay=0x1f00):
    P, p = t80.P, t80.p; q = torch.cuda.current_stream().cuda_stream; dt = torch.float16 if half else torch.bfloat16; N_ = J.part(CO, kd); rk = L.flowx(None, 1, act, lay, B, H_, W, D, C, CO, kd, Ga, Gb, 1e-5, *[None] * 11); bl = lambda c: torch.randn((B * D, c // 16 + (c % 16 > 0), H_, W, 16), device='cuda').to(dt); X, S, Y = bl(C), bl(CO), bl(CO); w = (torch.randn((CO, C, kd, 3, 3), device='cuda') / (C * 9 * kd) ** .5).to(dt); V = J.pack(w, int(os.environ.get('PART', N_)), rk); g, b = torch.ones(C, device='cuda'), torch.zeros(C, device='cuda')
    n1 = H_ * W * D * C // Ga; T = torch.tensor([0, 0, n1], dtype=torch.int64, device='cuda').expand(B, Ga, 3).contiguous(); Q = torch.zeros((B, Gb, 3), dtype=torch.int64, device='cuda'); over = torch.zeros(B, dtype=torch.int32, device='cuda')
    def go(): e = L.flowx(q, int(half), act, lay, B, H_, W, D, C, CO, kd, Ga, Gb, 1e-5, p(g), p(b), p(X), None, p(T), p(V), p(S) if add else None, p(Y), None, p(Q), p(over)); assert e == 0, e
    go.keep = (X, S, Y, V, g, b, T, Q, over); return go
def long(go, s=1.2):
    t0 = time.time(); n = 0
    while time.time() - t0 < .7: [go() for _ in range(8)]; torch.cuda.synchronize()
    e0, t0 = energy(), time.time()
    while time.time() - t0 < s: [go() for _ in range(8)]; torch.cuda.synchronize(); n += 8
    c = clock(); t = time.time() - t0; return t / n * 1000, (energy() - e0) / n, c
if __name__ == '__main__':
    A = {'48': (16, 192, 192, 8, 48, 48, 3, 16, 16), '96': (16, 96, 96, 4, 96, 96, 3, 16, 16), '256': (16, 48, 48, 2, 256, 256, 3, 16, 16)}; s = sys.argv[1]
    for f in sys.argv[2:]:
        L = ctypes.CDLL(os.path.abspath(f)); L.flowx.argtypes = [t80.P] + [t80.i] * 12 + [t80.f] + [t80.P] * 11
        for half in ((True, False) if 'BF' in os.environ else (True,)):
            for add in (False, True): m, j, c = long(step(L, *A[s], add=add, half=half)); print(f'{f} {s} fp16 {int(half)} added {int(add)}: {m:.3f} ms  {j:.3f} J  {j / m * 1000:.0f} W  {c} MHz', flush=True)
