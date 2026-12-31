"""the step-2 convolutions on the A100: ms, joules, watts, clock at 8 and 16 squares. time80.py library.so shapes [squares] [kind]"""
import sys, os, ctypes, time, torch, t_down80 as T
from down80 import *
p = T.p; N = ctypes.CDLL('libnvidia-ml.so.1'); N.nvmlInit_v2(); H_ = ctypes.c_void_p(); N.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(H_))
def energy(): e = ctypes.c_ulonglong(); assert N.nvmlDeviceGetTotalEnergyConsumption(H_, ctypes.byref(e)) == 0; return e.value / 1000
def clock(): c = ctypes.c_uint(); N.nvmlDeviceGetClockInfo(H_, 1, ctypes.byref(c)); return c.value
SH = {'16': (1, 96, 21, 16, 32, 1, 4, 8, 3), '32': (1, 48, 21, 32, 48, 1, 8, 8, 3), '48': (1, 24, 21, 48, 64, 1, 8, 8, 1), '49': (2, 96, 8, 48, 96, 2, 16, 16, 2), '96': (2, 48, 4, 96, 256, 2, 16, 16, 2)}          # pictures a square, H, D, C, CO, sd, Ga, Gb, way
def step(L, name, sq, kind=0, half=True):
    m, H, D, C, CO, sd, Ga, Gb, way = SH[name]; B = m * sq; W = H; q = torch.cuda.current_stream().cuda_stream; dt = torch.float16 if half else torch.bfloat16; g = torch.Generator('cuda').manual_seed(3); R = lambda *s: torch.randn(s, generator=g, device='cuda').to(dt)
    X = R(B * D, C // 16, 2 * H, 2 * W, 16) if way & 1 else R(B * D, 2 * H, 2 * W, C); w = (torch.randn((CO, C, 3, 3, 3)) / (27 * C) ** .5).to(dt); V = shrink(w, sd).cuda(); Y = torch.empty(B * D // sd * H * W * CO, dtype=dt, device='cuda'); T1 = torch.tensor([0, 0, 4 * H * W * D * (C // Ga)], dtype=torch.int64, device='cuda').expand(B, Ga, 3).contiguous(); Q = torch.zeros((B, Gb, 3), dtype=torch.int64, device='cuda'); over = torch.zeros(B, dtype=torch.int32, device='cuda'); one, no = torch.ones(C, device='cuda'), torch.zeros(C, device='cuda')
    def go(): e = L.downx(q, int(half), way, kind, B, H, W, D, C, CO, sd, Ga, Gb, 1e-5, p(one), p(no), p(X), p(T1), p(V), p(Y), p(Q), p(over)); assert e == 0, e
    go.keep = (X, V, Y, T1, Q, over, one, no); go.mults = B * (D // sd) * H * W * CO * C * 27 * (1 if sd == 1 else 1 - 1 / (3 * (D // sd))) - (2 * B * H * W * CO * C * 9 if sd == 1 else 0); go.bytes = X.numel() * 2 + Y.numel() * 2; return go
def short(go, n=20): [go() for _ in range(3)]; torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); [go() for _ in range(n)]; b.record(); b.synchronize(); return a.elapsed_time(b) / n
def long(go, s=.8):
    t0 = time.time(); n = 0
    while time.time() - t0 < .4: [go() for _ in range(8)]; torch.cuda.synchronize()
    e0, t0 = energy(), time.time()
    while time.time() - t0 < s: [go() for _ in range(8)]; torch.cuda.synchronize(); n += 8
    c = clock(); t = time.time() - t0; return t / n * 1000, (energy() - e0) / n, c
def table(lib, names, squares=(8, 16), kind=0, joules=True):
    L = ctypes.CDLL(os.path.abspath(lib)); T.setup.__globals__['P']; L.downx.argtypes = [T.P] + [T.i] * 12 + [T.f] + [T.P] * 8
    for n in names:
        for sq in squares:
            go = step(L, n, sq, kind); a = short(go); f = go.mults / 156e12 * 1000; m = go.bytes / 1.555e12 * 1000; r = f'{n}->{SH[n][4]} {sq:2d} squares: {a:.4f} ms (matrix units {f / a * 100:.0f}% busy, floor {f:.3f}; card memory {m / a * 100:.0f}%, floor {m:.3f})'
            if joules: b, j, c = long(go); r += f' | again and again {b:.4f} ms {j:.4f} J {j / b * 1000:.0f} W {c} MHz'
            print(r, flush=True); del go; torch.cuda.empty_cache()
if __name__ == '__main__': table(sys.argv[1], sys.argv[2].split(','), [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else (8, 16), int(sys.argv[4]) if len(sys.argv) > 4 else 0, len(sys.argv) <= 5)
