"""the way up as the reader does it today (the library's convolutions, shufflex, gather, apply of ten.py), level by level: how long, how many joules, how far from exact arithmetic; the same for the steps of a library of this lane.
    chain.py KIT speed [squares]      KIT: directory with ten.py and its libraries"""
import sys, os, time, ctypes, torch, torch.nn.functional as F
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
CL = torch.channels_last; LEVELS = {'24': (320, 320, 12), '48': (320, 256, 24), '96': (256, 128, 48), '192': (128, 64, 96), '384': (64, 32, 192)}                # size of the answers: channels below, channels of the answers, height below
NV = []
def nv():
    if not NV: n = ctypes.CDLL('libnvidia-ml.so.1'); n.nvmlInit_v2(); h = ctypes.c_void_p(); n.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)); NV.extend((n, h))
    return NV
def energy(): n, h = nv(); e = ctypes.c_ulonglong(); n.nvmlDeviceGetTotalEnergyConsumption(h, ctypes.byref(e)); return e.value / 1000
def mhz(): n, h = nv(); c = ctypes.c_uint(); n.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(c)); return c.value
def degrees(): n, h = nv(); c = ctypes.c_uint(); n.nvmlDeviceGetTemperature(h, 0, ctypes.byref(c)); return c.value
def meter(go, long=1., warm=.35):
    """launches in a row for `long` seconds: ms a call, watts, joules a call, clock. The card's counter of joules is read only where it moves on (every 20 to 100 ms), while launches queued beforehand keep the card at work"""
    sync = torch.cuda.synchronize; [go() for _ in range(2)]; sync(); t = time.time(); [go() for _ in range(4)]; sync(); one = max(2e-6, (time.time() - t) / 4); ahead = max(1, min(900, int(.16 / one) + 1)); m = max(1, min(400, int(.03 / one)))
    def edge():
        [go() for _ in range(ahead)]; a = energy(); t = time.time()
        while time.time() - t < .15:
            b = energy()
            if b != a: break
        return time.time(), b
    t = time.time()
    while time.time() - t < warm: [go() for _ in range(m)]; sync()
    t0, e0 = edge(); sync(); k, a = 0, time.time()
    while time.time() - a < long: [go() for _ in range(m)]; sync(); k += m
    ms = (time.time() - a) / k * 1000; [go() for _ in range(ahead)]; c = mhz(); t1, e1 = edge(); sync(); W = (e1 - e0) / (t1 - t0); return ms, W, W * ms / 1000, c
def say(name, r): return f'{name:26s} {r[0]:.4f} ms {r[2]:.4f} J {r[1]:.0f} W {r[3]:.0f} MHz'
class Chain:
    """the levels as ten.Planar.net does them"""
    def __init__(s, kit): sys.path.insert(0, kit); import ten; s.T = ten; s.o = ten.Steps(True)
    def start(s, B): s.o.start(B)
    def weights(s, w1, sh, w3, n): o = s.o; return o.cw(w1), sh.float().contiguous(), o.cw(w3), n
    def level(s, x, P, n, W, k, nb):
        """x: raw answers below (channels last) and their averages, or bent already (P None) -> raw answers and their averages"""
        o, L = s.o, s.T.L; w, b, c, _ = W; B = len(x); p = lambda t: t.data_ptr()
        if P is not None: x = o.apply(o.as2(x), P, n, 2)
        x = x.t if hasattr(x, 't') and not torch.is_tensor(x) else x
        u = F.conv2d(x, w); C = u.shape[1] // 4; y = o.new(B, C + k.shape[1], *k.shape[2:]); e = L.shufflex(o.q, o.half, B, *u.shape[2:], C, k.shape[1], p(u), p(b), p(k), p(y)); assert e == 0, e
        z, Q = o.gather(o.as2(F.conv2d(y, c, None, padding=1)), nb); return z.t, Q
    def end(s, x, P, n, h): o = s.o; x = o.apply(o.as2(x), P, n, 2); x = x if torch.is_tensor(x) else x.t; return F.conv2d(x, *h).float()
def table(o, B, G, n):                                                           # averages 0, variance 1, for timing
    t = torch.tensor([0, 0, n], dtype=torch.int64, device='cuda').expand(B, G, 3).contiguous(); return t
def speed(kit, B=8, sizes=None, long=1.):
    C = Chain(kit); o = C.o; g = torch.Generator('cuda').manual_seed(2); N = lambda *s: torch.randn(s, generator=g, device='cuda'); out = []; tot = [0, 0]
    with torch.inference_mode():
        for nm in sizes or list(LEVELS) + ['end']:
            if nm == 'end': x = N(B, 32, 384, 384).half().contiguous(memory_format=CL); T = table(o, B, 32, 384 * 384); n = (32, torch.ones(32, device='cuda'), torch.zeros(32, device='cuda'), 1e-5); h = (o.cw(N(1, 32, 1, 1)), o.low(N(1))); go = lambda: C.end(x, T.data_ptr(), n, h)
            else:
                CI, Co, h = LEVELS[nm]; x = N(B, CI, h, h).half().contiguous(memory_format=CL); k = N(B, Co, 2 * h, 2 * h).half().contiguous(memory_format=CL); bent = CI == 320; n = (CI, torch.ones(CI, device='cuda'), torch.zeros(CI, device='cuda'), 1e-5); nb = (Co, None, None, 1e-5); T = table(o, B, CI, h * h); W = C.weights(N(4 * Co, CI, 1, 1) / CI ** .5, N(Co), N(Co, 2 * Co, 3, 3) / (18 * Co) ** .5, nb)
                def go(): C.start(B); C.level(x, None if bent else T.data_ptr(), n, W, k, nb)
            r = meter(go, long); tot[0] += r[0]; tot[1] += r[2]; out.append(say(f'chain {nm} {B} squares', r)); print(out[-1], flush=True)
        out.append(f'chain together {B} squares {tot[0]:.3f} ms {tot[1]:.4f} J, {degrees()} degrees'); print(out[-1], flush=True)
    return out
if __name__ == '__main__':
    print(torch.cuda.get_device_name())
    for B in map(int, (sys.argv[3] if len(sys.argv) > 3 else '8').split(',')): speed(sys.argv[1], B, sys.argv[4].split(',') if len(sys.argv) > 4 else None)
