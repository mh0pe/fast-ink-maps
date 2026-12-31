"""the planar start on the A100: right (against 64-bit arithmetic), then how fast. t80.py library.so right|speed [what] [squares]"""
import sys, os, ctypes, time, subprocess, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import t_start as T; from start80 import *
p = T.p; H = W = 384
def clock(): return subprocess.run('nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
def ms(go, n=6, warm=.35):
    t = time.time(); c = ''
    while time.time() - t < warm: [go() for _ in range(4)]; torch.cuda.synchronize()
    P_ = subprocess.Popen('sleep .06; nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader', shell=True, stdout=subprocess.PIPE, text=True); a, z = torch.cuda.Event(True), torch.cuda.Event(True); k = 0; t = time.time(); a.record()
    while time.time() - t < .3 or P_.poll() is None: [go() for _ in range(n)]; k += n; torch.cuda.synchronize()
    z.record(); z.synchronize(); return a.elapsed_time(z) / k, P_.stdout.read().strip()
def args(B, half=True):
    dt = torch.float16 if half else torch.bfloat16; g = torch.Generator('cuda').manual_seed(1); R = lambda *s: torch.randn(s, generator=g, device='cuda'); tb = lambda n, G: torch.tensor([0, 0, n], dtype=torch.int64, device='cuda').expand(B, G, 3).contiguous(); return dt, R, tb
def speeds(L, B, what):
    T.setup(L); q = torch.cuda.current_stream().cuda_stream; dt, R, tb = args(B); over = torch.zeros(B, dtype=torch.int32, device='cuda'); r = {}
    X = torch.zeros((B, H, W, 24), device='cuda', dtype=dt); X[..., 1:18] = R(B, H, W, 17).to(dt); w, w2 = (R(16, 3, 3, 3) / 27 ** .5).to(dt), (R(16, 16, 3, 3, 3) / 432 ** .5).to(dt); Va, V = alone_table(w).cuda(), two_table(w, w2).cuda(); one, no = torch.ones(32, device='cuda'), torch.zeros(32, device='cuda'); n17 = H * W * 17; Q = [torch.zeros((B, 64, 3), dtype=torch.int64, device='cuda') for _ in range(3)]
    def run(n, f):
        def go(): e = f(); assert e == 0, (n, e)
        t, c = ms(go); r[n] = round(t, 4); print(f'{n:10s} {B} squares {t:.4f} ms | {c}', flush=True)
    if 'alone' in what: run('alonex', lambda: L.alonex(q, 1, B, H, W, 17, 16, p(X), p(Va), p(Q[0]), p(over)))
    if 'two' in what or 'mix' in what:
        Y = torch.empty((B * 17, 1, H, W, 16), dtype=dt, device='cuda'); T1 = tb(n17, 16)
        if 'two' in what: run('twox', lambda: L.twox(q, 1, 2, B, H, W, 17, 16, 16, 1e-5, p(one), p(no), p(X), p(T1), p(V), p(Y), p(Q[1]), p(over)))
        if 'mix' in what: Y.copy_(R(1, 1, H, W, 16).to(dt).expand_as(Y)); Z = torch.empty((B, H, W, 32), dtype=dt, device='cuda'); wm = R(16); run('mixx', lambda: L.mixx(q, 1, 0, B, H * W, 16, p(Y), p(T1), 1e-5, p(one), p(no), p(wm), .1, p(Z)))
        del Y
    if 'same' in what:
        x = R(B, 2, H, W, 16).to(dt); y = torch.empty_like(x); v = same_table((R(32, 32, 3, 3) / 288 ** .5).to(dt)).cuda(); T1 = tb(H * W, 32)
        run('samex', lambda: L.samex(q, 1, 2, 3, B, H, W, 32, 1e-5, p(one), p(no), p(x), p(T1), p(v), p(y), p(Q[0]), 32, p(over))); run('samex as it is', lambda: L.samex(q, 1, 0, 2, B, H, W, 32, 1e-5, p(one), p(no), p(x), p(T1), p(v), p(y), p(Q[0]), 32, p(over)))
    if 'turn' in what:
        x, z = R(B, 2, H, W, 16).to(dt), R(B, 2, H, W, 16).to(dt); y = torch.empty((B, H, W, 32), dtype=dt, device='cuda'); y1, y2 = (torch.empty((B, 4, H // 2, W // 2, 16), dtype=dt, device='cuda') for _ in (0, 1)); v = turn_table((R(64, 32, 3, 3) / 288 ** .5).to(dt), (R(64, 32, 2, 2) / 128 ** .5).to(dt)).cuda(); T1 = tb(H * W, 32)
        run('turnx', lambda: L.turnx(q, 1, 1, B, H, W, p(x), p(T1), 32, 1e-5, p(one), p(no), p(z), p(T1), 32, 1e-5, p(one), p(no), p(v), p(y), p(y1), p(Q[0]), 64, p(y2), p(Q[1]), 64, p(over)))
    return r
if __name__ == '__main__':
    L = ctypes.CDLL(os.path.abspath(sys.argv[1])); do = sys.argv[2]; what = sys.argv[3].split(',') if len(sys.argv) > 3 else ['alone', 'two', 'mix', 'same', 'turn']; q = torch.cuda.current_stream().cuda_stream; print(torch.cuda.get_device_name(), clock())
    if do == 'right':
        for n, a in (('one', T.JOBS),):
            if 'one' in what or 'alone' in what or 'two' in what:
                for k, j in enumerate(a): T.one(L, *j[:6], seed=k, dev='cuda', q=q, wrong=j[6])
                for h in (True, False): T.place(L, h, 17, 32, 32, 'cuda', q)
                T.one(L, True, 17, 16, 384, 384, 2, seed=31, dev='cuda', q=q, B=2)
            if 'mix' in what:
                for k, (h, a, b, st, wr) in enumerate(((True, 16, 32, 1., 0), (False, 16, 32, 1., 0), (True, 16, 16, 15., 0), (True, 32, 48, 15., 0), (True, 16, 16, 1., 1), (True, 32, 64, 1., 0), (True, 384, 384, 3., 0))): T.depth(L, h, a, b, st, seed=k, dev='cuda', q=q, wrong=wr)
        if 'same' in what:
            for k, (h, a, b, kw) in enumerate(((True, 64, 16, {}), (False, 64, 16, {}), (True, 32, 48, dict(act=0, way=2, G1=8)), (True, 96, 32, dict(G=8, G1=1, B=2, way=1)), (False, 32, 32, dict(big=3e4, act=0, way=0)), (True, 32, 32, dict(big=3e4, act=0, way=3)), (False, 32, 80, dict(B=5, G=1)), (True, 64, 32, dict(wrong=1)), (True, 384, 384, dict(B=2)), (True, 384, 384, dict(B=2, act=0, way=2)))): T.samed(L, h, a, b, seed=k, dev='cuda', q=q, **kw)
            for h, a, b in ((True, 32, 64), (False, 64, 32), (True, 384, 384)): T.spots(L, h, a, b, 'cuda', q)
        if 'turn' in what:
            for k, (h, a, b, kw) in enumerate(((True, 64, 32, {}), (False, 64, 32, {}), (True, 32, 64, dict(G=8, Gr=32, G1=16, G2=64, way=1)), (True, 96, 32, dict(G=1, Gr=1, G1=1, G2=1, B=2, way=12)), (True, 64, 64, dict(way=5, B=2)), (False, 32, 32, dict(big=3e4)), (True, 32, 32, dict(big=3e4)), (False, 32, 96, dict(B=5)), (True, 64, 32, dict(wrong=1000)), (True, 64, 32, dict(wrong=20000)), (True, 384, 384, dict(way=5, Gr=32, G2=64, B=2)))): T.turned(L, h, a, b, seed=k, dev='cuda', q=q, **kw)
        print('ALL GOOD' if not T.bad else f'{T.bad} BAD')
    else:
        with torch.inference_mode(): [speeds(L, int(b), what) for b in (sys.argv[4].split(',') if len(sys.argv) > 4 else ('8',))]
