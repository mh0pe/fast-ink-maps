"""where the energy goes: runs a reader once, and at each step (own steps, and the library's convolutions) runs that step alone again and again, so that the card's own meter tells joules, watts and milliseconds of one launch. python joules.py V5 PART OF [SQUARES]"""
import sys, os, time, json, ctypes, collections, torch
import pick80 as K
E, CLK = K.meter()
import pynvml; pynvml.nvmlInit(); HN = pynvml.nvmlDeviceGetHandleByIndex(0)
def others(): return sum(p.pid != os.getpid() for p in pynvml.nvmlDeviceGetComputeRunningProcesses(HN))          # somebody else at work on the card: the numbers don't count then
class M:
    on = False; k = 0; out = []; part, of = 0, 1
def measure(name, go, secs=.3):
    y = go(); i = M.k; busy = 0
    if not M.on: return y
    M.k += 1
    if i % M.of != M.part: return y
    busy = others(); torch.cuda.synchronize(); t = time.time(); go(); go(); torch.cuda.synchronize(); one = (time.time() - t) / 2; n = max(1, int(.012 / max(one, 1e-6))); n = min(n, 400); S = []; k = 0; t0 = time.time()
    while time.time() - t0 < secs + .12:
        for _ in range(n): go()
        torch.cuda.synchronize(); k += n
        if time.time() - t0 > .12: S.append((time.time(), E(), k))
    c = [j for j in range(1, len(S)) if S[j][1] != S[j - 1][1]]
    if len(c) > 1: a, b = S[c[0]], S[c[-1]]; d = b[2] - a[2]; M.out.append((i, name, (b[0] - a[0]) / d * 1000, (b[1] - a[1]) / d, CLK(), busy + others()))
    else: M.out.append((i, name + ' (no ticks)', 0., 0., 0, busy + others()))
    return y
class Lib:
    def __init__(s, l): s.__dict__['l'] = l
    def __getattr__(s, k):
        f = getattr(s.l, k)
        if not isinstance(f, ctypes._CFuncPtr): return f
        def call(*a):
            if a and a[0] is None: return f(*a)                                 # asked for a layout, not a launch
            return measure(k, lambda: f(*a))
        return call
class Fun:
    def __init__(s, F): s.F = F
    def __getattr__(s, k):
        g = getattr(s.F, k)
        if k not in ('conv2d', 'conv3d', 'avg_pool2d', 'interpolate'): return g
        def f(*a, **q): return measure(f'{k} {tuple(a[1].shape) if len(a) > 1 and torch.is_tensor(a[1]) else ""} on {tuple(a[0].shape)}', lambda: g(*a, **q))
        return f
@torch.inference_mode()
def main(which='V5', part=0, of=2, nb=8):
    import ten, both6 as N; from reader_v5.network import load_reader; q = torch.load(K.D + 'squares.pt'); M.part, M.of = part, of
    ten.lib(); seen = {}
    for m_ in list(sys.modules.values()):                                       # (before the readers are made: their wide layers keep the step itself)
        if getattr(m_, '__file__', None) and os.path.dirname(os.path.abspath(m_.__file__)) == K.HERE and m_ is not sys.modules[__name__]:
            for k, v in list(vars(m_).items()):
                if isinstance(v, ctypes.CDLL): setattr(m_, k, seen.setdefault(id(v), Lib(v)))
    if which == 'V5': m = load_reader(K.W + 'reader-v5.pt'); a = ten.Ten(m, half=True); x = q['v5'][:2].cuda()
    else: a = ten.Planar(N.planar(os.environ['READER3']), half=True); x = q['v3'][:2].cuda()
    x = x[torch.arange(nb) % 2]; a(x); a(x); torch.cuda.synchronize()
    for m_ in list(sys.modules.values()):
        if getattr(m_, '__file__', None) and os.path.dirname(os.path.abspath(m_.__file__)) == K.HERE and hasattr(m_, 'F') and m_ is not sys.modules[__name__]: m_.F = Fun(m_.F)
    M.on = True; a(x); M.on = False; return dict(card=torch.cuda.get_device_name(), which=which, squares=nb, calls=M.k, steps=M.out)
if __name__ == '__main__': a = sys.argv[1:]; print(json.dumps(main(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 8)))
