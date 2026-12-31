"""levels of the way up, versions by turns, in many short windows (somebody else works on the card now and then): median and fastest quarter in ms, watts, joules, clock.
    speed_climb80.py KIT squares sizes version[,version..]      version: chain | lift (../lift80_80.so) | any other name: climb80.cu compiled to name.so"""
import sys, os, ctypes, time, subprocess, torch
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]; import chain as K, lift80 as U
def windows(go, long, m, ahead):
    """-> times of windows of m launches, watts"""
    sync = torch.cuda.synchronize
    def edge():
        [go() for _ in range(ahead)]; a = K.energy(); t = time.time()
        while time.time() - t < .15:
            b = K.energy()
            if b != a: break
        return time.time(), b
    t = time.time()
    while time.time() - t < .15: [go() for _ in range(m)]; sync()
    t0, e0 = edge(); sync(); w, a = [], time.perf_counter(); end = a + long
    while a < end: [go() for _ in range(m)]; sync(); b = time.perf_counter(); w.append((b - a) / m * 1000); a = b
    [go() for _ in range(ahead)]; c = K.mhz(); t1, e1 = edge(); sync(); return w, (e1 - e0) / (t1 - t0), c
def turns(goes, long=.6, rounds=2):
    r = {n: [] for n in goes}; plan = {}
    for n, go in goes.items(): [go() for _ in range(3)]; torch.cuda.synchronize(); t = time.time(); [go() for _ in range(8)]; torch.cuda.synchronize(); one = max(2e-6, (time.time() - t) / 8); plan[n] = max(1, int(.025 / one)), max(1, min(900, int(.16 / one) + 1))
    for _ in range(rounds):
        for n, go in goes.items(): r[n].append(windows(go, long, *plan[n]))
    out = {}
    for n in goes:
        w = sorted(v for q in r[n] for v in q[0]); med = w[len(w) // 2]; k = max(1, len(w) // 4); fast = sum(w[:k]) / k; best = min(r[n], key=lambda q: sorted(q[0])[len(q[0]) // 2]); bm = sorted(best[0]); bmed = bm[len(bm) // 2]; bf = sum(bm[:max(1, len(bm) // 4)]) / max(1, len(bm) // 4); out[n] = med, fast, best[1], best[1] * bmed / 1000, best[2], bmed / bf < 1.03
    return out
say = lambda n, r: f'{n:22s} {r[0]:.4f} ms (fastest quarter {r[1]:.4f}) {r[3]:.4f} J{"" if r[5] else "?"} {r[2]:.0f} W {r[4]} MHz'
def level(kit, nm, B, versions, state={}):
    CI, Co, h = K.LEVELS[nm]; H = 2 * h; g = torch.Generator('cuda').manual_seed(2); N = lambda *s: torch.randn(s, generator=g, device='cuda'); q = torch.cuda.current_stream().cuda_stream; goes = {}
    if 'C' not in state: state['C'] = K.Chain(kit); state['L'] = U.setup(ctypes.CDLL(os.path.abspath('lift80_80.so')))
    C = state['C']; o = C.o; w1, sh, w3 = (N(4 * Co, CI, 1, 1) / CI ** .5).half(), N(Co).half().float(), (N(Co, 2 * Co, 3, 3) / (18 * Co) ** .5).half(); nb = (Co, None, None, 1e-5); n = (CI, torch.ones(CI, device='cuda'), torch.zeros(CI, device='cuda'), 1e-5); T = K.table(o, B, CI, h * h); k = N(B, Co, H, H).half().contiguous(memory_format=K.CL); x0 = N(B, CI, h, h).half().contiguous(memory_format=K.CL); x3 = x0.reshape(B, CI // 8, 8, h, h // 16, 8, 2).permute(0, 3, 4, 1, 6, 5, 2).contiguous() if h % 16 == 0 else x0; over = torch.zeros(B, dtype=torch.int32, device='cuda'); book = torch.zeros((B, Co, 3), dtype=torch.int64, device='cuda'); sums = lambda b, G: book.data_ptr()
    for v in versions:
        if v == 'chain':
            W = C.weights(w1, sh, w3, nb)
            def go(W=W): C.start(B); C.level(x0, None if (CI, Co) == (320, 320) else T.data_ptr(), n, W, k, nb)
        else:
            if v == 'lift': U.setup_climb.__globals__['CLIMB'] = ()
            else:
                if v not in state: state[v] = ctypes.CDLL(os.path.abspath(v + '.so'))
                U.setup_climb(state[v])
            W = U.level((w1, sh, (w3, None, nb, 1)))
            if W is None: continue
            def go(W=W, lib=state.get(v)): U.setup_climb.__globals__['LC'] = lib; U.up(state['L'], q, True, x3, T, n, W, k, sums, over)
        goes[v] = go
    return turns(goes)
def main(kit, squares, sizes, versions):
    who = lambda: subprocess.run('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip().replace('\n', '; '); print(torch.cuda.get_device_name(), '| on the card:', who(), flush=True)
    with torch.inference_mode():
        for B in squares:
            for nm in sizes:
                r = level(kit, nm, B, versions); print('\n'.join(say(f'{nm} {B}sq {v}', r[v]) for v in r), flush=True)
    print('on the card:', who(), K.degrees(), 'degrees')
if __name__ == '__main__': a = sys.argv; main(a[1], list(map(int, a[2].split(','))), a[3].split(','), a[4].split(','))
