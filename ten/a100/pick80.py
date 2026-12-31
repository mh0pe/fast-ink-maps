"""both readers on the A100, on whole squares of a testing sheet (841): the steps of this folder beside the general steps (ten.cu and the library's convolutions), distance of both to 32-bit arithmetic, a planted not-a-number, time and joules for a pair of squares, and the time of each step"""
import sys, os, time, json, gzip, ctypes, collections, torch
HERE = os.path.dirname(os.path.abspath(__file__)); r = {}; C = '/content/ink10/'; W, D = ('/w/', '/w/ten/a100/')
if os.path.isdir(C + 'box'):                                                    # on the Colab machine
    W, D = C + 'box/', C; sys.path[:0] = [HERE, W + 'speed2', W + 'free', W + 'opt/v5']; os.makedirs(C + 'libs', exist_ok=True); os.environ.update(VILLA=W + 'v3kit/src', READER3=W + 'v3kit/reader-v3.pth', NORMS_DIR=C + 'libs', NVCC=C + 'venv2/lib/python3.13/site-packages/nvidia/cu13/bin/nvcc')
def meter():
    N = ctypes.CDLL('libnvidia-ml.so.1'); N.nvmlInit_v2(); H = ctypes.c_void_p(); N.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(H))
    def e(): v = ctypes.c_ulonglong(); N.nvmlDeviceGetTotalEnergyConsumption(H, ctypes.byref(v)); return v.value / 1000
    def c(): v = ctypes.c_uint(); N.nvmlDeviceGetClockInfo(H, 1, ctypes.byref(v)); return v.value
    return e, c
def long(f, s=1.):
    """ms a call when run again and again: the median of many short windows, and the fastest quarter of them (another chat's job on the same card slows some windows down), joules a call over the whole stretch, clock"""
    e, c = meter(); t = time.time(); k = 0; W = []
    while time.time() - t < .5: f(); torch.cuda.synchronize()
    a, t = e(), time.time()
    while time.time() - t < s: u = time.time(); f(); f(); torch.cuda.synchronize(); W.append((time.time() - u) * 500); k += 2
    m = c(); W.sort(); long.quarter = W[len(W) // 4]; return W[len(W) // 2], (e() - a) / k, m
def steps(f, x, name):
    """time of each launch, added up by kind"""
    import ten; from torch.profiler import profile, ProfilerActivity as A
    t = time.time()
    while time.time() - t < .6: f(x); torch.cuda.synchronize()
    with profile(activities=[A.CUDA]) as p: [f(x) for _ in range(9)]; torch.cuda.synchronize()
    q = f'/tmp/{name}.json'; p.export_chrome_trace(q); L = sorted((e for e in json.load(open(q))['traceEvents'] if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memset', 'gpu_memcpy')), key=lambda e: e['ts']); L = L[len(L) // 9 * 8:]; c = collections.Counter(); n = collections.Counter()
    for e in L: k = e['name'][:70]; c[k] += e['dur'] / 1000; n[k] += 1
    L.sort(key=lambda e: e['ts']); open(os.path.join(HERE, name + '.txt'), 'w').write('\n'.join(f"{e['dur'] / 1000:.4f} {e['name'][:110]}" for e in L)); return dict(all=[f"{e['dur'] / 1000:.3f} {e['name'][:96]}" for e in L], sum=round(sum(c.values()), 2), launches=len(L), parts=[f'{t:.2f} ms {n[k]} x {k[:58]}' for k, t in c.most_common(14)])
@torch.inference_mode()
def main(nb=2, sizes=(8, 16), which=('own', 'general'), trace=True):
    from check1 import d; import ten, both6 as N; from reader_v5.network import load_reader
    t0 = time.time(); r['card'] = [torch.cuda.get_device_name(), torch.__version__]; m = load_reader(W + 'reader-v5.pt'); w = N.planar(os.environ['READER3']); q = torch.load(D + 'squares.pt'); x5, x3 = q['v5'][:nb].cuda(), q['v3'][:nb].cuda(); r['loaded'] = round(time.time() - t0, 1)
    if os.path.exists(D + f'ref32_{nb}.pt'): T5, U5, T3 = (t.cuda() for t in torch.load(D + f'ref32_{nb}.pt'))
    else:                                                                       # the same nets in 32-bit arithmetic, once
        import both5 as O; f = lambda y: (lambda y: y[0] if isinstance(y, (list, tuple)) else y)(y['ink'] if isinstance(y, dict) else y).float(); t = O.load3(); torch.backends.cudnn.allow_tf32 = False; T5 = [m(x5[k:k + 1]) for k in range(nb)]; T5, U5 = torch.cat([q[0] for q in T5]), torch.cat([q[1] for q in T5]); T3 = torch.cat([f(t.float()(x3[k:k + 1])) for k in range(nb)]); torch.backends.cudnn.allow_tf32 = True; del t; torch.save([t.cpu() for t in (T5, U5, T3)], D + f'ref32_{nb}.pt'); torch.cuda.empty_cache()
    r['32 bits there'] = round(time.time() - t0, 1)
    for name in which:
        try:
            own = name == 'own'; a, b = ten.Ten(m, half=True, flow=own), ten.Planar(w, half=True, flow=own); Z, o3 = a(x5), b(x3); bad = x5.clone(); bad[0, 0, 10, 200, 200] = float('nan'); o = a(bad)[2].tolist(); bad = x3.clone(); bad[0, 0, 8, 200, 200] = float('nan'); q = b(bad)[1].tolist()
            v = r[name] = dict(ink5=d(Z[0], T5), ink3=d(o3[0], T3), offset=[float((Z[1] - U5).abs().mean()), float((Z[1] - U5).abs().max())], over=[Z[2].tolist(), o3[1].tolist()], planted=[o, q], at=round(time.time() - t0, 1)); del Z, o3
            for n in sizes:
                X5, X3 = x5[torch.arange(n) % nb], x3[torch.arange(n) % nb]
                for k, h, X in (('V5', a, X5), ('V3', b, X3)): u, j, c = long(lambda: h(X)); v[f'{k}, {n} squares'] = f'{u * 2 / n:.2f} ms a pair (fastest quarter {long.quarter * 2 / n:.2f}), {j * 2 / n:.2f} J, {c} MHz'
            if trace and own: X5, X3 = x5[torch.arange(8) % nb], x3[torch.arange(8) % nb]; v['steps V5'], v['steps V3'] = steps(a, X5, 'v5'), steps(b, X3, 'v3')
            del a, b
        except Exception as e: import traceback; r.setdefault(name, {})['error'] = traceback.format_exc()[-1800:]
        torch.cuda.empty_cache(); r['seconds'] = round(time.time() - t0, 1)
    return r
if __name__ == '__main__': a = sys.argv[1:]; print(json.dumps(main(**{k: (tuple(v.split(',')) if k == 'which' else tuple(map(int, v.split(','))) if k == 'sizes' else int(v)) for k, v in (x.split('=') for x in a)}), indent=1))
