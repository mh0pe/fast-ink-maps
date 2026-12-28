"""what each step costs in energy on the card: the B300 runs into its power limit, so joules decide as well as milliseconds. NVML's counter is read while a step runs again and again; its changes give the power"""
import sys, os, time, ctypes, threading, torch
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; r = {}
class Meter:
    def __init__(s):
        s.L = L = ctypes.CDLL('libnvidia-ml.so.1'); assert L.nvmlInit_v2() == 0; s.h = P(); assert L.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(s.h)) == 0; u = ctypes.c_uint(); a, b = ctypes.c_uint(), ctypes.c_uint(); s.info = {}
        if L.nvmlDeviceGetEnforcedPowerLimit(s.h, ctypes.byref(u)) == 0: s.info['limit W'] = u.value / 1000
        if L.nvmlDeviceGetPowerManagementLimitConstraints(s.h, ctypes.byref(a), ctypes.byref(b)) == 0: s.info['limits possible W'] = [a.value / 1000, b.value / 1000]
    def energy(s): u = ctypes.c_ulonglong(); e = s.L.nvmlDeviceGetTotalEnergyConsumption(s.h, ctypes.byref(u)); return u.value / 1000 if e == 0 else float('nan')
    def instant(s):
        """watts this moment (NVML field 186)"""
        class V(ctypes.Structure): _fields_ = [('id', ctypes.c_uint), ('scope', ctypes.c_uint), ('ts', ctypes.c_longlong), ('lat', ctypes.c_longlong), ('type', ctypes.c_int), ('ret', ctypes.c_int), ('v', ctypes.c_ulonglong)]
        v = V(); v.id = 186; e = s.L.nvmlDeviceGetFieldValues(s.h, 1, ctypes.byref(v)); return (v.v & 0xffffffff) / 1000 if e == 0 and v.ret == 0 else float('nan')
    def clock(s): u = ctypes.c_uint(); s.L.nvmlDeviceGetClockInfo(s.h, 1, ctypes.byref(u)); return u.value
    def watch(s, stop, out, clocks):
        last = None
        while not stop.is_set():
            e = s.energy(); t = time.perf_counter()
            if e != last: out.append((t, e)); clocks.append(s.clock()); last = e
            time.sleep(.001)
    def run(s, g, sec=.7, chunk=None):
        """g: one launch (None: rest). -> ms a launch, watts, joules a launch, MHz"""
        stop, out, clocks = threading.Event(), [], []; T = threading.Thread(target=s.watch, args=(stop, out, clocks)); T.start(); t0 = time.perf_counter(); n = 0; ev = []; warm = .25 * sec; tw = nw = None
        if g is None: time.sleep(sec)
        else:
            if chunk: g(); g(); torch.cuda.synchronize(); t0 = time.perf_counter()
            else: g(); torch.cuda.synchronize(); a = time.perf_counter(); [g() for _ in range(4)]; torch.cuda.synchronize(); chunk = max(1, int(.012 / max((time.perf_counter() - a) / 4, 1e-6))); t0 = time.perf_counter()
            while time.perf_counter() - t0 < sec:
                [g() for _ in range(chunk)]; n += chunk; e = torch.cuda.Event(); e.record(); ev.append((e, n))
                if len(ev) > 2:
                    q, k = ev.pop(0); q.synchronize()
                    if tw is None and time.perf_counter() - t0 > warm: tw, nw = time.perf_counter(), k
            for q, k in ev[:1]: q.synchronize(); te, ne = time.perf_counter(), k
            torch.cuda.synchronize()
        stop.set(); T.join(); lo, hi = (tw, te) if g is not None else (t0 + warm, t0 + sec); o = [x for x in out if lo <= x[0] <= hi]; w = (o[-1][1] - o[0][1]) / (o[-1][0] - o[0][0]) if len(o) > 2 else float('nan'); c = clocks[len(clocks) // 3:]; mhz = sum(c) / max(1, len(c))
        if g is None: return dict(W=round(w), MHz=round(mhz), readings=len(o))
        ms = (te - tw) * 1000 / (ne - nw); return dict(ms=round(ms, 4), W=round(w), J=round(w * ms / 1000, 4), MHz=round(mhz), readings=len(o))
class Tape:
    """stands in front of a library: writes down every launch with its arguments"""
    def __init__(s, L, name, log): s.__dict__.update(L=L, name=name, log=log)
    def __getattr__(s, k):
        fn = getattr(s.L, k)
        def call(*a):
            e = fn(*a)
            if a and a[0] is not None and s.log is not None: s.log.append((f'{s.name}.{k}', fn, a, [int(x) for x in a[1:] if isinstance(x, (int, bool)) and -1 < x < 1 << 22]))
            return e
        return call
@torch.inference_mode()
def steps(which='V5', B=16, sec=.16, top=60):
    """every launch of a reader again and again by itself: ms at the clock it runs at, watts, joules"""
    global r; r = {}; import both6 as N, ten; from reader_v5.network import load_reader; import torch.nn.functional as F; ten.lib(); m = Meter(); r['card'] = [torch.cuda.get_device_name(), m.info]; g = torch.Generator('cuda').manual_seed(0)
    T_ = ten.Ten(load_reader('/w/reader-v5.pt')) if which == 'V5' else ten.Planar(N.planar(os.environ['READER3']), half=True); x = torch.randn((B, 1, 21 if which == 'V5' else 17, 384, 384), device='cuda', generator=g); T_(x); log = []; keep = {k: getattr(ten, k) for k in ('L', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'L8', 'L9', 'LM', 'LD') if getattr(ten, k, None) is not None}
    for k, v in keep.items(): setattr(ten, k, Tape(v, k, log))
    import gc
    for o in [o for o in gc.get_objects() if isinstance(o, ten.Wide)]: o.step = getattr(Tape(keep['LD'] if o.step == keep['LD'].deepx else keep['L2'], 'LD' if o.step == keep['LD'].deepx else 'L2', log), 'deepx' if o.step == keep['LD'].deepx else 'flowx')
    held = []; own = {}
    for nm in ('conv2d', 'conv3d', 'avg_pool2d', 'interpolate'):
        fn = getattr(F, nm); own[nm] = fn
        def wrap(*a, _f=fn, _n=nm, **k): y = _f(*a, **k); held.append(a); log.append((_n, lambda *q, _a=a, _k=k: _f(*_a, **_k), (), [tuple(a[0].shape), tuple(a[1].shape) if len(a) > 1 and torch.is_tensor(a[1]) else 0])); return y
        setattr(F, nm, wrap)
    if hasattr(ten, 'small_'): ten.small_.setup(ten.L7) if False else None
    T_(x); torch.cuda.synchronize(); [setattr(F, k, v) for k, v in own.items()]; [setattr(ten, k, v) for k, v in keep.items()]; seen = {}
    for nm, fn, a, sh in log: seen.setdefault((nm, str(sh)), [0, fn, a])[0] += 1
    rows = []; rest = None; t_all = time.time()
    for (nm, sh), (k, fn, a) in seen.items():
        if time.time() - t_all > 38: rows.append(['out of time', nm, sh, k]); continue
        fn(*a); torch.cuda.synchronize(); t = time.perf_counter(); [fn(*a) for _ in range(4)]; torch.cuda.synchronize(); one = (time.perf_counter() - t) / 4; c = max(1, int(.006 / max(one, 2e-6))); W, C, ev = [], [], []; t0 = time.perf_counter(); n = 0; tw = None
        while time.perf_counter() - t0 < sec:
            [fn(*a) for _ in range(c)]; n += c; e = torch.cuda.Event(); e.record(); ev.append((e, n))
            if len(ev) > 2:
                q, z = ev.pop(0); q.synchronize(); now = time.perf_counter()
                if now - t0 > sec * .45:
                    if tw is None: tw, nw = now, z
                    te, ne = now, z; W.append(m.instant()); C.append(m.clock())
        torch.cuda.synchronize(); ms = (te - tw) * 1000 / max(1, ne - nw); w = sum(W) / max(1, len(W)); rows.append([round(k * w * ms / 1000, 4), round(k * ms, 4), round(w), round(sum(C) / max(1, len(C))), k, nm, sh])
    good = [q for q in rows if q[0] != 'out of time']; good.sort(key=lambda q: -q[0]); r['J and ms of all, launches measured'] = [round(sum(q[0] for q in good), 3), round(sum(q[1] for q in good), 3), sum(q[4] for q in good), len(log)]; r['joules, ms, watts, MHz, times, step'] = good; r['left out'] = [q for q in rows if q[0] == 'out of time']; return r
@torch.inference_mode()
def groups(sec=.5, sets=(('V5 48x8x192', (1, 2, 3, 32)), ('V5 96x4x96', (2, 4, 6, 32)), ('V5 256x2x48', (8, 16, 32)))):
    """one flow by the number of passes in a launch: do small groups that stay in the card's cache cost less energy?"""
    global r; r = {}; from speed2 import LAYERS; from t_join import pack, part; import ten; ten.lib(); J = ten.L2.flowx; q = torch.cuda.current_stream().cuda_stream; p = lambda t: None if t is None else t.data_ptr(); m = Meter(); r['card'] = [torch.cuda.get_device_name(), m.info]; pad = lambda c: (c + 15) // 16 * 16; g = torch.Generator('cuda').manual_seed(0)
    for nm, half, act, _, H, W, D, C, CO, kd, Ga, Gb, R, S in LAYERS:
        for B in dict(sets).get(nm, ()):
            dt = torch.float16 if half else torch.bfloat16; rn = lambda *s: torch.randn(s, device='cuda', generator=g).to(dt); X = rn(B * D, H, W, pad(C)); Sr = rn(B * D, H, W, pad(CO)); Y = torch.empty((B * D, H, W, pad(CO)), device='cuda', dtype=dt); w0 = (torch.randn((CO, C, kd, 3, 3), device='cuda', generator=g) / (C * 9 * kd) ** .5).to(dt); a, b = torch.ones(C, device='cuda'), torch.zeros(C, device='cuda'); T = torch.zeros((B, Ga, 3), dtype=torch.int64, device='cuda'); T[..., 2] = 1 << 28; Pn = torch.zeros((B, Gb, 3), dtype=torch.int64, device='cuda'); ov = torch.zeros(1024, dtype=torch.int32, device='cuda'); rk = max(1, J(None, half, act, 0, B, H, W, D, C, CO, kd, Ga, Gb, 1e-5, None, None, None, None, None, None, 1, None, None, None, None)); w = pack(w0, part(CO, kd), rk); e = [0]
            def go(): e[0] |= J(q, half, act, 0, B, H, W, D, C, CO, kd, Ga, Gb, 1e-5, p(a), p(b), p(X), None, p(T), p(w), p(Sr), p(Y), None, p(Pn), p(ov))
            z = m.run(go, sec); assert e[0] == 0; r[f'{nm}, {B} passes'] = dict(us_a_pass=round(z['ms'] * 1000 / B, 2), mJ_a_pass=round(z['J'] * 1000 / B, 2), W=z['W'], MHz=z['MHz'], MB_a_tensor=round(X.numel() * 2 / 1e6, 1)); del X, Sr, Y
    return r
@torch.inference_mode()
def batches(five=(4, 8, 16), three=(8, 16, 32), sec=.9, **k):
    """joules and milliseconds a pair by the number of squares at a time: small groups stay in the card's cache"""
    global r; r = {}; import both6 as N, ten; from reader_v5.network import load_reader; ten.lib(); m = Meter(); r['card'] = [torch.cuda.get_device_name(), m.info]; g = torch.Generator('cuda').manual_seed(0); T5 = ten.Ten(load_reader('/w/reader-v5.pt'), **k); T3 = ten.Planar(N.planar(os.environ['READER3']), half=True)
    for nm, T_, D, S in (('V5', T5, 21, five), ('V3', T3, 17, three)):
        for B in S: x = torch.randn((B, 1, D, 384, 384), device='cuda', generator=g); a = m.run(lambda: T_(x), sec, chunk=1); r[f'{nm}, {B} squares'] = dict(ms_a_pair=round(a['ms'] * 2 / B, 3), J_a_pair=round(a['J'] * 2 / B, 3), W=a['W'], MHz=a['MHz']); del x; torch.cuda.empty_cache()
    return r
@torch.inference_mode()
def main(which=('flows', 'memory', 'unit', 'readers'), sec=.7, layers=('V5 48x8x192', 'V5 96x4x96', 'V5 256x2x48', 'V3 128x96')):
    from speed2 import LAYERS; from t_join import pack, part; HERE = os.path.dirname(os.path.abspath(__file__)); q = torch.cuda.current_stream().cuda_stream; p = lambda t: None if t is None else t.data_ptr(); m = Meter(); r['card'] = [torch.cuda.get_device_name(), m.info]; x = torch.zeros(1, device='cuda'); r['at rest'] = m.run(None, sec); pad = lambda c: (c + 15) // 16 * 16; g = torch.Generator('cuda').manual_seed(0)
    if 'flows' in which:
        J = ctypes.CDLL(f'{HERE}/flow_clk.so').flowx; J.argtypes = [P] + [i] * 12 + [f] + [P] * 11
        for nm, half, act, B, H, W, D, C, CO, kd, Ga, Gb, R, S in LAYERS:
            if nm not in layers: continue
            B *= 2; dt = torch.float16 if half else torch.bfloat16; rn = lambda *s: torch.randn(s, device='cuda', generator=g).to(dt); X = rn(B * D, H, W, pad(C)); Rr = rn(B * D, H, W, pad(C)) if R else None; Sr = rn(B * D, H, W, pad(CO)) if S else None; Y = torch.empty((B * D, H, W, pad(CO)), device='cuda', dtype=dt); U = torch.empty_like(X) if R else None; w0 = (torch.randn((CO, C, kd, 3, 3), device='cuda', generator=g) / (C * 9 * kd) ** .5).to(dt); a, b = torch.ones(C, device='cuda'), torch.zeros(C, device='cuda'); T = torch.zeros((B, Ga, 3), dtype=torch.int64, device='cuda'); T[..., 2] = 1 << 28; Pn = torch.zeros((B, Gb, 3), dtype=torch.int64, device='cuda'); ov = torch.zeros(1024, dtype=torch.int32, device='cuda')
            for name, skip in (('whole', 0), ('without the matrix unit', 4), ('and without weights', 12), ('and without answers', 14), ('only the frame', 15)) if nm == layers[0] else (('whole', 0), ('without the matrix unit', 4)):
                way = 16 * skip; rk = max(1, J(None, half, act, 0, B, H, W, D, C, CO, kd, Ga, Gb, 1e-5, None, None, None, 1 if R else None, None, None, 1 if S else None, None, None, None, None)); w = pack(w0, part(CO, kd), rk); e = [0]
                def go(): e[0] |= J(q, half, act, way, B, H, W, D, C, CO, kd, Ga, Gb, 1e-5, p(a), p(b), p(X), p(Rr), p(T), p(w), p(Sr), p(Y), p(U), p(Pn), p(ov))
                r.setdefault(f'{nm}, {B} passes', {})[name] = m.run(go, sec); assert e[0] == 0, e
            r[f'{nm}, {B} passes']['multiplications, T'] = round(B * D * H * W * C * CO * 9 * (kd if D > 2 or kd == 1 else 2) / 1e12, 3); del X, Rr, Sr, Y, U; torch.cuda.empty_cache()
    if 'memory' in which:
        Q = ctypes.CDLL(f'{HERE}/probe_103.so'); Q.memx.argtypes = [P, i, ctypes.c_size_t, P, P, P]; o = torch.zeros(4, dtype=torch.int32, device='cuda')
        for name, mode, mb in (('read, memory', 0, 2048), ('read, cache', 0, 48), ('copy, memory', 2, 2048)): x = torch.zeros(mb << 20, dtype=torch.uint8, device='cuda').random_(0, 256); y = torch.zeros_like(x) if mode == 2 else None; n = (mb << 20) // 16; a = m.run(lambda: Q.memx(q, mode, n, p(x), p(y), p(o)), sec); a['pJ a byte moved, over rest'] = round((a['W'] - r['at rest']['W']) * a['ms'] / 1000 / ((mb << 20) * (2 if mode == 2 else 1)) * 1e12, 1); r.setdefault('memory', {})[name] = a; del x, y
        torch.cuda.empty_cache()
    if 'unit' in which:
        L = ctypes.CDLL(f'{HERE}/join_103.so'); L.spinx.argtypes = [P, i, i, i, P]; o = torch.zeros(4, device='cuda')
        for N in (48, 96, 256): n = 256 * 100 // N; a = m.run(lambda: L.spinx(q, N, 148, n, p(o)), sec); mac = 148 * n * 9 * 128 * N * 16; a['T multiplications a second'] = round(mac / a['ms'] / 1e9); a['pJ a multiplication, over rest'] = round((a['W'] - r['at rest']['W']) * a['ms'] / 1000 / mac * 1e12, 3); r.setdefault('matrix unit alone, outputs', {})[N] = a
    if 'readers' in which:
        import both6 as N, ten; from reader_v5.network import load_reader; ten.lib(); m5 = load_reader('/w/reader-v5.pt'); T5 = ten.Ten(m5); del m5; T3 = ten.Planar(N.planar(os.environ['READER3']), half=True)
        for nm, T_, D, B in (('V5', T5, 21, 16), ('V3', T3, 17, 32)): x = torch.randn((B, 1, D, 384, 384), device='cuda', generator=g); a = m.run(lambda: T_(x), 1.2, chunk=1); a['ms a pair'], a['J a pair'] = round(a['ms'] * 2 / B, 3), round(a['J'] * 2 / B, 3); r[f'{nm}, {B} squares, one line'] = a
    return r
