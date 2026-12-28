"""Reader V5 and Reader V3 in one run, second writing (ten.py). As both6.py: every piece is opened once, both readers draw front and back, squares of all sides and pieces share one line, and a map is a sum of whole numbers, so the order of squares and streams changes nothing. A window narrower than a square is drawn by the released program (V5) or filled up (V3), as today.
New: a square with a number too large for the whole-number averages, or with an answer that isn't a finite number, is drawn by today's program instead, and named in the answer; squares that neighbouring pieces share are drawn once (twins10.py; twins=False turns that off); the first pieces are opened while the readers get ready; no compiler at the start (ready-made libraries, found by the checksum of their source; quick10.py for what the card's driver compiles by itself); the saved pictures are made on the card.
Its maps carry their own names, __v5r1g__ and __v3g__.
both10.run(files, inp, out5, out3)      files like '/in/wide/x.vol' under inp; needs ten.py and, from fast_kit, both5.py, card_unpack.py, v5_graphs2_t.py, v5_last.py
Two places to put other programs in:
    layers(f) -> the 21 layers of piece f as whole numbers (21, H, W) on the card, made on the current stream, instead of opening the file inp + f. A cutter on the card goes here
    leave(f, name, z) -> squares of one side that are not drawn: {number of the square: its answer}. name: 'V5 front', 'V5 back', 'V3 front' or 'V3 back'; z.yx: top and left of every square, z.v and z.M: its layers and papyrus on the card.
        Layer d of a side is z.v[z.z0 + d * z.zs]: all four sides share the window's 21 layers.
        An answer is one number a map (V5: ink 0 to 1 and offset; V3: ink), or whole pictures (maps, 384, 384); it is laid down as if the reader had given it. None: the square is left out altogether, only right if every place under it is masked in the finished map: the ink pictures are the same bytes then; the offsets file dz.npz, which isn't masked, changes at masked places and nowhere on papyrus (measured, t_leave.py)"""
import os, sys, json, time, zlib, zipfile, collections, contextlib, ctypes, subprocess, tempfile, threading, numpy as np, cv2, torch
from concurrent.futures import ThreadPoolExecutor
from save10 import SaveQueue
import both5 as O, card_unpack as U, quick10, ten, twins10
from reader_v5 import infer as I
from reader_v5.network import load_reader, PlanarReader
T, TAG5, TAG3, HERE, L, ROWS, WORK = 384, '__v5r1g__', '__v3g__', os.path.dirname(os.path.abspath(__file__)), None, 4096, None          # WORK: a list: every batch's beginning and end on the card is written down there
def lib():
    """the steps around the readers (map10.cu), ready-made beside this file or compiled once"""
    global L
    if L is not None: return L
    src = open(HERE + '/map10.cu').read(); c = torch.cuda.get_device_capability(); a = f'{c[0]}{c[1]}'; name = f'map10_{a}_{zlib.crc32(src.encode()):08x}.so'; tmp = os.environ.get('NORMS_DIR', tempfile.gettempdir()); so = next((p for p in (f'{HERE}/{name}', f'{tmp}/{name}') if os.path.exists(p)), None)
    if so is None:
        so = f'{tmp}/{name}'; nvcc = next(p for p in (os.environ.get('NVCC', ''), '/usr/local/cuda/bin/nvcc') if p and os.path.exists(p)); subprocess.run([nvcc, '-O3', '-std=c++17', '-shared', '-Xcompiler', '-fPIC', '-gencode', f'arch=compute_{a},code=sm_{a}', HERE + '/map10.cu', '-o', f'{so}.{os.getpid()}'], check=True, capture_output=True); os.replace(f'{so}.{os.getpid()}', so)
    l = ctypes.CDLL(so); P, i, n = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t; l.cutx.argtypes = [P, i, P, P, i, i, P, i, i, i, P, P]; l.layx.argtypes = [P, i, i, i, i, P, P, n, P, P, P]; l.donex.argtypes = [P, i, n, P, P, P]; l.smallx.argtypes = [P, i, i, P, P, P, P]; l.shadesx.argtypes = [P, i, P, P, i, i, P, i, i, i, i, P]; L = l; return l
def ptr(t): return None if t is None else t.data_ptr()
def ok(e): assert e == 0, f'the card refused a step: {e}'
def broken(*a):
    """squares with an answer that isn't a finite number: a NaN slips through the sums that catch numbers too large. a: raw answers, the square first -> (nb,)"""
    return ~torch.stack([torch.isfinite(x).flatten(1).all(1) for x in a]).all(0)
def planar(path):
    """Reader V3's weights in the shape ten.Planar reads"""
    d = torch.load(path, map_location='cpu', weights_only=True)['model']; m = PlanarReader(); m.load_state_dict({k.removeprefix('module.'): v for k, v in d.items() if 'all_modules' not in k}, strict=True); return m.float().eval().cuda()
def steps(w, up=2. ** 34): return torch.round(w.double().cuda() * up).long().contiguous()
def window3(): w = torch.hann_window(T, periodic=False); return (w[:, None] * w[None]).clamp_min(1e-3)
def cut(q, z, n, x):
    """squares n of a side into x: (len(n), 1, depth, T, T)"""
    yx = np.ascontiguousarray(z.yx[n], np.int32); assert n == list(range(n[0], n[0] + len(n))); D = x.shape[2]; ok(lib().cutx(q, len(n), ptr(z.v), ptr(z.M), z.H, z.W, yx.ctypes.data, z.z0, z.zs, D, ptr(z.L[n[0]]), ptr(x))); return yx
class Line:
    """one reader: squares wait until nb are there, then go to the next stream's recorded pass. f(x) -> maps (nm, nb, T, T), over (nb,)"""
    @torch.inference_mode()
    def __init__(s, f, depth, maps, win, nb, ns):
        s.nb, s.nm, s.w, s.L, s.wait, s.batches, s.D = nb, maps, steps(win), [], [], 0, depth; s.known = twins10.Known(4e9 if torch.cuda.get_device_properties(0).total_memory > 6e10 else 4e8)
        for _ in range(ns):
            q = torch.cuda.Stream(); x = torch.zeros((nb, 1, depth, T, T), device='cuda').normal_()
            with torch.cuda.stream(q): [f(x) for _ in range(2)]
            torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=q, capture_error_mode='thread_local'): y, o = f(x)
            s.L.append((q, x, g, y, o))
        torch.cuda.synchronize()
    def add(s, side, i):
        """a square joins the queue, unless its twin has been there already"""
        k = side.names.get(i); o = s.known.get(k) if k else None
        if o is not None: s.known.twice += 1; o.more.append((side, i)) if o.y is None else s.again(o, side, i); return
        if k: s.known.new(k)
        s.wait.append((side, i)); len(s.wait) == s.nb and s.go()
    def again(s, o, side, i):
        """lays the answer of a finished twin down"""
        q = s.L[s.batches % len(s.L)][0]; q.wait_event(o.ev); o.y.record_stream(q)
        if id(q) not in side.seen: q.wait_event(side.ready); side.seen.add(id(q))
        yx = np.ascontiguousarray(side.yx[i:i + 1], np.int32); ok(L.layx(q.cuda_stream, 1, s.nm, side.H, side.W, yx.ctypes.data, ptr(o.y), T * T, ptr(s.w), ptr(side.O), ptr(side.S))); side.left -= 1; side.marks.append((o.flag[0], o.flag[1], [i])); side.ev[id(q)] = q.record_event()
    def go(s):
        """hands the waiting squares over; a batch that is not full (only the last one) leaves old squares in the empty places: nothing of them is laid down, counted or drawn again"""
        if not s.wait: return
        J, s.wait = s.wait, []; q, x, g, y, o = s.L[s.batches % len(s.L)]; r = s.batches % ROWS; s.batches += 1; c = q.cuda_stream; runs = []; i = 0
        if r == 0: s.flag = torch.zeros((ROWS, s.nb), dtype=torch.int32).pin_memory()
        while i < len(J): side, n = J[i]; j = next((k for k in range(i, len(J)) if J[k][0] is not side or J[k][1] != n + k - i), len(J)); runs.append((side, i, j)); i = j          # squares of one side in a row
        at = []
        for side, a, b in runs:
            if id(q) not in side.seen: q.wait_event(side.ready); side.seen.add(id(q))
            at.append(cut(c, side, [k for _, k in J[a:b]], x[a:b]))
        with torch.cuda.stream(q):
            for side, a, b in runs:
                for k in range(a, b):
                    if J[k][1] in side.odd: x[k].copy_(side.odd[J[k][1]])
            if WORK is not None: e = [torch.cuda.Event(enable_timing=True) for _ in 'ab']; q.record_event(e[0]); WORK.append(e)
            g.replay(); s.flag[r].copy_(o, non_blocking=True)
        for (side, a, b), yx in zip(runs, at): ok(L.layx(c, b - a, s.nm, side.H, side.W, yx.ctypes.data, y.data_ptr() + a * T * T * 4, s.nb * T * T, ptr(s.w), ptr(side.O), ptr(side.S))); side.left -= b - a; side.marks.append((s.flag[r], a, [k for _, k in J[a:b]])); side.ev[id(q)] = q.record_event()
        if WORK is not None: q.record_event(e[1])
        for k, (side, i) in enumerate(J):                       # answers that a twin may want: kept, and laid down for those that wait already
            o = s.known.get(side.names.get(i)) if side.names else None
            if o is not None:
                s.known.done(o, y[:, k], (s.flag[r], k), q)
                for z, n in o.more: s.again(o, z, n)
                o.more = []
class Side:
    """one side of one piece for one reader"""
    def __init__(s, v, M, yx, L, odd, nm, z0, zs): s.v, s.M, s.L, s.odd, s.nm, s.z0, s.zs, s.ready = v, M, L, odd, nm, z0, zs, None; s.H, s.W = v.shape[-2:]; s.yx = np.array(yx, np.int32).reshape(-1, 2); s.names = {}; s.draw = list(range(len(yx))); s.left = len(yx); s.O = torch.zeros((nm, s.H, s.W), dtype=torch.int64, device='cuda'); s.S = torch.zeros((s.H, s.W), dtype=torch.int64, device='cuda'); s.seen, s.ev, s.marks = set(), {}, []
    def leave(s, A, w):
        """squares that need no reader: A: {number: answer or None}, w: the window in whole numbers. Runs on the current stream, before anybody else adds to the map"""
        c = torch.cuda.current_stream().cuda_stream
        for k, a in A.items():
            assert 0 <= k < len(s.yx), 'no such square'
            if a is None: continue
            a = torch.as_tensor(a, dtype=torch.float32).cuda(); a = (a.reshape(s.nm, 1, 1).expand(-1, T, T) if a.numel() == s.nm else a.reshape(s.nm, T, T)).contiguous(); yx = np.ascontiguousarray(s.yx[k:k + 1], np.int32); ok(lib().layx(c, 1, s.nm, s.H, s.W, yx.ctypes.data, ptr(a), T * T, ptr(w), ptr(s.O), ptr(s.S)))
        s.draw = [k for k in s.draw if k not in A]; s.left = len(s.draw)
    @torch.inference_mode()
    def map(s, again=None, w=None):
        """the finished map as floats. Waits for every stream that worked on it; squares with a number too large come from again(x) -> (nm, 1, T, T) instead; -> map, their places"""
        [e.synchronize() for e in s.ev.values()]; bad = [k for f, a, n in s.marks for k, o in zip(n, f[a:a + len(n)].tolist()) if o]; c = torch.cuda.current_stream().cuda_stream
        for k in bad:
            x = torch.empty((1, 1, s.D, T, T), device='cuda'); yx = cut(c, s, [k], x)
            if k in s.odd: x[0].copy_(s.odd[k])
            p = again(x).contiguous(); ok(L.layx(c, 1, s.nm, s.H, s.W, yx.ctypes.data, ptr(p), T * T, ptr(w), ptr(s.O), None))
        y = torch.empty((s.nm, s.H, s.W), device='cuda'); ok(lib().donex(c, s.nm, s.H * s.W, ptr(s.O), ptr(s.S), ptr(y))); return y, [s.yx[k].tolist() for k in bad]
class Small:
    """one side of a window that is narrower or lower than one square, for Reader V5: the released program draws it, as today (it fills the window up by mirroring). For the runner it is a side without squares"""
    left, draw, odd, L, names, yx = 0, [], {}, None, {}, np.zeros((0, 2), np.int32)
    def __init__(s, v, rev): s.v, s.rev, s.ev = v, rev, {}
    def leave(s, A, w): assert not A, 'nothing to leave out in a window smaller than a square'
class Today:
    """today's readers for single squares: the released networks in 16 bits, a square twice side by side, because today's program draws in pairs. Loaded when the first such square comes"""
    def __init__(s, m5): s.m5, s.m3, s.lock = m5, None, threading.Lock()
    def v5(s, x):
        with s.lock, I._amp('cuda'): a, b = s.m5(x.repeat(2, 1, 1, 1, 1))
        return torch.stack([torch.sigmoid(a.float())[:1, 0], b.float()[:1, 0]])
    def slab(s, z):
        """a small window (Small), front or back -> (ink, offsets)"""
        with s.lock: a = I.read_slab(s.m5, z.v, reverse=z.rev, overlap=.5, batch_size=2)
        return torch.from_numpy(np.stack(a)).cuda()
    def v3(s, x):
        with s.lock:
            if s.m3 is None:
                s.m3 = O.V3.__new__(O.V3); s.m3.m = O.load3()
            return s.m3.f(x.repeat(2, 1, 1, 1, 1))[None, :1]
G = np.arange(256, dtype=np.float32)
def tables(C):
    """v5_graphs2_t._table for many squares at once: C (n, 256) counts -> (n, 256) shades, and which squares need the standard deviation instead (None there). The same numbers (t_prep.py)"""
    n = len(C); c = C.astype(np.int64); masked = c[:, 1:].sum(1) >= 64; c[masked, 0] = 0; r = np.arange(n); at = lambda e, k: (e <= k[:, None]).sum(1)
    def cut(p): i = p * (N - 1); k = np.floor(i).astype(np.int64); a, b = (G[at(e, np.minimum(k + d, N - 1))] for d in (0, 1)); t = i - k; d = b - a; return np.where(t < .5, a + d * t, b - d * (1 - t)).astype(O.S.PT)
    def mid(v, c): e = np.cumsum(c, 1); N = e[:, -1]; a, b = v[r, at(e, N // 2 - 1)], v[r, at(e, N // 2)]; return np.where(N & 1, b, (a + b) / F(2))
    e = np.cumsum(c, 1); N = e[:, -1]; lo, hi = cut(.01), cut(.99); v = np.clip(G[None], lo[:, None], hi[:, None]); F = v.dtype.type; med = mid(v, c)[:, None]; d = np.abs(v - med); o = np.argsort(d, 1, kind='stable'); scale = F(1.4826) * mid(np.take_along_axis(d, o, 1), np.take_along_axis(c, o, 1)); odd = ~(scale > F(1e-6)); out = (v - med) / np.where(odd, F(1), scale)[:, None]; out[masked, 0] = 0; return out.astype(np.float32), odd
def grid(n): return sorted({*range(0, n - T + 1, 192), n - T})
@torch.inference_mode()
def squares(v, m, five=True, three=True, side_factory=Side):
    """which squares of a window the readers take, and the shades their voxels stand for: the squares and numbers of both5.prepare5 and prepare3 (t_prep.py), but counted by one step for a whole window. v: the layers, m: the papyrus as 0 and 1, both on the card -> the four sides: V5 front and back, V3 front and back"""
    D, H, W = v.shape; c = torch.cuda.current_stream().cuda_stream; yx = np.array([(y, x) for y in grid(H) for x in grid(W)], np.int32); q = torch.from_numpy(yx).long().cuda(); s = torch.zeros((2, H + 1, W + 1), dtype=torch.int32, device='cuda'); s[:, 1:, 1:] = torch.stack([(v != 0).any(0), m != 0]).int().cumsum(1, dtype=torch.int32).cumsum(2, dtype=torch.int32); y, x = q[:, 0], q[:, 1]; n = (s[:, y + T, x + T] - s[:, y, x + T] - s[:, y + T, x] + s[:, y, x]).cpu().numpy(); del s; o = [None] * 4
    if five and n[0].any():
        assert D == 21; P = yx[n[0] > 0]; p = torch.from_numpy(P).contiguous().cuda(); C = torch.zeros((2, len(P), 256), dtype=torch.int32, device='cuda')
        for r in (0, 1): ok(lib().shadesx(c, len(P), ptr(v), None, H, W, ptr(p), 20 * r, 1 - 2 * r, 21, 23, C.data_ptr() + r * len(P) * 1024))
        A, B = tables(C.cpu().numpy().reshape(-1, 256)); k = len(P)
        for r in (0, 1): odd = {i: torch.from_numpy(I.normalise(np.ascontiguousarray((a.flip(0) if r else a).cpu().numpy()))).cuda()[None] for i in np.nonzero(B[r * k:r * k + k])[0].tolist() for a in [v[:, P[i][0]:P[i][0] + T, P[i][1]:P[i][1] + T]]}; o[r] = side_factory(v, None, P, torch.from_numpy(A[r * k:r * k + k]).contiguous().cuda(), odd, 2, 20 * r, 1 - 2 * r)
    w = n[1] / (T * T) > O.NEED
    if three and w.any():
        P = yx[w]; p = torch.from_numpy(P).contiguous().cuda(); a = D // 2 - 17 // 2; C = torch.zeros((len(P), 256), dtype=torch.int32, device='cuda'); ok(lib().shadesx(c, len(P), ptr(v), ptr(m), H, W, ptr(p), a, 1, 17, 1, ptr(C))); l = shades3(C.long())
        for r in (0, 1): o[2 + r] = side_factory(v, m, P, l, {}, 1, a + 16 * r, 1 - 2 * r)
    return o
def shades3(C):
    """Reader V3's brightness from the counts, as in both5.prepare3: C (n, 256) -> the 256 shades of every square"""
    C = C.cumsum(1); c = C[:, -1].clamp_min(1); at = lambda i: (C <= i[:, None]).sum(1); lo, hi, md = (at(((c - 1) * p).round().long()) for p in (.01, .99, .5)); d = torch.arange(256, device='cuda')[None]; F = lambda z: torch.where(z >= hi[:, None], c[:, None], torch.where(z < lo[:, None], 0, C.gather(1, z.clamp(0, 255)))); k = ((F(md[:, None] + d) - F(md[:, None] - d - 1)) <= ((c - 1) * .5).round().long()[:, None]).sum(1); e = k.float() * 1.4826; lo, hi, md, sd = (a[:, None] for a in (lo.float(), hi.float(), md.float(), torch.where(e < 1e-6, torch.ones_like(e), e))); g = torch.arange(256, device='cuda').float()[None]; return ((torch.minimum(torch.maximum(g, lo), hi) - md) / sd).contiguous()
@torch.inference_mode()
def side5(v, rev):
    """one side for Reader V5 the way it was done before squares(): kept for checks"""
    d = O.prepare5(v, rev); assert not d['small']
    if not d['P']: return None
    odd = {i: torch.from_numpy(I.normalise(d['s'][:, y:y + T, x:x + T])).cuda()[None] for i in d['odd'] for y, x in [d['P'][i]]}; torch.cuda.current_stream().synchronize(); return d['v'].contiguous(), d['P'], d['L'].contiguous(), odd
@torch.inference_mode()
def sides3(v, M):
    """Reader V3's layers, papyrus, squares and shades the way it was done before squares(): for windows smaller than a square, which it fills up with nothing, and for checks"""
    d = O.prepare3(v, M); t, Mt, K = d['t3'], d['M3'], d['K']
    if not K: return None
    lo, hi, md, sd = (a[:, None] for a in d['st']); g = torch.arange(256, device='cuda').float()[None]; l = ((torch.minimum(torch.maximum(g, lo), hi) - md) / sd).contiguous(); torch.cuda.current_stream().synchronize(); return t, Mt.to(torch.uint8).contiguous(), K, l
def npz(p, **a):
    """as np.savez_compressed, packed three times quicker (a little larger); np.load reads the same numbers"""
    with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, x in a.items():
            with z.open(k + '.npy', 'w', force_zip64=True) as f: np.lib.format.write_array(f, np.ascontiguousarray(x), allow_pickle=False)
def pictures(y, M, sixteen=False):
    """the ink of one side (whole size, on the card) as the bytes that are saved, a quarter of the size; the same as both5.png"""
    H, W = y.shape
    if H % 4 or W % 4: a, m = y.cpu().numpy(), M.cpu().numpy() > 0; a = a * m; q = lambda b: cv2.resize(b, (W // 4, H // 4), interpolation=cv2.INTER_AREA); return q((a * 254 + m).clip(0, 255).astype('u1')), q((a * 65535).clip(0, 65535).astype('u2')) if sixteen else None
    b = torch.empty((H // 4, W // 4), dtype=torch.uint8, device='cuda'); d = torch.empty((H // 4, W // 4), dtype=torch.uint16, device='cuda') if sixteen else None; ok(lib().smallx(torch.cuda.current_stream().cuda_stream, H, W, ptr(y), ptr(M), ptr(b), ptr(d))); return b.cpu().numpy(), d.cpu().numpy() if sixteen else None
def load(w5='/w/reader-v5.pt', begun=[]):
    """both networks on the card and set up, by two threads of their own. May be called early, while other things are made ready; run() then takes what is there"""
    if not begun:
        took = {}; p = ThreadPoolExecutor(2); quick10.fetch(w5, os.environ['READER3'])
        def lap(k, t): took[k] = round(time.time() - t, 2); return time.time()
        def flat(): quick10.wait(); t = time.time(); m = planar(os.environ['READER3']); lap('V3 loaded', t); return m
        def deep(q):
            quick10.wait(); t = time.time()
            with torch.inference_mode(): m = load_reader(w5); t = lap('V5 loaded', t); n = ten.Ten(m); t = lap('V5 set up', t); k = q.result(); t = lap('waited for V3', t); k = ten.Planar(k, half=True); lap('V3 set up', t); return m, n, k, took
        begun.append(p.submit(deep, p.submit(flat)))
    return begun
def sizes():
    """squares at a time for V5 and V3, lines, pieces ahead: what the card holds"""
    return (16, 32, 2, 4) if torch.cuda.get_device_properties(0).total_memory > 6e10 else (4, 8, 1, 2)
@torch.inference_mode()
def run(files, inp, out5, out3, w5='/w/reader-v5.pt', nb5=None, nb3=None, ns=None, ahead=None, threads=4, look=None, change=None, only=(5, 3), sixteen=False, wrap=None, layers=None, leave=None, twins=True):
    """draws files; -> times, squares, and which squares were drawn again by today's program. twins: True, or twins(f) -> the places (top, left) of the squares that another window may hold too, so that only these are compared. look(f): after a piece is saved. change(f, v): other layers, for tests. sixteen: also 16-bit pictures, for comparisons. wrap(kind, f): another reader function, for tests. layers, leave: see above"""
    t0 = time.time(); net = load(w5); quick10.wait(); a = sizes(); nb5, nb3, ns, ahead = (x or y for x, y in zip((nb5, nb3, ns, ahead), a)); lib(); clock = collections.Counter(); start = {}; s = torch.sigmoid; Q, side = ([torch.cuda.Stream(priority=-1) for _ in range(n)] for n in (ahead, 3)); todo = iter(enumerate(files)); W, G = collections.deque(), collections.deque(); count = collections.Counter(); NAMES = 'V5 front', 'V5 back', 'V3 front', 'V3 back'; win5, win3 = torch.from_numpy(I._window()), window3(); ws = [steps(win5)] * 2 + [steps(win3)] * 2; twins and twins10.weights(21); torch.cuda.synchronize()          # (the random numbers for the names are there before two pieces want them at once; Q and side: many small steps, each of which would otherwise wait behind the readers' long ones)
    def lap(k, l=[t0]): t = time.time(); start[k] = round(t - l[0], 2); l[0] = t
    def ready(i, f):
        with torch.inference_mode(), torch.cuda.stream(Q[i % ahead]):
            t = time.time(); b = None if layers else open(inp + f, 'rb').read(); u = time.time(); clock['reading files'] += u - t; v = layers(f) if layers else U.vol(b)[1]; v = (change(f, v) if change else v).contiguous(); m = (v[len(v) // 2] > 0).to(torch.uint8).contiguous(); clock['layers'] += time.time() - u; u = time.time(); small = min(v.shape[1:]) < T
            if small: x = v.cpu().numpy(); count['small windows'] += 1; p = ([Small(x, r) for r in (False, True)] if 5 in only and x.any() else [None] * 2) + ([Side(b[0], b[1], b[2], b[3], {}, 1, 16 * r, 1 - 2 * r) for r in (0, 1)] if 3 in only and (b := sides3(v, x[len(x) // 2] > 0)) else [None] * 2)
            else: p = squares(v, m, 5 in only, 3 in only)
            for z, w, nm in zip(p, ws, NAMES):
                if z and leave: z.leave(leave(f, nm, z) or {}, w)
            near = [] if small or not twins else twins(f) if callable(twins) else [yx for z in p if z for yx in z.yx.tolist()]
            if near:
                K = twins10.rim(v, near)
                for z, nm in zip(p, NAMES):
                    if z: z.names = twins10.names(z, nm, K)
            e = Q[i % ahead].record_event(); clock['choosing squares, brightness'] += time.time() - u
            for z, d in zip(p, (21, 21, 17, 17)):
                if z: z.ready, z.D = e, d; z.ev['ready'] = e
            return f, m.shape, int(m.sum()), m, p
    def keep(f, shape, n, M, p, stream):
        redrawn, times = [], {}
        with torch.inference_mode(), torch.cuda.stream(stream):
            t = time.time(); h, w = shape; o = out5 + f[3:-4] + TAG5; k = out3 + f[3:-4] + TAG3; [os.makedirs(os.path.dirname(x), exist_ok=True) for x in (o, k)]; y = []
            for z, l, g, nm in zip(p, (A, A, B, B), (old.v5, old.v5, old.v3, old.v3), NAMES):
                if z is None: y.append(torch.zeros((2, h, w), device='cuda')); continue
                a, bad = (old.slab(z), []) if isinstance(z, Small) else z.map(g, l.w); y.append(a[:, :h, :w].contiguous()); redrawn.extend((f, nm, *b) for b in bad)
            times['waiting for the last squares of a map'] = time.time() - t; t = time.time(); q = [pictures(a[0], M, sixteen) for a in y]; dz = [a[1][::4, ::4].half().cpu().numpy() for a in y[:2]]; del y
        times['pictures from the card'] = time.time() - t; t = time.time()
        if A: npz(o + 'dz.npz', fwd=dz[0], rev=dz[1])
        for name, b in zip([o + 'fwd', o + 'rev', k + 'fwd', k + 'rev'], q):
            if (A if name[:len(o)] == o else B) is None: continue
            if not cv2.imwrite(name + '.png', b[0]):
                raise OSError(f'could not write {name}.png')
            if sixteen and not cv2.imwrite(name + '_16.png', b[1]):
                raise OSError(f'could not write {name}_16.png')
        times['writing files'] = time.time() - t
        if look: look(f)
        return (f, round(time.time() - t1, 1)), redrawn, times
    def more():
        while len(W) < ahead:
            n = next(todo, None)
            if n is None: return
            W.append(pool.submit(ready, *n))
    def ship():
        while G and all(z is None or z.left == 0 for z in G[0][4]):
            saves.submit(*G.popleft())

    with ThreadPoolExecutor(threads) as pool, SaveQueue(keep, side) as saves:
        run.pools = pool, saves.pool
        more()  # open the first pieces while the readers get ready
        m5, n5, n3, took = net.pop().result(); lap('waited for the readers'); start['readers'] = took; old = Today(m5)
        def f5(x): a, b, o = n5(x); o = o + broken(a, b).to(o.dtype); return torch.where((o == 0).view(-1, 1, 1), torch.stack([s(a[:, 0]), b[:, 0]]), 0.).contiguous(), o
        def f3(x): a, o = n3(x); o = o + broken(a).to(o.dtype); return torch.where((o == 0).view(-1, 1, 1), s(a)[:, 0], 0.)[None].contiguous(), o
        if wrap: f5, f3 = wrap(5, f5), wrap(3, f3)
        A = Line(f5, 21, 2, win5, nb5, ns) if 5 in only else None; lap('V5 recorded'); B = Line(f3, 17, 1, win3, nb3, ns) if 3 in only else None; lap('V3 recorded'); t1 = time.time(); run.last = n5, n3, A, B
        while W:
            t = time.time(); f, shape, n, M, p = W.popleft().result(); more(); clock['run waits for a piece'] += time.time() - t; G.append((f, shape, n, M, p)); t = time.time(); count['papyrus px'] += n
            for z, l, nm in zip(p, (A, A, B, B), ('v5', 'v5', 'v3', 'v3')):
                if z: count[nm] += z.left; count[nm + ' left out'] += len(z.yx) - z.left; [l.add(z, i) for i in z.draw]
            clock['handing over (waits for the card)'] += time.time() - t; del p; ship()
        for line in (A, B):
            if line: line.go()
        torch.cuda.synchronize()
        clock['card empty at the end'] = round(time.time() - t1, 2)
        ship()
        assert not G
    out, redrawn = [], []
    for piece, bad, times in saves.results:
        out.append(piece)
        redrawn.extend(bad)
        clock.update(times)
    clock['run waits for a saved map'] = saves.wait_time
    run.end = time.time(); return dict(ready=round(t1 - t0, 1), start=start, drawing=round(time.time() - t1, 1), pieces=out, clock={k: round(x, 2) for k, x in clock.items()}, squares=dict(count), batches=[l.batches if l else 0 for l in (A, B)], twins=[l.known.twice if l else 0 for l in (A, B)], redrawn=redrawn, nb=[nb5, nb3, ns, ahead], gb=round(torch.cuda.max_memory_reserved() / 1e9, 1))
