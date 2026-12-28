"""Reader V5 and Reader V3 in one run, rewritten (free5.py). As both5.py: every piece is opened once, both readers draw front and back. New: squares of all sides and pieces share one line, NB at a time, so a batch is always full; every map is a sum of whole numbers, so the order of squares and streams changes nothing.
both6.run(files, inp, out5, out3, nb5=8, nb3=16)      files like '/in/wide/x.vol' under inp"""
import os, sys, json, time, collections, ctypes, numpy as np, cv2, torch
from concurrent.futures import ThreadPoolExecutor
import both5 as O, card_unpack as U, free5 as R
from reader_v5 import infer as I
from reader_v5.network import load_reader, PlanarReader
T = 384
def planar(path):
    """Reader V3's weights in the shape free5.Planar reads"""
    d = torch.load(path, map_location='cpu', weights_only=True)['model']; m = PlanarReader(); m.load_state_dict({k.removeprefix('module.'): v for k, v in d.items() if 'all_modules' not in k}, strict=True); return m.float().eval().cuda()
def steps(w, up=2. ** 34): return torch.round(w.double().cuda() * up).long().contiguous()
class Line:
    """one reader: squares wait until NB are there, then go to the next stream's recorded step"""
    @torch.inference_mode()
    def __init__(s, f, depth, maps, win, nb, ns):
        s.nb, s.nm, s.w, s.L, s.wait, s.k = nb, maps, steps(win), [], [], 0; s.batches = 0
        for _ in range(ns):
            q = torch.cuda.Stream(); x = torch.randn((nb, 1, depth, T, T), device='cuda')
            with torch.cuda.stream(q): [f(x) for _ in range(2)]
            torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=q): y = f(x)
            s.L.append((q, x, g, y))
        torch.cuda.synchronize(); s.D = depth
    def add(s, side, i): s.wait.append((side, i)); len(s.wait) == s.nb and s.go()
    def go(s):
        """hands the waiting squares over; a batch that is not full (only the last one) leaves old squares in the empty places, which are not laid down"""
        if not s.wait: return
        J, s.wait = s.wait, []; q, x, g, y = s.L[s.k % len(s.L)]; s.k += 1; s.batches += 1; l = R.lib(); c = q.cuda_stream; i = 0; T2 = T * T; runs = []
        while i < len(J): side = J[i][0]; j = next((k for k in range(i, len(J)) if J[k][0] is not side), len(J)); runs.append((side, i, j)); i = j
        for side, a, b in runs:
            if side.ready not in side.seen.setdefault(id(q), []): q.wait_event(side.ready); side.seen[id(q)].append(side.ready)
            n = [k for _, k in J[a:b]]; yx = np.ascontiguousarray(side.yx[n], np.int32); assert n == list(range(n[0], n[0] + len(n)))
            e = l.cutx(c, b - a, side.v.data_ptr(), side.M.data_ptr() if side.M is not None else None, side.H, side.W, yx.ctypes.data, side.z0, side.zs, s.D, T, side.L[n[0]].data_ptr(), x[a].data_ptr()); assert e == 0, e
        with torch.cuda.stream(q):
            for side, a, b in runs:
                for k in range(a, b):
                    if J[k][1] in side.odd: x[k].copy_(side.odd[J[k][1]])
            g.replay()
        for side, a, b in runs:
            yx = np.ascontiguousarray(side.yx[[k for _, k in J[a:b]]], np.int32); e = l.layx(c, b - a, s.nm, side.H, side.W, yx.ctypes.data, T, y.data_ptr() + a * T2 * 4, s.nb * T2, s.w.data_ptr(), side.O.data_ptr(), side.S.data_ptr()); assert e == 0, e
            side.left -= b - a; side.ev[id(q)] = q.record_event()
class Side:
    """one side of one piece for one reader"""
    def __init__(s, v, M, yx, L, odd, nm, z0, zs, ready): s.v, s.M, s.L, s.odd, s.nm, s.z0, s.zs, s.ready = v, M, L, odd, nm, z0, zs, ready; s.H, s.W = v.shape[-2:]; s.yx = np.array(yx, np.int32).reshape(-1, 2); s.left = len(yx); s.O = torch.zeros((nm, s.H, s.W), dtype=torch.int64, device='cuda'); s.S = torch.zeros((s.H, s.W), dtype=torch.int64, device='cuda'); s.seen, s.ev = {}, {}
    @torch.inference_mode()
    def map(s):
        """the finished map as floats, after every stream that worked on it"""
        q = torch.cuda.current_stream(); [q.wait_event(e) for e in s.ev.values()]; y = torch.empty((s.nm, s.H, s.W), device='cuda'); e = R.lib().donex(q.cuda_stream, s.nm, s.H * s.W, s.O.data_ptr(), s.S.data_ptr(), y.data_ptr()); assert e == 0, e; return y
@torch.inference_mode()
def side5(v, rev):
    d = O.prepare5(v, rev); assert not d['small'], 'smaller than one square: draw it with the released program'
    if not d['P']: return None
    odd = {i: torch.from_numpy(I.normalise(d['s'][:, y:y + T, x:x + T])).cuda()[None] for i in d['odd'] for y, x in [d['P'][i]]}; torch.cuda.current_stream().synchronize(); return d['v'].contiguous(), d['P'], d['L'].contiguous(), odd
@torch.inference_mode()
def sides3(v, M):
    d = O.prepare3(v, M); t, Mt, K = d['t3'], d['M3'], d['K']
    if not K: return None
    lo, hi, md, sd = (a[:, None] for a in d['st']); g = torch.arange(256, device='cuda').float()[None]; L = ((torch.minimum(torch.maximum(g, lo), hi) - md) / sd).contiguous(); torch.cuda.current_stream().synchronize(); return t, Mt.to(torch.uint8).contiguous(), K, L
@torch.inference_mode()
def run(files, inp, out5, out3, w5='/w/reader-v5.pt', nb5=8, nb3=16, ns=2, ahead=4, threads=4, look=None, change=None, only=(5, 3)):
    t0 = time.time(); s = torch.sigmoid; n5 = R.Free(load_reader(w5)); n3 = R.Planar(planar(os.environ['READER3']), half=True); W5 = torch.from_numpy(I._window()); w = torch.hann_window(T, periodic=False); W3 = (w[:, None] * w[None]).clamp_min(1e-3)
    def f5(x): a, b = n5(x); return torch.stack([s(a[:, 0]), b[:, 0]])
    A = Line(f5, 21, 2, W5, nb5, ns) if 5 in only else None; B = Line(lambda x: s(n3(x))[:, 0][None], 17, 1, W3, nb3, ns) if 3 in only else None; t1 = time.time(); clock = collections.Counter(); pool, fetch = ThreadPoolExecutor(threads), ThreadPoolExecutor(2); Q = [torch.cuda.Stream() for _ in range(ahead)]; side = [torch.cuda.Stream() for _ in range(2)]; todo = iter(enumerate(files)); W, D, G = collections.deque(), collections.deque(), collections.deque(); out = []; run.last = n5, n3, A, B; count = collections.Counter()
    def ready(i, f):
        with torch.cuda.stream(Q[i % ahead]):
            v = U.vol(open(inp + f, 'rb').read())[1]; v = change(f, v) if change else v; M = (v[len(v) // 2] > 0).cpu().numpy(); a = [side5(v, r) for r in (False, True)] if A else [None] * 2; b = sides3(v, M) if B else None
            p = [Side(z[0], None, z[1], z[2], z[3], 2, 0, 1, None) if z else None for z in a] + [Side(b[0], b[1], b[2], b[3], {}, 1, 0 if not r else len(b[0]) - 1, -1 if r else 1, None) if b else None for r in (False, True)]; e = Q[i % ahead].record_event()
            for z in p:
                if z: z.ready = e
            return f, M, p
    def keep(f, M, p, i):
        h, w = M.shape
        with torch.cuda.stream(side[i % 2]): a = [z.map().cpu().numpy() if z else None for z in p]
        o = out5 + f[3:-4] + '__v5r1f__'; k = out3 + f[3:-4] + '__v3f__'; [os.makedirs(os.path.dirname(x), exist_ok=True) for x in (o, k)]; zero = np.zeros((2, h, w), 'f4'); a = [zero if x is None else x[:, :h, :w] for x in a]
        if A: np.savez_compressed(o + 'dz.npz', fwd=a[0][1][::4, ::4].astype('f2'), rev=a[1][1][::4, ::4].astype('f2')); [O.png(o + t + '.png', x[0] * M, M) for t, x in zip(('fwd', 'rev'), a)]
        if B: [O.png(k + t + '.png', x[0] * M, M) for t, x in zip(('fwd', 'rev'), a[2:])]
        if look: look(f)
        return f, round(time.time() - t1, 1)
    def more():
        while len(W) < ahead:
            n = next(todo, None)
            if n is None: return
            W.append(pool.submit(ready, *n))
    def ship(all_=False):
        while G and all(z is None or z.left == 0 for z in G[0][2]): D.append(fetch.submit(keep, *G.popleft(), len(D)))
        while len(D) > (0 if all_ else 3): t = time.time(); out.append(D.popleft().result()); clock['waiting for a map'] += time.time() - t
    more()
    while W:
        t = time.time(); f, M, p = W.popleft().result(); more(); clock['waiting for a piece'] += time.time() - t; G.append((f, M, p)); t = time.time(); count['papyrus px'] += int(M.sum())
        for z, l, nm in zip(p, (A, A, B, B), ('v5', 'v5', 'v3', 'v3')):
            if z: count[nm] += z.left; [l.add(z, i) for i in range(z.left)]
        clock['handing over'] += time.time() - t; ship()
    [l.go() for l in (A, B) if l]; ship(True); assert not G; return dict(ready=round(t1 - t0, 1), drawing=round(time.time() - t1, 1), pieces=out, clock={k: round(x, 1) for k, x in clock.items()}, squares=dict(count), batches=[l.batches if l else 0 for l in (A, B)], too_large=int(n5.over) + int(n3.over), nb=[nb5, nb3, ns])
