"""Reader V5 and Reader V3 in one run: every piece is opened once, both readers draw front and back, reading and saving run beside the card. Same bytes as v5-pack and v3-maps.
both.run(files, inp, out5, out3): files like '/in/wide/x.vol' under inp. The layers are unpacked on the card (card_unpack.py). Needs v5_graphs2_t.py (V5, recorded) and Reader V3's code (villa) and weights."""
import os, sys, io, json, time, types, contextlib, collections, numpy as np, cv2, torch, numcodecs
from concurrent.futures import ThreadPoolExecutor
import v5_graphs2_t as S, card_unpack as U, v5_last as N5
T, ST, NL, NEED = 384, 192, 17, .08
def load3():
    v = types.ModuleType('vesuvius'); v.__path__ = [os.environ['VILLA'] + '/vesuvius']; sys.modules['vesuvius'] = v; sys.path.insert(0, os.environ['VILLA'])
    from vesuvius.ink_detection.models.model import make_model; from vesuvius.ink_detection.config import InkConfig; 
    d = torch.load(os.environ['READER3'], map_location='cpu', weights_only=True)
    with contextlib.redirect_stdout(io.StringIO()): m = make_model(InkConfig.from_mapping(d['config']))
    m.load_state_dict({a.removeprefix('module.'): b for a, b in d['model'].items()}); return m.cuda().eval()
class V3:
    """V3's step for two squares, recorded once per stream and replayed"""
    @torch.inference_mode()
    def __init__(s, m, ns=4):
        s.m = m; s.L = []; w = torch.hann_window(T, periodic=False); s.w = (w[:, None] * w[None]).clamp_min(1e-3).cuda()
        for _ in range(ns):
            q = torch.cuda.Stream(); x = torch.randn((2, 1, NL, T, T), device='cuda')
            with torch.cuda.stream(q): [s.f(x) for _ in range(2)]
            torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=q): y = s.f(x)
            s.L.append((q, x, g, y))
        torch.cuda.synchronize()
    def f(s, x):
        with torch.autocast('cuda', dtype=torch.float16): y = s.m(x)
        y = y['ink'] if isinstance(y, dict) else y; y = y[0] if isinstance(y, (list, tuple)) else y
        return torch.nn.functional.interpolate(y.float().reshape(len(x), 1, *y.shape[-2:]), size=(T, T), mode='bilinear', align_corners=False).sigmoid()[:, 0]
    @torch.inference_mode()
    def go(s, d, rev):
        """hands one side to the card -> map on the card"""
        t, Mt, K, (lo, hi, md, sd) = d['t3'], d['M3'], d['K'], d['st'] or (None,) * 4; t = t.flip(0) if rev else t; o = torch.zeros(Mt.shape, device='cuda'); n = torch.zeros(Mt.shape, device='cuda'); main = torch.cuda.current_stream()
        for l in s.L: l[0].wait_stream(main)
        for i in range(0, len(K), 2):
            k = K[i:i + 2]; q, x0, g, y0 = s.L[i // 2 % len(s.L)]
            def step():
                v = lambda a: a[i:i + 2, None, None, None]; b = torch.stack([t[:, y:y + T, x:x + T] for y, x in k]).float(); c = torch.stack([Mt[y:y + T, x:x + T] for y, x in k])[:, None]; f = torch.where(c, (torch.minimum(torch.maximum(b, v(lo)), v(hi)) - v(md)) / v(sd), 0.)[:, None]
                if len(k) < 2: return s.f(f)
                x0.copy_(f); g.replay(); return y0.clone()
            with torch.cuda.stream(q): p = S.whole(step)
            main.wait_stream(q); p.record_stream(main)
            for (y, x), z in zip(k, p): o[y:y + T, x:x + T] += z * s.w; n[y:y + T, x:x + T] += s.w
        return o / n.clamp_min(1e-6)
@torch.inference_mode()
def prepare5(v, rev):
    """S.prepare for layers that already lie on the card"""
    I = S.I; nl, h, w = v.shape
    if min(h, w) < T or nl != 21: return S.prepare(v.cpu().numpy(), rev)
    v = v.flip(0) if rev else v; hit = (v != 0).any(0); P = [(y, x) for y in I._starts(h, ST) for x in I._starts(w, ST)]; ok = torch.stack([hit[y:y + T, x:x + T].any() for y, x in P]).cpu().numpy(); P = [p for p, o in zip(P, ok) if o]; d = dict(s=None, h=h, w=w, P=P, small=False)
    if not P: return d
    L = [S._table(c) for c in S._counts(v, P, T)]; d['odd'] = {i for i, l in enumerate(L) if l is None}; d['v'] = v; d['win'] = torch.from_numpy(I._window()).cuda(); d['s'] = v.cpu().numpy() if d['odd'] else None
    d['L'] = torch.from_numpy(np.stack([np.zeros(256, np.float32) if l is None else l for l in L])).cuda(); torch.cuda.current_stream().synchronize(); return d
@torch.inference_mode()
def prepare3(v, M):
    """V3's squares, papyrus only, and their brightness (whole numbers, from counts); v on the card, M the papyrus as a numpy array"""
    nl, h, w = v.shape; H, X = max(h, T), max(w, T); a = nl // 2 - NL // 2; t = torch.zeros((NL, H, X), dtype=torch.uint8, device='cuda'); t[:, :h, :w] = v[a:a + NL]; P = np.zeros((H, X), bool); P[:h, :w] = M; ax = lambda n: sorted({*range(0, n - T + 1, ST), n - T})
    K = [(y, x) for y in ax(H) for x in ax(X) if P[y:y + T, x:x + T].mean() > NEED]; Mt = torch.from_numpy(P).cuda(); st = None
    if K:
        C = torch.stack([torch.bincount(torch.where(Mt[y:y + T, x:x + T][None], t[:, y:y + T, x:x + T].int(), 256).reshape(-1), minlength=257)[:256] for y, x in K]).cumsum(1); c = C[:, -1].clamp_min(1); at = lambda i: (C <= i[:, None]).sum(1); lo, hi, md = (at(((c - 1) * p).round().long()) for p in (.01, .99, .5))
        d = torch.arange(256, device='cuda')[None]; F = lambda z: torch.where(z >= hi[:, None], c[:, None], torch.where(z < lo[:, None], 0, C.gather(1, z.clamp(0, 255)))); m = ((F(md[:, None] + d) - F(md[:, None] - d - 1)) <= ((c - 1) * .5).round().long()[:, None]).sum(1)
        e = m.float() * 1.4826; st = (lo.float(), hi.float(), md.float(), torch.where(e < 1e-6, torch.ones_like(e), e))
    torch.cuda.current_stream().synchronize(); return dict(t3=t, M3=Mt, K=K, st=st)
def png(p, a, M): assert cv2.imwrite(p, cv2.resize((a * 254 + M).clip(0, 255).astype('u1'), (a.shape[1] // 4, a.shape[0] // 4), interpolation=cv2.INTER_AREA))
def run(files, inp, out5, out3, w5='/w/reader-v5.pt', ahead=4, threads=4, look=None):
    """[(file, seconds since the start when its card work was done)], times"""
    t0 = time.time(); m5 = S.load(w5); assert S.MODE == 3, 'the fast step was not switched on'; run.v5 = os.environ.get('V5LAST') != '0' and N5.use(m5); g5 = S.Graphs(m5, ns=4); g3 = V3(load3()); run.last = m5, g5, g3; torch.cuda.synchronize(); t1 = time.time(); clock = collections.Counter()
    pool, fetch = ThreadPoolExecutor(threads), ThreadPoolExecutor(2); Q = [torch.cuda.Stream() for _ in range(ahead)]; side = [torch.cuda.Stream() for _ in range(2)]; W, D = collections.deque(), collections.deque(); todo = iter(enumerate(files)); main = torch.cuda.current_stream(); R = []
    def ready(i, f):
        with torch.cuda.stream(Q[i % ahead]): t = time.time(); b = open(inp + f, 'rb').read(); u = time.time(); v = U.vol(b)[1]; clock['reading a file'] += u - t; clock['unpacking'] += time.time() - u; M = (v[len(v) // 2] > 0).cpu().numpy(); return f, v, M, prepare5(v, False), prepare5(v, True), prepare3(v, M)
    def keep(f, v, M, ds, d3, r5, r3, e, i):                  # ds and d3 stay alive until the card is done with them: dropped earlier, the next piece writes over them
        e.synchronize(); h, w = M.shape; o = out5 + f[3:-4] + '__v5r1b__'; k = out3 + f[3:-4] + '__v3b__'; [os.makedirs(os.path.dirname(x), exist_ok=True) for x in (o, k)]; a = []
        with torch.cuda.stream(side[i % 2]):
            for rev, d, r in zip((False, True), ds, r5): r = r.cpu().numpy() if r is not None else S.I.read_slab(m5, v.cpu().numpy(), reverse=rev, overlap=.5, batch_size=2) if d['small'] else np.zeros((2, h, w), 'f4'); a.append(r)
            b = [(r.cpu().numpy())[:h, :w] * M for r in r3]
        np.savez_compressed(o + 'dz.npz', fwd=a[0][1][::4, ::4].astype('f2'), rev=a[1][1][::4, ::4].astype('f2'))
        for t, x, y in zip(('fwd', 'rev'), a, b): png(o + t + '.png', x[0] * M, M); png(k + t + '.png', y, M)
        if look: look(f)                                       # a check of the saved maps; an error here ends the run
        return f, round(time.time() - t1, 1)
    def more():
        while len(W) < ahead:
            n = next(todo, None)
            if n is None: return
            W.append(pool.submit(ready, *n))
    more(); i = 0
    while W:
        t = time.time(); f, v, M, a, b, c = W.popleft().result(); more(); clock['waiting for a piece'] += time.time() - t; t = time.time(); r5 = [None if d['small'] or not d['P'] else S.go(m5, d, 2, 'cuda', 4, g5) for d in (a, b)]; clock['handing over V5'] += time.time() - t; t = time.time(); r3 = [g3.go(c, z) for z in (False, True)]; clock['handing over V3'] += time.time() - t
        D.append(fetch.submit(keep, f, v, M, (a, b), c, r5, r3, main.record_event(), i)); i += 1
        while len(D) > 2: t = time.time(); R.append(D.popleft().result()); clock['waiting for the card'] += time.time() - t
    while D: R.append(D.popleft().result())
    return dict(v5_last=N5.said if run.v5 else None, ready=round(t1 - t0, 1), drawing=round(time.time() - t1, 1), pieces=R, clock={k: round(x, 1) for k, x in clock.items()}, again=S.whole.again, old_unpacking=dict(U.CPU))
