"""does a pass always give the same bytes, also while the other reader runs beside it on the card, as in the drawing run? V5 step by step with checksums of everything the steps hand over (a sum per picture), V3 recorded and running at the same time. Says which step differs first, in which pictures and by how much"""
import sys, os, time, json, collections, torch
import pick80 as K
r = {}
class Watch:
    """stands in for torch.nn.functional inside ten.py, and wraps the steps' own methods: notes a checksum of every answer"""
    def __init__(s, ten): s.on = False; s.log = []; s.F = ten.F; s.ten = ten
    def note(s, name, t):
        if s.on and t is not None: n = t.shape[0]; u = t.contiguous() if not (t.is_contiguous() or t.is_contiguous(memory_format=torch.channels_last) or (t.dim() == 5 and t.is_contiguous(memory_format=torch.channels_last_3d))) else t; f = u.permute(0, *range(2, t.dim()), 1) if t.dim() in (4, 5) and not u.is_contiguous() else u; f = f.reshape(n, -1); d = {2: torch.int16, 4: torch.int32, 8: torch.int64}[f.element_size()]; s.log.append((name, f.contiguous().view(d).sum(1, dtype=torch.int64)))
    def __getattr__(s, k):
        g = getattr(s.F, k)
        if k not in ('conv2d', 'conv3d', 'avg_pool2d', 'interpolate'): return g
        def f(*a, **q): y = g(*a, **q); s.note(k + str(tuple(a[1].shape) if len(a) > 1 and torch.is_tensor(a[1]) else ''), y); return y
        return f
    def wrap(s, obj):
        T = type(obj); D = {}
        def sums(o, P, B, G): return o.book[(P - o.book.data_ptr()) // 8:][:B * G * 3].view(B, -1)
        for k in ('flow', 'gather', 'apply', 'down', 'larger', 'look', 'zpool', 'first', 'start2', 'columns'):
            if not hasattr(T, k): continue
            g = getattr(T, k)
            def f(o, *a, _g=g, _k=k, **q):
                y = _g(o, *a, **q)
                if s.on and not (_k == 'apply' and q.get('out') is not None):            # (a picture of which this step writes only some channels says nothing yet)
                    for j, t in enumerate(y if isinstance(y, tuple) else (y,)):
                        if torch.is_tensor(t): s.note(f'{_k}.{j}', t)
                        elif hasattr(t, 't'): s.note(f'{_k}.{j} {tuple(t.t.shape)}', t.t)
                        elif isinstance(t, int) and o.book.data_ptr() <= t < o.book.data_ptr() + o.book.numel() * 8 and _k in ('flow', 'gather', 'down', 'look', 'start2'): B = {'flow': 0, 'gather': 0, 'down': 0}.get(_k, 0) or getattr(a[1 if _k == 'flow' else 0], 'B', None) or len(a[0]); s.note(f'{_k}.{j} averages', sums(o, t, B, 1))
                return y
            D[k] = f
        obj.__class__ = type(T.__name__ + 'Watched', (T,), D); return obj
@torch.inference_mode()
def main(n=60, seconds=50, beside=True, nb5=16, nb3=32):
    K.main.__wrapped__ if hasattr(K.main, '__wrapped__') else None
    import ten, both6 as N; from reader_v5.network import load_reader; T0 = time.time(); q = torch.load(K.D + 'squares.pt'); x5, x3 = (torch.cat([q[k]] * 8)[:m].cuda() for k, m in (('v5', nb5), ('v3', nb3))); m = load_reader(K.W + 'reader-v5.pt'); r['card'] = torch.cuda.get_device_name()
    b = ten.Planar(N.planar(os.environ['READER3']), half=True); s3 = torch.cuda.Stream()
    with torch.cuda.stream(s3): b(x3); b(x3)
    torch.cuda.synchronize(); g3 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g3, stream=s3): y3 = b(x3)
    w = Watch(ten); ten.F = w; a = ten.Ten(m, half=True); w.wrap(a); w.wrap(a.p); s5 = torch.cuda.Stream(); base = None; out = []; first = collections.Counter(); r['ready'] = round(time.time() - T0, 1); t0 = time.time(); k = 0; y0 = None; keep3 = None
    while k < n and time.time() - t0 < seconds:
        if beside:
            with torch.cuda.stream(s3): g3.replay(); z3 = y3[0].clone()
        w.on, w.log = True, []
        with torch.cuda.stream(s5): Z = a(x5); w.note('ink', Z[0]); w.note('offset', Z[1])
        s5.synchronize(); s3.synchronize(); names = [x[0] for x in w.log]; L = [x[1].cpu() for x in w.log]
        if beside:
            if keep3 is None: keep3 = z3.clone()
            elif not torch.equal(keep3, z3): r['V3 differs'] = r.get('V3 differs', 0) + 1; r.setdefault('V3 most', float((keep3 - z3).abs().max()))
        if base is None: base, bn, y0 = L, names, Z[0].clone()
        else:
            assert names == bn, 'another list of steps'
            bad = [(j, (u != v).nonzero()[:, 0].tolist()) for j, (u, v) in enumerate(zip(base, L)) if not torch.equal(u, v)]
            if bad: j, p = bad[0]; first[names[j]] += 1; out.append(dict(passe=k, step=j, name=names[j], pictures=p[:20], of=len(base[j]), after=[(names[x], len(y)) for x, y in bad[1:4]], steps_differ=len(bad), ink=float((Z[0] - y0).abs().max())))
        k += 1
    r.update(passes=k, seconds=round(time.time() - t0, 1), steps=len(bn), differ=len(out), first=first.most_common(12), examples=out[:8], over=Z[2].tolist()); return r
if __name__ == '__main__': a = sys.argv[1:]; print(json.dumps(main(**{k: int(v) for k, v in (x.split('=') for x in a)}), indent=1, default=str))
