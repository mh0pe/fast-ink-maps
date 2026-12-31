"""start80.cu, samex and turnx (and the older ones) on the checking stand-in: python r_same.py dir lib first last   | nan"""
import sys, os, ctypes, io, contextlib, random; sys.path.insert(0, os.path.abspath(sys.argv[1])); import torch; torch.set_num_threads(1); import t_start as T
N = ctypes.CDLL(os.path.abspath(sys.argv[2])); a = sys.argv[3:]; buf = ctypes.create_string_buffer(20000); rules = {}; bad = 0; MU = os.environ.get('MU'); MU and N.set_mu(int(MU)); told = False; p = T.p; ONLY = os.environ.get('ONLY'); NEW = hasattr(T, 'eights')
if a[0] == 'nan':
    from start80 import same_table, turn_table; T.setup(N); nan, inf = float('nan'), float('inf'); B, H, W = 3, 32, 64; N.set_units(2); N.emu_ways(0, 131)
    for half in (True, False):
        for v, at in ((nan, (0, 0, 0)), (inf, (31, 31, 63)), (-inf, (17, 15, 32)), (nan, (9, 16, 31)), (6e4 if half else 1e18, (3, 0, 63))):
            for sq in (0, 1, 2):
                r = torch.Generator().manual_seed(3); R = lambda *s: torch.randn(s, generator=r); x, z = T.low(R(B, 32, H, W), half), T.low(R(B, 32, H, W), half); blk = lambda t: t.reshape(B, 2, 16, H, W).permute(0, 1, 3, 4, 2).contiguous(); one, no = torch.ones(32), torch.zeros(32); tb = torch.tensor([0, 0, H * W], dtype=torch.int64).expand(B, 32, 3).contiguous(); w = T.low(R(32, 32, 3, 3) * .3, half); w1, w2 = T.low(R(64, 32, 3, 3) * .3, half), T.low(R(64, 32, 2, 2) * .3, half); out = []
                for act, way in ((0, 0), (2, 3)) + (((2, 48),) if NEW else ()):
                    x1 = x.clone(); x1[(sq, *at)] = v; X = T.eights(x1).contiguous() if way & 16 else blk(x1) if way & 1 else x1.permute(0, 2, 3, 1).contiguous(); V = same_table(w).contiguous(); Y = torch.zeros(B * 32 * H * W, dtype=x.dtype); S = torch.zeros((B, 32, 3), dtype=torch.int64); o = torch.zeros(B, dtype=torch.int32); assert N.samex(None, int(half), act, way, B, H, W, 32, 1e-5, p(one), p(no), p(X), p(tb), p(V), p(Y), p(S), 32, p(o)) == 0; out.append((f'same act {act}', o, None))
                for who in (0, 1):
                    x1, z1 = x.clone(), z.clone(); (z1 if who else x1)[(sq, *at)] = v; X, Z = x1.permute(0, 2, 3, 1).contiguous(), blk(z1); V = turn_table(w1, w2).contiguous(); Y = torch.zeros(B * 32 * H * W, dtype=x.dtype); Y1, Y2 = (torch.zeros(B * 64 * H * W // 4, dtype=x.dtype) for _ in (0, 1)); S1, S2 = (torch.zeros((B, 64, 3), dtype=torch.int64) for _ in (0, 1)); o = torch.zeros(B, dtype=torch.int32)
                    assert N.turnx(None, int(half), 0, B, H, W, p(X), p(tb), 32, 1e-5, p(one), p(no), p(Z), p(tb), 32, 1e-5, p(one), p(no), p(V), p(Y), p(Y1), p(S1), 64, p(Y2), p(S2), 64, p(o)) == 0; out.append((f'turn {"r" if who else "x"}', o, None))
                for n, o, _ in out: ok = int(o[sq]) > 0 and int((o > 0).sum()) == 1; bad += not ok; print('ok ' if ok else 'BAD', f'{n} half={int(half)} {v} in square {sq} at {at}: over {o.tolist()}', flush=True) if not ok or MU is None else None
    print(bad, 'BAD'); sys.exit()
for s in range(int(a[0]), int(a[1])):
    r = random.Random(s); g = lambda *n: r.choice(n); U = g(1, 1, 2, 3); N.set_units(U); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s)); N.emu_ways(*mode); T.bad = 0; b = io.StringIO(); k = ONLY or ('same', 'turn', 'same', 'turn', 'spots', 'one', 'depth')[s % 7]; h = g(False, True); N2 = lambda m: g(*[2 ** i for i in range(m + 1)])
    with contextlib.redirect_stdout(b):
        if k == 'same': A = (h, 16 * g(1, 2, 3, 4), 16 * g(1, 2, 3, 4, 5)); kw = dict(act=g(0, 2), way=g(0, 1, 2, 3, 16, 32, 48, 48, 18, 33) if NEW else g(0, 1, 2, 3), G=N2(5), G1=N2(5), B=g(1, 2, 3, 5), big=g(1., 1., 3e4)); kw['big'] = 1. if h and kw['act'] else kw['big']; T.samed(N, *A, seed=s, **kw)
        elif k == 'turn': A = (h, 16 * g(2, 4, 6), 32 * g(1, 2, 3)); kw = dict(G=N2(5), Gr=N2(5), G1=N2(6), G2=N2(6), way=g(0, 1, 4, 5, 8, 9, 12, 13) + (g(0, 16, 64, 80) if NEW else 0), B=g(1, 2, 3, 5), big=g(1., 1., 3e4)); T.turned(N, *A, seed=s, **kw)
        elif k == 'spots': A = (h, 32 * g(1, 2), 32 * g(1, 2)); kw = {}; T.spots(N, *A)
        elif k == 'one': A = (h, 17, g(1, 2, 4, 8, 16), 16 * g(1, 2), 16 * g(1, 2, 3), 2); kw = dict(B=g(1, 2, 3)); T.one(N, *A, seed=s, **kw)
        else: A = (h, 16, 8 * g(1, 2, 3, 4), g(1., 3., 15.)); kw = dict(B=g(1, 2, 3)); T.depth(N, *A, seed=s, **kw)
    N.st_report(buf, 20000)
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
    if MU and rules and not told: told = True; print('RULE', s, ' | '.join(k[:110] for k in rules), flush=True)
    if T.bad: bad += 1; print('BAD', s, 'units', U, mode, k, A, kw, b.getvalue().strip()[:330], flush=True); MU and sys.exit()
print(f'start80 (2): {int(a[1]) - int(a[0])} runs, {bad} bad', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
