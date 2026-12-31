"""begin's rise80.cu and mid80.cu on the checking stand-in, with the lane's references: python r_begin3.py rise|mid dir lib first last | odd"""
import sys, os, ctypes, io, contextlib, random; sys.path.insert(0, os.path.abspath(sys.argv[2])); import torch; torch.set_num_threads(1); import t_rise as R
kind, lib, a = sys.argv[1], sys.argv[3], sys.argv[4:]; buf = ctypes.create_string_buffer(20000); rules = {}; bad = 0
if kind == 'mid': import t_mid as M; L = M.load(lib)
else: L = R.load(lib)
def look(s):
    L.st_report(buf, 20000)
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
if a[0] == 'odd':
    for U, W in ((2, (0, 131)), (1, (0, 3))): L.set_units(U); L.emu_ways(*W); R.bad = 0; (M.places(L), M.odd(L)) if kind == 'mid' else (R.places(L), R.odd(L)); bad += R.bad; look(U)
    print(f'{kind} odd: {bad} bad'); [print('  ', v[0], 'x', k[:230]) for k, v in rules.items()]; sys.exit()
for s in range(int(a[0]), int(a[1])):
    r = random.Random(s); g = lambda *n: r.choice(n); U = g(1, 1, 1, 2, 3, 5); L.set_units(U); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s)); L.emu_ways(*mode); R.bad = 0; o = io.StringIO(); h = bool(g(0, 1)); B = g(1, 1, 2, 3, 4)
    with contextlib.redirect_stdout(o):
        if kind == 'mid': w = g(1, 2, 3); A = (h, w, 16 * g(1, 2, 3, 5, 8, 16), B, s); M.level(L, h, w, A[2], B, seed=s, steep=g(1., 1., 60.), out=g(False, False, True))
        else:
            w = g('stats', 'stats', 'join', 'join', 'join', 'bent', 'head')
            if w == 'stats': A = (h, 8 * g(1, 2, 3, 5, 6), 16 * g(1, 2, 3, 4), B, g(1, 2, 4, 8, 16)); R.stats(L, *A, seed=s)
            elif w == 'join': c = g(*R.LEVELS); y = 16 if c[0] == 16 else 8; A = (h, y * g(1, 2, 3), 16 * g(1, 2, 3), c[0], c[1], g(*[k for k in (2, 4, 8, 12, 24, 48) if c[1] % k == 0]), B); R.join(L, *A, Gy=g(1, 2, 4, 8, 16), Gz=g(1, 2, 4, 8, 16), seed=s)
            elif w == 'bent': c = g((24, 12, 12), (256, 16, 16), (48, 16, 16), (96, 16, 8), (256, 64, 256), (24, 24, 24)); A = (h, 4 * g(1, 3, 6, 11), 4 * g(2, 5, 9), *c, B); R.bent(L, *A, seed=s)
            else: A = (h, 4 * g(2, 9, 12), 4 * g(3, 10, 15), B); R.head(L, *A, seed=s)
    look(s)
    if R.bad: bad += 1; print('BAD', s, 'units', U, mode, w, A, o.getvalue().strip()[:430], flush=True)
print(f'{kind}: {int(a[1]) - int(a[0])} runs, {bad} bad', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
