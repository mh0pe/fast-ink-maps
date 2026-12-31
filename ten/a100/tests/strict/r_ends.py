"""stem80, pos80 and tail80 on the checking stand-in, with the lane's own references: python r_ends.py stem|pos|tail dir lib first last"""
import sys, os, ctypes, io, contextlib, random; sys.path.insert(0, os.path.abspath(sys.argv[2])); import torch; torch.set_num_threads(1); import t_down80 as T
kind, lib, a, b = sys.argv[1], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); L = ctypes.CDLL(os.path.abspath(lib)); buf = ctypes.create_string_buffer(20000); rules = {}; bad = 0
if kind == 'stem': import t_stem80 as M; M.setup(L)
elif kind == 'pos': import t_pos80 as M; M.setup(L)
else: import t_focus as M
for s in range(a, b):
    r = random.Random(s); g = lambda *n: r.choice(n); U = g(1, 1, 1, 2, 3, 5); L.set_units(U); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s, 100 + s)); L.emu_ways(*mode); T.bad = 0; M.bad = 0; o = io.StringIO(); h = g(0, 1)
    with contextlib.redirect_stdout(o):
        if kind == 'stem':
            w = g('one', 'one', 'one', 'place', 'batch', 'loud'); A = (h, g(17, 18, 19, 20, 21, 22), 2 * g(1, 2, 3, 4, 5, 8), 16 * g(1, 1, 2, 3))
            if w == 'one': M.one(L, *A, g(1, 2, 3), 0, s)
            elif w == 'place': M.place(L, *A, 'cpu', None, 3)
            elif w == 'batch': M.batch(L, *A, 'cpu', None, (1, 2, 3))
            else: M.loud(L, *A[:1], max(A[1], 18), 8, 16, 'cpu', None)
        elif kind == 'pos':
            w = g('one', 'one', 'same'); A = (h, g(1, 2, 3), g(1, 2, 4, 8, 16, 32, 64))
            if w == 'one': M.one(L, *A, 0, s, k=g(1., 1., 30.))
            else: M.same(L, h)
        else:
            w = g('one', 'one', 'place'); A = (bool(h), g(1, 2), g(1, 2))
            if w == 'one': M.one(L, *A, seed=s)
            else: M.place(L, bool(h), 2)
    L.st_report(buf, 20000)
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
    if T.bad or M.bad: bad += 1; print('BAD', s, 'units', U, mode, w, A, o.getvalue().strip()[:430], flush=True)
print(f'{kind}80: {b - a} runs, {bad} bad', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
