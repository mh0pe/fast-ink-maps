"""mid80.cu (midx) on the checking stand-in: python r_mid.py dir lib first last | nan"""
import sys, os, ctypes, io, contextlib, random; sys.path.insert(0, os.path.abspath(sys.argv[1])); import torch; torch.set_num_threads(1); import t_mid80 as M, t_down80 as T
N = M.setup(ctypes.CDLL(os.path.abspath(sys.argv[2]))); a = sys.argv[3:]; buf = ctypes.create_string_buffer(20000); rules = {}; bad = 0; MU = os.environ.get('MU'); MU and N.set_mu(int(MU)); told = False
if a[0] == 'nan':
    N.set_units(2)
    for kd, dil in ((5, 1), (5, 2), (3, 1)):
        for h in (1, 0): N.emu_ways(0, 131); M.far(N, h, kd, dil, 16, 8, 'cpu', None)
    print(T.bad, 'BAD'); sys.exit()
for s in range(int(a[0]), int(a[1])):
    r = random.Random(s); g = lambda *n: r.choice(n); U = g(1, 1, 2, 3, 5); N.set_units(U); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s)); N.emu_ways(*mode); T.bad = 0; b = io.StringIO(); kd, dil = ((5, 1), (5, 2), (3, 1))[s % 3]; h = g(0, 1); nrm = g(0, 1, 1, 1); res = g(0, 1) if nrm else 0; H, W, D, B, Ga = 8 * g(1, 2, 3), 8 * g(1, 2, 3), 7 * g(1, 2, 3), g(1, 2, 3), 2 ** g(0, 1, 2, 3, 3, 4, 5, 6); A = (h, kd, dil, nrm, res, H, W, D, B, Ga)
    with contextlib.redirect_stdout(b):
        if s % 8 == 7: M.place(N, h, kd, dil, 8, 8, 'cpu', None, B=3)
        else: M.one(N, *A, seed=s)
    N.st_report(buf, 20000)
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
    if MU and rules and not told: told = True; print('RULE', s, ' | '.join(q[:110] for q in rules), flush=True)
    if T.bad: bad += 1; print('BAD', s, 'units', U, mode, A, b.getvalue().strip()[:430], flush=True); MU and sys.exit()
print(f'mid80: {int(a[1]) - int(a[0])} runs, {bad} bad', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
