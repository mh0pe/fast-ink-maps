"""begin80.cu, second delivery (fallx, pickx) on the checking stand-in: python r_begin2.py dir lib first last [kind]  | odd"""
import sys, os, ctypes, io, contextlib, random; sys.path.insert(0, os.path.abspath(sys.argv[1])); import torch; torch.set_num_threads(1); import t80 as T
N = T.load(sys.argv[2]); a = sys.argv[3:]; buf = ctypes.create_string_buffer(20000); rules = {}; bad = 0; MU = os.environ.get('MU'); MU and N.set_mu(int(MU)); told = False
if a[0] == 'odd': N.set_units(2); N.emu_ways(0, 131); T.odd(N); print(T.bad, 'BAD'); sys.exit()
for s in range(int(a[0]), int(a[1])):
    r = random.Random(s); g = lambda *n: r.choice(n); U = g(1, 1, 2, 3); N.set_units(U); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s)); N.emu_ways(*mode); T.bad = 0; b = io.StringIO(); h = g(False, True); k = a[2] if len(a) > 2 else ('pick', 'fall', 'pick', 'pick', 'places')[s % 5]
    with contextlib.redirect_stdout(b):
        if k == 'places': A = ('places', 32, 64); T.places(N, H=32, W=64, B=3)
        elif k == 'fall': A = (h, 16 * g(1, 2, 3), 32 * g(1, 2), g(1, 2, 3), g(1, 2, 4, 8, 16), g(1, 2, 3, 8, 16, 48), g(False, False, True, 2)); T.fall(N, *A[:4], G=A[4], G2=A[5], seed=s, out=A[6])
        else: A = (h, 16 * g(1, 2, 3), 32 * g(1, 2, 3), g(1, 2, 3, 5), g(1, 2, 4, 8, 16), g(1, 2, 4, 8, 16), g(1, 2, 4, 8, 16), g(False, False, True, 2), g(1., 1., 60.)); T.pick(N, *A[:4], G=A[4], Gn=A[5], GP=A[6], seed=s, out=A[7], steep=A[8])
    N.st_report(buf, 20000)
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
    if MU and rules and not told: told = True; print('RULE', s, ' | '.join(q[:110] for q in rules), flush=True)
    if T.bad: bad += 1; print('BAD', s, 'units', U, mode, k, A, b.getvalue().strip()[:430], flush=True); MU and sys.exit()
print(f'begin80 (2): {int(a[1]) - int(a[0])} runs, {bad} bad', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
