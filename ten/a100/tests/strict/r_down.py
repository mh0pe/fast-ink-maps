"""down80.cu (downx) on the checking stand-in: python r_down80.py dir lib first last | nan"""
import sys, os, ctypes, io, contextlib, random; sys.path.insert(0, os.path.abspath(sys.argv[1])); import torch; torch.set_num_threads(1); import t_down80 as T
N = ctypes.CDLL(os.path.abspath(sys.argv[2])); a = sys.argv[3:]; buf = ctypes.create_string_buffer(20000); rules = {}; bad = ref = 0; MU = os.environ.get('MU'); MU and N.set_mu(int(MU)); told = False; SH = [k for k in T.NK if k[1] < 96 or os.environ.get('BIG')]; STEP = {T.K1: (16, 16), T.K2: (16, 8), T.K3: (8, 8), T.K4: (16, 8), T.K5: (16, 8)}
if a[0] == 'nan':
    N.set_units(2)
    for k in SH:
        for h in (1, 0):
            for W in ((0, 131), (0, 3)): N.emu_ways(*W); T.shape_loud(N, h, *k, *STEP[k], T.WAY[k]); T.shape_far(N, h, *k, *STEP[k], T.WAY[k])
    print(T.bad, 'BAD'); sys.exit()
for s in range(int(a[0]), int(a[1])):
    r = random.Random(s); g = lambda *n: r.choice(n); U = g(1, 1, 2, 3, 5); N.set_units(U); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s)); N.emu_ways(*mode); T.bad = 0; b = io.StringIO(); k = SH[s % len(SH)]; D, C, CO, Ga, Gb = k; h = g(0, 1); y, x = STEP[k]; H, W = y * g(1, 2, 3), x * g(1, 2, 3, 4); D = g(21, 21, 9, 10, 17) if D > 8 else g(8, 4); Ga = g(1, 2, 4, 8, C // 16, C // 8, C // 2, C); Ga = Ga if C % Ga == 0 else Ga; Gb = g(1, 2, CO // 16, CO // 8, CO // 4, CO // 2); kind = g(0, 0, 16, 32, 48, 64) if D > 8 else 0; B = g(1, 2, 3, 5); way = g(0, 1, 2, 3); A = (k[1:3], 'half', h, 'D', D, Ga, Gb, H, W, 'B', B, 'way', way, 'kind', kind)
    try:
        with contextlib.redirect_stdout(b): T.shape_place(N, h, D, C, CO, Ga, Gb, y, x, way, kind, B=3) if s % 7 == 6 else T.shape(N, h, D, C, CO, Ga, Gb, H, W, B, way, kind, 0, seed=s)
    except AssertionError as e: ref += 1; print('refused', A, str(e)[:60], flush=True)
    N.st_report(buf, 20000)
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
    if MU and rules and not told: told = True; print('RULE', s, ' | '.join(q[:110] for q in rules), flush=True)
    if T.bad: bad += 1; print('BAD', s, 'units', U, mode, A, b.getvalue().strip()[:430], flush=True); MU and sys.exit()
print(f'down80: {int(a[1]) - int(a[0])} runs, {ref} refused, {bad} bad', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
