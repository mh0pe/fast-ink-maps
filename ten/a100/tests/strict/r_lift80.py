"""lift80.cu on the checking stand-in, with the lane's own references: python r_lift80.py dir lib first last | odd"""
import sys, os, ctypes, io, contextlib, random; sys.path.insert(0, os.path.abspath(sys.argv[1])); import torch; torch.set_num_threads(1); import t_lift80 as T, lift80 as U
L = U.setup(ctypes.CDLL(os.path.abspath(sys.argv[2]))); a = sys.argv[3:]; buf = ctypes.create_string_buffer(20000); rules = {}; bad = 0; T.DEV = 'cpu'
def look(s):
    L.st_report(buf, 20000)
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
with torch.inference_mode():
    if a[0] == 'odd':
        for un, W in ((2, (0, 131)), (1, (0, 3))): L.set_units(un); L.emu_ways(*W); [(T.place(L, CI, C, 16), T.flag(L, CI, C, 16)) for CI, C in ((128, 64), (64, 32))]; look(un)
        print(T.bad, 'BAD'); [print('  ', v[0], 'x', k[:230]) for k, v in rules.items()]; sys.exit()
    for s in range(int(a[0]), int(a[1])):
        r = random.Random(s); g = lambda *n: r.choice(n); un = g(1, 1, 2, 3, 5); L.set_units(un); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s)); L.emu_ways(*mode); T.bad = 0; o = io.StringIO(); CI, C = g((128, 64), (64, 32)); h = g(16, 16, 16, 32) if CI == 128 else 8 * g(1, 2, 2, 3); B = g(1, 2, 3) if h < 32 else 1; w = 'end' if C == 32 and s % 4 == 0 else 'level'
        A = (CI, C, h, B, 'bent', C == 64 and g(False, True), 'layouts', 3 if h % 16 == 0 and g(0, 1) else g(0, 1), 0 if C == 32 else g(0, 1))
        with contextlib.redirect_stdout(o): T.end(L, h, B, seed=s) if w == 'end' else T.level(L, CI, C, h, B, seed=s, bent=A[5], xl=A[7], kl=A[8])
        look(s)
        if T.bad: bad += 1; print('BAD', s, 'units', un, mode, w, A, o.getvalue().strip()[:430], flush=True)
print(f'lift80: {int(a[1]) - int(a[0])} runs, {bad} bad', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
