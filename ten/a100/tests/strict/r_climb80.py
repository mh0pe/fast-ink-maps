"""climb80.cu on the checking stand-in, with the lane's own references: python r_climb80.py dir climb-lib lift-lib first last [CI] | flag CI"""
import sys, os, ctypes, io, contextlib, random; sys.path.insert(0, os.path.abspath(sys.argv[1])); import torch; torch.set_num_threads(1); import t_climb80 as T, lift80 as U
C_ = ctypes.CDLL(os.path.abspath(sys.argv[2])); L = U.setup(ctypes.CDLL(os.path.abspath(sys.argv[3]))); U.setup_climb(C_); a = sys.argv[4:]; buf = ctypes.create_string_buffer(20000); rules = {}; bad = 0; T.DEV = 'cpu'; H = {(320, 256): (24,), (256, 128): (16,), (128, 64): (16, 48), (64, 32): (16, 24)}
def look(s):
    C_.st_report(buf, 20000)
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
with torch.inference_mode():
    if a[0] == 'flag':
        (CI, C), h = next((k, v[0]) for k, v in H.items() if k[0] == int(a[1])); C_.set_units(2); C_.emu_ways(0, 131); T.flag(L, CI, C, h); T.place(L, CI, C, h, B=3); look(0); print(T.bad, 'BAD'); [print('  ', v[0], 'x', k[:230]) for k, v in rules.items()]; sys.exit()
    for s in range(int(a[0]), int(a[1])):
        r = random.Random(s); g = lambda *n: r.choice(n); un = g(1, 1, 2, 3, 5); C_.set_units(un); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s)); C_.emu_ways(*mode); T.bad = 0; o = io.StringIO(); k = g(*[k for k in H if len(a) < 3 or k[0] == int(a[2])]); h = g(*H[k][:1], *H[k]); B = g(1, 2, 3) if k[0] < 320 else g(1, 2); xl = 3 if h % 16 == 0 and g(0, 1) else 0
        with contextlib.redirect_stdout(o): T.level(L, *k, h, B, seed=s, xl=xl)
        look(s)
        if T.bad: bad += 1; print('BAD', s, 'units', un, mode, k, h, B, xl, o.getvalue().strip()[:460], flush=True)
print(f'climb80: {int(a[1]) - int(a[0])} runs, {bad} bad', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
