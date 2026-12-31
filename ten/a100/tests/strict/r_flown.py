"""flow80.cu (flowx) on the checking stand-in: python r_flow80.py lib kind first last | kind: 48 96 256"""
import sys, os, ctypes, io, contextlib, random, time; sys.path.insert(0, os.environ.get('TESTS') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import torch; torch.set_num_threads(1); import t_join as T
N = ctypes.CDLL(os.path.abspath(sys.argv[1])); T.call = 'flowx'; kind = int(sys.argv[2]); buf = ctypes.create_string_buffer(20000); rules = {}; bad = ref = 0; MU = os.environ.get('MU'); MU and N.set_mu(int(MU)); told = False; old = T.pack
def pack(w, n, rk=1):
    if rk & 255 != 5: return old(w, n, rk)
    M = rk >> 8; CO, C, KD = w.shape[:3]; CI = (C + 15) // 16; W = torch.zeros((CO, CI * 16, KD, 9), dtype=w.dtype); W[:, :C] = w.reshape(CO, C, KD, 9); return W.reshape(CO // M, M // 8, 8, CI, 2, 8, KD, 9).permute(0, 3, 7, 6, 1, 4, 2, 5).contiguous()
T.pack = pack; tot = {}
for s in range(int(sys.argv[3]), int(sys.argv[4])):
    r = random.Random(s * 13 + kind); g = lambda *n: r.choice(n); U = g(1, 1, 2, 3, 4); N.set_units(U); mode = (0, g(0, 1, 2, 3, 10 + s, 40 + s, 100 + s, 100 + s)); N.emu_ways(*mode); T.bad = 0; b = io.StringIO(); half = True; act = 1; plain = False
    B = g(1, 2); H, W, D, C = {48: g((32, 16, 8, 48), (16, 32, 8, 48)), 96: g((16, 32, 4, 96), (32, 16, 4, 96)), 256: g((16, 16, 2, 256), (16, 32, 2, 256))}[kind]; CO = C; form = s % 3; S = form > 0; way = (0x1100, 0x1900, 0x900)[form]
    if kind == 256: B = g(1, 1, 2)
    Ga = g(*[k for k in (1, 2, 4, 8, 16, 32) if C % k == 0 and C // k > 1]); Gb = g(*[k for k in (2, 4, 8, 16, 32) if CO % k == 0])
    A = (kind, 'half', half, 'act', act, 'B', B, 'H', H, 'W', W, 'D', D, 'C', C, 'Ga', Ga, 'Gb', Gb, 'S', S, 'way', hex(way)); rk = N.flowx.argtypes = [T.P] + [T.i] * 12 + [T.f] + [T.P] * 11; k = N.flowx(None, int(half), act, way, B, H, W, D, C, CO, 3, Ga, Gb, 1e-5, None, None, None, None, None, None, None, None, None, None, None)
    if k < 0: ref += 1; print('refused', A) if not MU else 0; continue
    for f in ('S' if S else '-', 'act%d' % act, 'half%d' % half, 'x%d' % (way >> 8 & 1), 's%d' % (way >> 11 & 1), 'y%d' % (way >> 12 & 1), 'pairsX%d' % (way >> 13 & 1), 'pairsS%d' % (way >> 14 & 1), 'units%d' % U): tot[f] = tot.get(f, 0) + 1
    try:
        with contextlib.redirect_stdout(b): T.one(N, half, act, B, H, W, D, C, CO, 3, Ga, Gb, False, S, plain, seed=s, way=way, turn=s % 5 == 0)
    except AssertionError as e: T.bad += 1; print('error', str(e)[:80], file=b)
    N.st_report(buf, 20000); open(os.environ.get('PROGRESS') or os.devnull, 'a').write(f'{time.strftime("%H:%M:%S")} flown {kind} run {s} bad {T.bad} reports {len(buf.value)} units {U} {A[3:]}\n')
    for l in buf.value.decode().splitlines(): c, v = l.split(' x ', 1); rules.setdefault(v, [0, set()]); rules[v][0] += int(c); rules[v][1].add(s)
    if MU and rules and not told: told = True; print('RULE', s, ' | '.join(q[:110] for q in rules), flush=True)
    if T.bad: bad += 1; print('BAD', s, 'units', U, mode, A, b.getvalue().strip()[:330], flush=True); MU and sys.exit()
print(f'flown {kind}: {int(sys.argv[4]) - int(sys.argv[3])} runs, {ref} refused, {bad} bad | {tot}', flush=True); [print('  ', v[0], 'x', k[:230], '| runs', sorted(v[1])[:12]) for k, v in rules.items()]
