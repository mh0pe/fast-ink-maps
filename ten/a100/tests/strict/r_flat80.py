"""flat80.cu (flowx) on the checking stand-in, with the lane's own cases: python r_flat80.py dir lib channels[,channels] [first way] [odd] [case=k] [ways=n] [real]"""
import sys, os, ctypes, time; sys.path.insert(0, os.path.abspath(sys.argv[1]));  import torch; torch.set_num_threads(1); import t_flat80 as F
if 'real' in sys.argv: F.SMALL = {k: k for k in F.SMALL}          # the card's own sizes (slow)
L = ctypes.CDLL(os.path.abspath(sys.argv[2])); buf = ctypes.create_string_buffer(20000); k0 = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 0; W = [(0, x) for x in (0, 1, 2, 3, 17, 42, 101, 117)]; W = W[k0 % 8:] + W[:k0 % 8]; W = W[:next((int(v[5:]) for v in sys.argv if v.startswith('ways=')), 8)]
for ch in map(int, sys.argv[3].split(',')):
    t0 = time.time(); F.J.bad = 0
    if 'odd' in sys.argv: F.odd(L, ch, 'cpu', ways=W)
    else:
        P, i, f = F.P, F.i, F.f; L.flowx.argtypes = [P] + [i] * 12 + [f] + [P] * 11; z = F.SMALL.get          # a width compiled for a part of its layers says -1 to the others
        only = [k for k, (act, B, H, W_, C, CO, Ga, Gb, R, S, plain) in enumerate(F.CASES[ch]) if L.flowx(None, 1, act, 0x1f00, 3, z(H), z(W_), 1, C, CO, 1, Ga, Gb, 1e-5, None, None, None, 1 if R else None, None, None, 1 if S else None, None, None, None, None) >= 0]
        pick = [int(v[5:]) for v in sys.argv if v.startswith('case=')]; only = [k for k in only if not pick or k in pick]
        print('cases', only, 'of', len(F.CASES[ch])); F.right(L, ch, dev='cpu', ways=W, only=only)
    L.st_report(buf, 20000); r = buf.value.decode().splitlines(); print(f'== flat80 {ch}: {F.J.bad} bad, {len(r)} kinds of report, {time.time() - t0:.0f} s', flush=True); [print('  ', l[:250]) for l in r]
