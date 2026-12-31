"""where a unit's time goes: the clock of each warp at every turn of the step, for the first layers of one region"""
import sys, os, ctypes, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import t80
N = ('wait copies', 'copies there', 'all here', 'asked', 'bends begin', 'bends done', 'multiplied', 'written')
L = ctypes.CDLL(os.path.abspath(sys.argv[1])); L.flowx.argtypes = [t80.P] + [t80.i] * 12 + [t80.f] + [t80.P] * 11; add = len(sys.argv) > 3 and sys.argv[3] == 'add'
sh = {'48': (16, 192, 192, 8, 48, 48, 3, 16, 16), '96': (16, 96, 96, 4, 96, 96, 3, 16, 16), '256': (16, 48, 48, 2, 256, 256, 3, 16, 16)}[sys.argv[2]]; t80.speed(L, *sh, add=add)
o = (ctypes.c_uint32 * (8 * 512))(); L.stampsx(o); W = [[(o[w * 512 + k] >> 4, o[w * 512 + k] & 15) for k in range(int(sys.argv[4]) if len(sys.argv) > 4 else 44)] for w in range(8)]; t0 = W[0][0][0]
n0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
for w in (0, 4): print(f'warp {w}: starts at {((W[w][n0][0] - W[0][n0][0] + (1 << 27)) & 0xfffffff) - (1 << 27)}', ' '.join(f'{(a - b) & 0xfffffff}:{N[k][:12]}' for (a, k), (b, _) in zip(W[w][n0 + 1:], W[w][n0:])))
