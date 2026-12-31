"""joules of a matrix instruction by what stays the same from one to the next. Power is the slope of the card's own energy counter between two of its updates while the work runs without a gap; cases by turns, three rounds"""
import probe80 as P, torch, time, ctypes, statistics as S
A, B, L, O, q, en, ck = P.A, P.B, P.L, P.O, P.q, P.en, P.ck; g = torch.Generator('cuda').manual_seed(3)
def trunc(x, bits): i = x.view(torch.int16); return (i & ~((1 << bits) - 1)).view(torch.half)
A['8 bits'] = trunc(A['real'], 3); B['8 bits'] = trunc(B['real'], 3); A['half zeros'] = (A['real'] * (torch.rand(A['real'].shape, device='cuda', generator=g) < .5)).half()
def go(m, a, b, same, blocks=80, n=6000, s=.55):
    f = lambda: L.prx(q, m, blocks, n, A[a].data_ptr(), B[b].data_ptr(), O.data_ptr(), same); f(); f(); torch.cuda.synchronize(); t = time.time(); [f() for _ in range(4)]; torch.cuda.synchronize(); ms = (time.time() - t) / 4
    K = int(s / ms); a_ = torch.cuda.Event(enable_timing=True); z = torch.cuda.Event(enable_timing=True); a_.record(); [f() for _ in range(K)]; z.record(); t0 = time.time(); V = []; e = en()
    while time.time() - t0 < s - .02:
        x = en()
        if x != e: V.append((time.time(), x)); e = x
    torch.cuda.synchronize(); ms = a_.elapsed_time(z) / K; V = V[1:]; W = (V[-1][1] - V[0][1]) / (V[-1][0] - V[0][0]); I = blocks * 8 * 16 * n; return W * ms / 1000 / I * 1e9, W, ms * ck() * 1e3 / (2 * 16 * n), len(V)
C = [(0, 'real', 'real', 0), (1, 'real', 'real', 0), (2, 'real', 'real', 0), (3, 'real', 'real', 0), (0, '8 bits', '8 bits', 0), (0, 'half zeros', 'real', 0), (0, 'real', 'real', 1), (0, 'zero', 'zero', 0)]; R = {c: [] for c in C}
for r in range(5): [R[c].append(go(*c)) for c in C]
for c, v in R.items(): print(f'mode {c[0]} a {c[1]:10s} b {c[2]:6s} same {c[3]}: {S.median(x[0] for x in v):.2f} nJ of ' + ' '.join(f'{x[0]:.2f}' for x in v) + f'; {S.median(x[1] for x in v):.0f} W; clocks ' + ' '.join(f'{x[2]:.2f}' for x in v) + f'; updates {v[0][3]}')
