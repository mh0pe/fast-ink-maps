"""joules of a matrix instruction by what stays the same from one to the next, read only from stretches in which nobody else was on the card"""
import probe80 as P, torch, time
A, B, L, O, q, en, ck = P.A, P.B, P.L, P.O, P.q, P.en, P.ck
def trunc(x, bits): i = x.view(torch.int16); return (i & ~((1 << bits) - 1)).view(torch.half)
A['8 bits'] = trunc(A['real'], 3); B['8 bits'] = trunc(B['real'], 3); g = torch.Generator('cuda').manual_seed(3)
A['half zeros'] = (A['real'] * (torch.rand(A['real'].shape, device='cuda', generator=g) < .5)).half(); A['small'] = (A['real'] * .01).half()
def go(m, a, b, same, blocks=108, n=6000, s=1.):
    f = lambda: L.prx(q, m, blocks, n, A[a].data_ptr(), B[b].data_ptr(), O.data_ptr(), same); t = time.time(); W = []
    while time.time() - t < .25: f(); torch.cuda.synchronize()
    u = time.time(); f(); f(); torch.cuda.synchronize(); k = max(2, int(.05 / ((time.time() - u) / 2))); t0 = time.time(); e0 = en(); t = time.time()
    while time.time() - t0 < s:
        [f() for _ in range(k)]; torch.cuda.synchronize(); e, u = en(), time.time(); W.append(((u - t) / k, (e - e0) / k)); e0, t = e, u
    m_ = min(w[0] for w in W); G = [w for w in W if w[0] < 1.015 * m_]; I = blocks * 8 * 16 * n; ms = sum(w[0] for w in G) / len(G); J = sum(w[1] for w in G) / len(G); c = ck()
    print(f'mode {m} a {a:10s} b {b:6s} same {same} units {blocks:3d}: {J / I * 1e9:.2f} nJ, {(J - 85 * ms) / I * 1e9:.2f} without 85 W; {J / ms:.0f} W, clock {c}, {ms * c * 1e6 / (2 * 16 * n):.2f} clocks; even stretches {len(G)} of {len(W)}', flush=True)
for r in range(2):
    for x in [(0, 'real', 'real', 0), (1, 'real', 'real', 0), (2, 'real', 'real', 0), (3, 'real', 'real', 0), (0, '8 bits', '8 bits', 0), (0, 'half zeros', 'real', 0), (0, 'small', 'real', 0), (0, 'real', 'real', 1)]: go(*x, blocks=80)
