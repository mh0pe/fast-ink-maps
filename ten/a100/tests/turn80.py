"""turn80.py plan.json out.json [seconds]: versions of one step by turns in many short windows (the card is shared with another job): median and fastest quarter of the windows, then joules over stretches whose windows were even
plan: [{"name":..., "ch":..., "act":..., "past":0/1, "added":0/1, "sq":8, "lay":7936, "libs":[..., "general"]}, ...]; "general": apply + the library's convolution + gather"""
import sys, json, os, ctypes, subprocess, time, statistics as st, torch, t_flat80 as F
def others(): return [int(x) for x in subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.split() if x.isdigit() and int(x) != os.getpid()]
Ev = lambda: torch.cuda.Event(enable_timing=True)
def window(go, k):
    a, z = Ev(), Ev(); a.record(); [go() for _ in range(k)]; z.record(); return a, z, k
def times(V, sec, ms=.02):                                                      # V: name -> callable. By turns, windows of `ms` seconds
    for g in V.values(): [g() for _ in range(3)]
    torch.cuda.synchronize(); k = {}
    for n, g in V.items(): w = min((lambda q: (q[1].synchronize(), q[0].elapsed_time(q[1]))[1])(window(g, 8)) for _ in range(3)) / 8; k[n] = max(2, int(ms * 1000 / w))
    W = {n: [] for n in V}; t0 = time.time()
    while time.time() - t0 < sec * len(V):
        for n, g in V.items(): window(g, 2); w = window(g, k[n]); w[1].synchronize(); W[n].append(w[0].elapsed_time(w[1]) / w[2])
    return {n: (st.median(w), sorted(w)[len(w) // 4], len(w)) for n, w in W.items()}
def energy(V, sec=.35, rounds=3):                                               # stretches of `sec`, by turns; a stretch counts when its fastest quarter lies within 3% of its median
    R = {n: [] for n in V}; bad = {n: 0 for n in V}
    for _ in range(4 * rounds):
        for n, g in V.items():
            if len(R[n]) >= rounds: continue
            q = min((lambda q: (q[1].synchronize(), q[0].elapsed_time(q[1]))[1])(window(g, 8)) for _ in range(2)) / 8; k = max(2, int(12 / q)); t0 = time.time()
            while time.time() - t0 < .12: w = window(g, k); w[1].synchronize()
            e0, _ = F.meter(); e1 = e0
            while e1 == e0: w = window(g, k); w[1].synchronize(); e1, _ = F.meter()
            t0, L, a = time.time(), [], []; e0 = e1
            while time.time() - t0 < sec: a.append(window(g, k)); a[-1][1].synchronize()
            e1, _ = F.meter(); e2 = e1
            while e2 == e1: a.append(window(g, k)); a[-1][1].synchronize(); e2, c = F.meter()
            t = time.time() - t0; L = sorted(x[0].elapsed_time(x[1]) / k for x in a); m, f = st.median(L), L[len(L) // 4]; n_ = k * len(a)
            if f >= .97 * m and L[-1] < 1.25 * m: R[n].append((t / n_ * 1000, (e2 - e0) / n_ * 1000, (e2 - e0) / t, c))
            else: bad[n] += 1
    return {n: (tuple(st.median(x[j] for x in r) for j in range(4)) + (len(r), bad[n]) if r else (0, 0, 0, 0, 0, bad[n])) for n, r in R.items()}
@torch.inference_mode()
def main(plan, out, sec=1.):
    O = json.load(open(out)) if os.path.exists(out) else []; b = others(); print('others on the card before:', b, flush=True)
    for q in plan:
        ch, act, sq = q['ch'], q['act'], q.get('sq', 8); HW, m = F.SP[ch]; CO = 320 if ch == 12 else ch; B = sq * (2 if act == 1 else 1); V = {}; S = {}
        for n in q['libs']:
            if n == 'general': continue
            l = ctypes.CDLL(os.path.abspath(n + '.so')); s = F.Set(l, 1, HW, HW, CO, CO, act, 0, 0, act == 0) if S else F.Set(l, B, HW, HW, CO, CO, act, q.get('past', 0), q.get('added', 0), act == 0, q.get('lay', 0x1f00))
            if S: f = next(iter(S.values())); s.__dict__.update({k: v for k, v in f.__dict__.items() if k != 'L'})
            S[n] = s
            try: s(); V[n] = s
            except AssertionError as e: print(ch, n, 'answers', e, flush=True)
        if 'general' in q['libs']: import chain80 as G; V['general'] = G.chain(ch, sq, act, q.get('past', 0), q.get('added', 0))
        T = times(V, sec); E = energy(V, q.get('esec', .35), q.get('rounds', 3)); r = dict(q=q, ms=T, joule=E, others=(b, others())); O.append(r); json.dump(O, open(out, 'w')); print(f"{ch} act {act} past {q.get('past', 0)} added {q.get('added', 0)}, {B} pictures", flush=True)
        for n in V: t, e = T[n], E[n]; print(f'   {n:12s} {t[0]:.4f} ms (fastest quarter {t[1]:.4f}, {t[2]} windows) | {e[0]:.4f} ms {e[1]:6.1f} mJ {e[2]:.0f} W {e[3]:.0f} MHz, {e[4]} even stretches, {e[5]} uneven | without rest {e[1] - 84 * e[0]:.1f} mJ', flush=True)
    print('others on the card after:', others())
if __name__ == '__main__': main(json.load(open(sys.argv[1])), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.)
