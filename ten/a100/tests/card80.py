"""on an A100: every form of flat80.cu against 64-bit arithmetic (with planted mistakes and odd numbers), then ms and joules beside the library's convolution"""
import sys, os, json, time, ctypes, torch
T0 = time.time(); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import t_join as J, t_flat80 as F; from t_pool import sums
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; DV = 'cuda' if torch.cuda.is_available() else 'cpu'; p = lambda t: None if t is None else t.data_ptr(); R = {}; OUT = ''; bad = []; seen = {}
def keep():
    if OUT: open(OUT, 'w').write(json.dumps(R, indent=1))
def lib(n):
    if n not in seen: L = seen[n] = ctypes.CDLL(f'{HERE}/{n}.so'); L.flowx.argtypes = [P] + [i] * 12 + [f] + [P] * 11
    return seen[n]
KIND = lambda act, R_, S, plain: 'unbent' if plain else 'SiLU' + (' and an addition' if S else '') if act == 1 else 'Leaky' + (' with what goes past' if R_ else '')
@torch.inference_mode()
def check(L, act, B, H, W, C, CO, Ga, Gb, R_, S, plain, lay, wrong=0, seed=0):
    g = torch.Generator(DV).manual_seed(seed); rn = lambda *s: torch.randn(s, device=DV, generator=g); q = torch.cuda.current_stream().cuda_stream if DV == 'cuda' else None
    x = (rn(B, H, W, C) + rn(C) * .3).half(); res = (rn(B, H, W, C) * .5).half() if R_ else None; add = rn(B, H, W, CO).half() if S else None; w = (rn(CO, C, 1, 3, 3) / (C * 9) ** .5).half(); ga, be = rn(C) * .3 + 1, rn(C) * .3; T = None if plain else sums(x.float().view(B, -1, C), Ga); u = x.double()
    if not plain: m = u.view(B, -1, Ga, C // Ga); mu, va = m.mean((1, 3)), m.transpose(1, 2).reshape(B, Ga, -1).var(-1, unbiased=False); e = lambda t: t.repeat_interleave(C // Ga, 1)[:, None, None]; u = (u - e(mu)) / (e(va) + 1e-5).sqrt() * ga.double() + be.double()
    if R_: u = u + res.double()
    u = torch.nn.functional.silu(u) if act == 1 else torch.nn.functional.leaky_relu(u, .01) if act == 2 else u; u = u.float().half().double(); y = torch.nn.functional.conv2d(u.permute(0, 3, 1, 2).contiguous(), w.double()[:, :, 0], padding=1).permute(0, 2, 3, 1)
    if S: y = y + add.double()
    if wrong == 1: w[CO - 1, C - 1, 0, 2, 2] += .1                               # one weight
    if wrong == 2: x[0, 0, W - 1, C - 1] += 3                                   # one number in a corner
    if wrong == 3 and not plain: T[B - 1, Ga - 1, 0] += int(.3 * 65536 * H * W * C / Ga)     # one average of the input
    if wrong == 4 and S: add[B - 1, H - 1, 0, CO - 1] += .5
    if wrong == 4 and R_: res[B - 1, H - 1, 0, C - 1] += 2
    lx, lr, lu, ls, ly = (lay >> b & 1 for b in range(8, 13)); in_ = lambda t, b: None if t is None else J.blocks(t[:, None])[:, 0].contiguous() if b else t.contiguous(); V = J.pack(w, CO, 6)
    def go(o):
        s = lambda t: None if t is None else t[o]; n = len(o); Y = in_(torch.full((n, H, W, CO), 77., dtype=torch.float16, device=DV), ly); U = in_(torch.full((n, H, W, C), 55., dtype=torch.float16, device=DV), lu) if R_ else None; Q = torch.zeros((n, Gb, 3), dtype=torch.int64, device=DV); over = torch.zeros(n, dtype=torch.int32, device=DV); K = in_(s(x), lx), in_(s(res), lr), s(T), in_(s(add), ls)
        e = L.flowx(q, 1, act, lay, n, H, W, 1, C, CO, 1, Ga, Gb, 1e-5, p(ga), p(be), p(K[0]), p(K[1]), p(K[2]), p(V), p(K[3]), p(Y), p(U), p(Q), p(over)); assert e == 0, e; DV == 'cuda' and torch.cuda.synchronize(); back = lambda t, b, c: t if t is None or not b else J.unblocks(t[:, None], c)[:, 0]; return back(Y, ly, CO), back(U, lu, C), J.one_way(Q), over
    Y, U, Q, over = go(list(range(B))); o = [B - 1] + list(range(B)) + [0]; Y2, U2, Q2, _ = go(o); same = torch.equal(Y2, Y[o]) and torch.equal(Q2, Q[o]) and (U is None or torch.equal(U2, U[o]))
    scale = float(y.abs().mean()); d = (Y.double() - y).abs(); step = 2. ** (torch.floor(torch.log2(y.abs().clamp(min=1e-4))) - 10); most = float((d / (.5 * step + scale * 2e-3)).max()); mean = float(d.mean()) / scale; Z = J.one_way(sums(Y.float().view(B, -1, CO), Gb)); n1 = H * W * CO / Gb; tot = lambda t: (t[..., 0].double(), t[..., 1].double() + t[..., 2].double() * 2. ** 32); (a0, a1), (b0, b1) = tot(Q), tot(Z); near = max(float(((a0 - b0).abs() / 65536 / n1 / (b1 / 2. ** 32 / n1).sqrt()).max()), float(((a1 - b1).abs() / b1).max())); uo = float(((U.double() - u).abs() / (u.abs() * 2. ** -10 + 2e-5)).max()) if R_ else 0.
    ok = most < 1 and near < 1e-6 and uo < 1.6 and int(over.sum()) == 0; return ok, same, mean, most, near, uo
def right(name, ch, lays=(0x1f00, 0, 0x0f00, 0x1000)):
    L = lib(name); D = R.setdefault('right', {}).setdefault(f'{name}: {ch}', {'cases': 0, 'planted caught': 0, 'planted': 0, 'mean': 0, 'most': 0, 'averages': 0, 'kept': 0, 'bad': []})
    for k, (act, B, H, W, C, CO, Ga, Gb, R_, S, plain) in enumerate(F.CASES[ch]):
        if DV == 'cpu': H, W = F.SMALL[H], F.SMALL[W]
        if L.flowx(None, 1, act, 0, B, H, W, 1, C, CO, 1, Ga, Gb, 1e-5, None, None, None, 1 if R_ else None, None, None, 1 if S else None, None, None, None, None) != 6: continue
        for z, lay in enumerate(lays):
            a = act, B + z % 2, H, W, C, CO, Ga, Gb, R_, S, plain, lay; ok, same, mean, most, near, uo = check(L, *a, seed=k * 10 + z); D['cases'] += 1; D['mean'], D['most'], D['averages'], D['kept'] = max(D['mean'], mean), max(D['most'], most), max(D['averages'], near), max(D['kept'], uo)
            if not ok or not same: D['bad'].append((KIND(act, R_, S, plain), lay, ok, same, mean, most, near, uo)); bad.append((name, ch, k, lay))
        for wrong in (1, 2, 3, 4):
            if wrong == 3 and plain or wrong == 4 and not (S or R_): continue
            ok, *_ = check(L, act, B, H, W, C, CO, Ga, Gb, R_, S, plain, lays[wrong % len(lays)], wrong=wrong, seed=77); D['planted'] += 1; D['planted caught'] += not ok
            if ok: bad.append((name, ch, k, 'planted', wrong))
    print(f"{name} {ch}: {D['cases']} cases, off by {D['mean']:.1e} on average, most {D['most']:.2f} of what is allowed, averages {D['averages']:.0e}, kept {D['kept']:.2f}; planted {D['planted caught']} of {D['planted']} caught{' BAD ' + str(D['bad'][:3]) if D['bad'] else ''}", flush=True); keep()
@torch.inference_mode()
def times(names, ch, sq=8, sec=.3, only=None):
    HW, m = F.SP[ch]; CO = 320 if ch == 12 else ch; V = ([(1, 0, 0, 0), (1, 0, 1, 0)] if ch in (24, 48, 96, 256) else []) + ([(2, 0, 0, 0), (2, 1, 0, 0)] if ch not in (24, 48, 96) else []) + ([(0, 0, 0, 1)] if ch == 32 else [])
    for act, R_, S, plain in V:
        nm = KIND(act, R_, S, plain); B = sq * (2 if act == 1 else 1)
        if only and nm not in only: continue
        row = R.setdefault('ms | again and again: ms, mJ, W, MHz', {}).setdefault(f'{ch}: {nm}, {B}x{HW}x{HW}', {}); s = None
        for n in names:
            try:
                if s is None: s = F.Set(lib(n), B, HW, HW, CO, CO, act, R_, S, plain)
                s.L = lib(n); s(); torch.cuda.synchronize(); t = min(F.ms(s) for _ in range(3)); a, j, w, c = F.joule(s, t / 1000, sec, .15); row[n] = [round(t, 4), round(a, 4), round(j * 1000, 1), round(w), c]; assert int(s.over.sum()) == 0
            except AssertionError as e: row[n] = f'no ({e})'
        full = B * HW * HW * 9 * CO * CO / (108 * 1024 * 1410e6) * 1000; print(f'{ch} {nm} {B}x{HW}x{HW}, matrix alone {full:.4f}:', ' | '.join(f'{n} {v if isinstance(v, str) else f"{v[0]:.4f} ({v[1]:.4f} {v[2]:.1f} mJ {v[3]} W {v[4]})"}' for n, v in row.items()), flush=True); keep()
@torch.inference_mode()
def convs(chs, sq=8, sec=.3):
    o = []
    for ch in chs:
        HW, m = F.SP[ch]; CO = 320 if ch == 12 else ch; B = sq * m; cl = torch.channels_last; X = torch.randn((B, CO, HW, HW), device='cuda').half().to(memory_format=cl); w = (torch.randn((CO, CO, 3, 3), device='cuda') / (CO * 9) ** .5).half().to(memory_format=cl); go = lambda: torch.nn.functional.conv2d(X, w, padding=1); t = min(F.ms(go) for _ in range(3)); a, j, W, c = F.joule(go, t / 1000, sec, .15); R.setdefault("the library's convolution alone", {})[f'{ch}: {B}x{HW}x{HW}'] = [round(t, 4), round(a, 4), round(j * 1000, 1), round(W), c]; o.append(f'{ch}: {t:.4f} ({a:.4f} {j * 1000:.1f} mJ {W:.0f} W)'); keep()
    print("the library's convolution alone (channels last):", ' | '.join(o), flush=True)
def stamps(name, ch, act, R_=0, S=0, sq=8):
    """how long the phases of the even kind take, in clocks: bending, waiting for the others, multiplying, answers"""
    HW, m = F.SP[ch]; CO = 320 if ch == 12 else ch; L = lib(name); s = F.Set(L, sq * (2 if act == 1 else 1), HW, HW, CO, CO, act, R_, S, act == 0); t = F.ms(s); o = (ctypes.c_uint32 * (16 * 1024))(); L.stampsx(o); t0 = o[0] >> 4; A = {}; end = first = 0; line = ''
    for w in range(12 if ch == 12 else 8):
        v = [];
        for k in range(1023):
            z = o[w * 1024 + k]
            if not z: break
            v.append((((z >> 4) - t0) & 0xfffffff, z & 15))
        first = max(first, v[1][0]); end = max(end, v[-1][0])
        for (a, x), (b, y) in zip(v, v[1:]): A.setdefault((x, y), []).append(b - a)
        if w == 0: line = ' '.join(f'{b}:{a}' for a, b in v[:14])
    N = {(1, 2): 'bend', (2, 3): 'wait', (3, 4): 'multiply', (4, 5): 'answers', (4, 1): 'next round', (5, 1): 'next item', (0, 1): 'start'}
    print(f'{name} {ch} act {act} {R_}{S}: {t:.4f} ms = {t * 1410e3:.0f} clocks; block {end}:', ', '.join(f'{N.get(k, k)} {sum(x) / len(x):.0f} x{len(x) / (12 if ch == 12 else 8):.0f}' for k, x in A.items()), '|', line, flush=True)
def main(plan, budget=80, out=''):
    """plan: (function, arguments) one after the other, as long as there is time"""
    global OUT; OUT = out; print(torch.cuda.get_device_name(), torch.__version__, f'{time.time() - T0:.1f} s', flush=True); R['card'] = torch.cuda.get_device_name()
    for fn, *a in plan:
        if time.time() - T0 > budget: print('no time left for', fn, a); continue
        try: globals()[fn](*a)
        except Exception as e: print('FAILED', fn, a, repr(e)[:300], flush=True); bad.append((fn, str(a), repr(e)[:200])); torch.cuda.empty_cache()
    if any(x[0] in ('right', 'odd') for x in plan): print('ALL GOOD' if not bad and not J.bad else f'BAD {bad[:6]} {J.bad}')
    R['bad'] = [str(b) for b in bad]; keep(); print(f'{time.time() - T0:.1f} s')
def odd(name, ch): F.odd(lib(name), ch)
