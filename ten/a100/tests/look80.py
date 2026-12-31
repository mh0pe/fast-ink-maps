"""builds of the wide 3D step side by side on a card: right against 64-bit arithmetic (a few shapes), ms and joules when run again and again, clock, share of the time the card holds itself back for its power, and the stamps of a unit's warps"""
import ctypes, time, torch, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SH = {'48': (16, 192, 192, 8, 48, 48, 3, 16, 16), '96': (16, 96, 96, 4, 96, 96, 3, 16, 16), '256': (16, 48, 48, 2, 256, 256, 3, 16, 16)}
NAMES = ('wait', 'came', 'here', 'asked', 'b0', 'b1', 'multiplied', 'written')
class Viol(ctypes.Structure): _fields_ = [('ref', ctypes.c_ulonglong), ('t', ctypes.c_ulonglong)]
def same(La, Lb, sh, add):
    """two builds on the same numbers: the same bytes?"""
    import t80, joule80 as E; out = []
    for L in (La, Lb): torch.manual_seed(1); torch.cuda.manual_seed(1); go = E.step(L, *sh, add=add); go(); torch.cuda.synchronize(); out.append((go.keep[2].clone(), go.keep[7].clone(), go.keep[8].clone()))
    return [bool(torch.equal(a, b)) for a, b in zip(*out)] + [bool(out[0][0].float().abs().sum() > 0), int(out[0][2].sum())]
def exact(L, sh, r, name):
    """known sizes against 64-bit arithmetic (worked out on the card), without and with something added, and a planted error"""
    import t80, t_join as J, types, io, contextlib, torch.nn.functional as F; J.bad = 0; J.F = types.SimpleNamespace(silu=F.silu, leaky_relu=F.leaky_relu, pad=F.pad, conv3d=lambda x, w, padding: F.conv3d(x.cuda(), w.cuda(), padding=padding).cpu()); b = io.StringIO(); q = torch.cuda.current_stream().cuda_stream
    B, H, W, D, C, CO, kd, Ga, Gb = sh
    with contextlib.redirect_stdout(b):
        for S, wrong in ((False, 0), (True, 0), (True, 1)): J.one(L, True, 1, 1, H, W, D, C, CO, kd, Ga, Gb, False, S, seed=5 + S, dev='cuda', q=q, wrong=wrong, way=0x1f00, turn=not wrong)
    r['against 64 bits ' + name] = dict(bad=J.bad, says=[x[:330] for x in b.getvalue().strip().split('\n')])
def main(libs, stamps=(), right=(), exa=(), eq=(), n=26, first=0, secs=.8):
    import t80, t_join as J, joule80 as E; r = dict(card=torch.cuda.get_device_name(), torch=torch.__version__); V = E.N.nvmlDeviceGetViolationStatus
    def held(): v = Viol(); e = V(E.H, 0, ctypes.byref(v)); return v.ref / 1e6, v.t / 1e6
    def lib(f): L = ctypes.CDLL(os.path.join(HERE, f + '.so')); L.flowx.argtypes = [t80.P] + [t80.i] * 12 + [t80.f] + [t80.P] * 11; return L
    for f in right:
        import io, contextlib; b = io.StringIO(); s = f.split(':'); 
        with contextlib.redirect_stdout(b): t80.right(lib(s[0]), int(s[1]), 3)
        r['right ' + f] = dict(bad=J.bad, tail=b.getvalue()[-600:])
    for f, s in exa: exact(lib(f), SH[s], r, f'{f} {s}'); torch.cuda.empty_cache()
    for a, b, s in eq: r[f'{a} = {b}, {s}: bytes, averages, counted'] = [same(lib(a), lib(b), SH[s], x) for x in (False, True)]; torch.cuda.empty_cache()
    for f, s in libs:
        L = lib(f)
        for add in (False, True):
            go = E.step(L, *SH[s], add=add); q_ = []
            for _ in range(4): torch.cuda.synchronize(); time.sleep(.06); go(); u, v = torch.cuda.Event(True), torch.cuda.Event(True); u.record(); go(); go(); v.record(); v.synchronize(); q_.append(u.elapsed_time(v) / 2)
            cold = sorted(q_)[1]; a = held(); m, j, c = E.long(go, secs); b = held(); r[f'{f} {s} {"added" if add else "plain"}'] = f'{m:.3f} ms {j:.3f} J {j / m * 1000:.0f} W {c} MHz; alone after a pause {cold:.3f} ms, held back {(b[1] - a[1]) / max(b[0] - a[0], 1) * 100:.0f}%'; del go; torch.cuda.empty_cache()
    for f, s, add in stamps:
        L = lib(f); go = E.step(L, *SH[s], add=add); [go() for _ in range(4)]; torch.cuda.synchronize(); o = (ctypes.c_uint32 * (8 * 512))(); L.stampsx(o); W = [[(o[w * 512 + k] >> 4, o[w * 512 + k] & 15) for k in range(500)] for w in range(8)]; q = []
        for w in (0, 1, 4): q.append(f'warp {w} from {(W[w][first][0] - W[0][first][0] + (1 << 27) & 0xfffffff) - (1 << 27)}: ' + ' '.join(f'{(a - b) & 0xfffffff}:{NAMES[k]}' for (a, k), (b, _) in zip(W[w][first + 1:first + n], W[w][first:])))
        tot = [0] * 8; m = 0
        for (a, k), (b, _) in zip(W[0][1:], W[0][:]):
            d = (a - b) & 0xfffffff
            if d < 1 << 24 and a: tot[k] += d
        turns = sum(k == 0 for _, k in W[0]); r[f'stamps {f} {s} {int(add)}'] = dict(warps=q, clocks_a_turn={NAMES[k]: round(tot[k] / turns) for k in range(8) if tot[k]}, turns=turns); del go
    return r
