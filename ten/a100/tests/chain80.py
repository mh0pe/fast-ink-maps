"""what the general way costs for the same layer: apply (bend) + the library's convolution + gather (averages), one after the other, on the same card: python chain80.py channels[,..] squares[,..] [seconds]"""
import sys, os, ctypes, torch, t_flat80 as F
P, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float; p = lambda t: None if t is None else t.data_ptr(); CL = torch.channels_last
L = ctypes.CDLL(os.path.abspath('ten_80.so')); L.gatherx.argtypes = [P] + [i] * 8 + [P, P, P, i, P, P, P]; L.applyx.argtypes = [P] + [i] * 15 + [f] + [P] * 7
GR = {24: 12, 48: 16, 96: 16, 256: 16}
def chain(ch, sq, act, past, added):
    HW, m = F.SP[ch]; C = 320 if ch == 12 else ch; B = sq * (2 if act == 1 else 1); rn = lambda c: torch.randn((B, c, HW, HW), device='cuda').half().to(memory_format=CL); G = GR[ch] if act == 1 else C
    X, Rs, S, Y, O = rn(C), rn(C) if past else None, rn(C) if added else None, rn(C), rn(C); w = (torch.randn((C, C, 3, 3), device='cuda') / (C * 9) ** .5).half().to(memory_format=CL); g, b, bias = torch.ones(C, device='cuda'), torch.zeros(C, device='cuda'), torch.zeros(C, device='cuda'); n1 = HW * HW * C // G
    T = torch.tensor([0, 0, n1], dtype=torch.int64, device='cuda').expand(B, G, 3).contiguous(); Q = torch.zeros((B, G, 3), dtype=torch.int64, device='cuda'); over = torch.zeros(B, dtype=torch.int32, device='cuda'); q = torch.cuda.current_stream().cuda_stream; bi = int(act == 2)
    def go():
        e = L.applyx(q, 1, act, B, HW * HW, C, 1, 1, 1, 1, 1, 0, 1, C, 0, G, 1e-5, p(g), p(b), p(bias) if bi else None, p(X), p(Rs), p(T), p(Y)); assert e == 0, e
        z = torch.nn.functional.conv2d(Y, w, None, padding=1)
        e = L.gatherx(q, 1, B, HW * HW, C, 1, 1, 1, G, p(z), p(S), p(O) if added else None, bi, p(bias) if bi else None, p(Q), p(over)); assert e == 0, e
    return go
@torch.inference_mode()
def main(chs, sqs, sec=1.):
    o = {}
    for ch in chs:
        for act, R, S in ([(1, 0, 0), (1, 0, 1)] if ch in (24, 48, 96, 256) else []) + ([(2, 0, 0), (2, 1, 0)] if ch not in (24, 48, 96) else []):
            for sq in sqs:
                go = chain(ch, sq, act, R, S); t = min(F.ms(go) for _ in range(3)); a, j, W, c = F.joule(go, t / 1000, sec, .2); k = f"{ch} {'SiLU' if act == 1 else 'Leaky'}{' past' if R else ''}{' added' if S else ''} {sq} squares"; o[k] = (round(t, 4), round(a, 4), round(j * 1000, 1), round(W), c); print(k, 'chain', o[k], flush=True)
    return o
if __name__ == '__main__': main([int(x) for x in sys.argv[1].split(',')], [int(x) for x in sys.argv[2].split(',')], float(sys.argv[3]) if len(sys.argv) > 3 else 1.)
