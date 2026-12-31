"""small80.cu on the card against 64-bit arithmetic: random numbers and weights, the same blocks as the reader's bottom, and ms beside the general way"""
import torch, torch.nn.functional as F, json
@torch.inference_mode()
def main(B=16):
    import ten, small80 as S; ten.lib(); L = ten.LS; r = {}; g = torch.Generator('cuda').manual_seed(0); R = lambda *s: torch.randn(s, device='cuda', generator=g); q = torch.cuda.current_stream().cuda_stream; cl = lambda t: t.contiguous(memory_format=torch.channels_last)
    for half, dt in ((True, torch.float16), (False, torch.bfloat16)):
        W = [(cl((R(384, 1, 7, 7) / 7).to(dt)), R(384) * .1, (16, R(384) * .3 + 1, R(384) * .2, 1e-6), cl((R(1152, 384, 1, 1) / 20).to(dt)), (R(1152) * .1).to(dt), cl((R(384, 1152, 1, 1) / 34).to(dt)), (R(384) * .1).to(dt), R(384) * .3 + .5) for _ in range(2)]
        x = cl((R(B, 384, 24, 24) * .9 + .1).to(dt)); over = torch.zeros(B, dtype=torch.int32, device='cuda'); V = S.blocks(W); y = S.wide(L, q, half, x, V, over); torch.cuda.synchronize(); z = x.double()
        for dw, db, (G, a, b, e), p1, b1, p2, b2, gm in W:
            v = F.conv2d(z, dw.double(), db.double(), padding=3, groups=384); v = F.group_norm(v, G, a.double(), b.double(), e); h = F.conv2d(v, p1.double(), b1.double()); u = F.conv2d(F.gelu(h), p2.double(), b2.double()); z = z + gm.double().view(1, -1, 1, 1) * u
        ex = z.to(dt).double(); d = (y.double() - z).abs(); o = (ex - z).abs(); r[str(dt)] = dict(mean=float(d.mean() / z.std()), most=float(d.max() / z.std()), rounding_alone=float(o.mean() / z.std()), over=int(over.sum()))
        bad = x.clone(); bad[3, 100, 5, 5] = float('nan'); over.zero_(); S.wide(L, q, half, bad, V, over); torch.cuda.synchronize(); r[str(dt)]['nan'] = over.tolist()[:6]
        a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); [S.wide(L, q, half, x, V, over) for _ in range(20)]; b.record(); b.synchronize(); r[str(dt)]['ms a block'] = round(a.elapsed_time(b) / 40, 4)
    return r
if __name__ == '__main__': print(json.dumps(main(), indent=1))
