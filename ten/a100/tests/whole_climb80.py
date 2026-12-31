"""both readers whole, with lift80.cu alone (ten_new) and with climb80.cu as well (ten_climb), on real squares of a testing sheet: distance to 32-bit arithmetic, marks, the same bytes again, ms and joules for a pair. whole_climb80.py KIT [V3,V5] [8,16]: in KIT ten.py as it is and ten_new.py as edit_lift80.py makes it"""
import sys, os, time, torch, importlib
K = os.path.abspath(sys.argv[1]); C = '/content/ink10/'; W = C + 'box/'; sys.path[:0] = [K, W + 'speed2', W + 'free', W + 'opt/v5']; sys.path.append(C + 'planar'); os.makedirs(C + 'planar/libs', exist_ok=True); os.environ.update(VILLA=W + 'v3kit/src', READER3=W + 'v3kit/reader-v3.pth', NORMS_DIR=C + 'planar/libs', NVCC=C + 'venv2/lib/python3.13/site-packages/nvidia/cu13/bin/nvcc')
import both6 as N, chain as M
@torch.inference_mode()
def main(what=('V3', 'V5'), sizes=(8, 16)):
    q = torch.load(C + 'squares.pt'); T5, U5, T3 = (t.cuda().float() for t in torch.load(C + 'ref32_2.pt')); s_ = torch.sigmoid; print(torch.cuda.get_device_name(), flush=True)
    for r in what:
        x = q[r.lower()]
        if r == 'V5': from reader_v5.network import load_reader; w = load_reader(W + 'reader-v5.pt')
        else: w = N.planar(os.environ['READER3'])
        for name in ('ten_new', 'ten_climb'):
            ten = importlib.import_module(name); f = ten.Ten(w, half=True) if r == 'V5' else ten.Planar(w, half=True); o = f(x[:2].cuda()); y, over = o[0], o[-1]; T = T5 if r == 'V5' else T3; d = (s_(y.float()) - s_(T)).abs(); g = (y.float() - T).abs(); again = all(torch.equal(f(x[:2].cuda())[0], y) for _ in range(20)); bad = x[:2].clone(); bad[0, 0, 8, 200, 200] = float('nan')
            print(f'{name} {r}: ink against 32 bits: mean {float(d.mean()):.3e}, most {float(d.max()):.3e}; logits mean {float(g.mean()):.3e}, most {float(g.max()):.3e}' + (f'; offset {float((o[1] - U5).abs().mean()):.2e}' if r == 'V5' else '') + f'; marks {[int(v) for v in over]}, with a planted NaN {[int(v) for v in f(bad.cuda())[-1]]}; 20 passes the same: {again}', flush=True)
            for n in sizes: X = x[torch.arange(n) % x.shape[0]].cuda(); t = M.meter(lambda: f(X), 1.); print(M.say(f'{name} {r} {n} squares', t), f'| {t[0] * 2 / n:.3f} ms a pair, {t[2] * 2 / n:.3f} J', flush=True)
            del f, o, y; torch.cuda.empty_cache()
if __name__ == '__main__': main(tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('V3', 'V5'), tuple(map(int, sys.argv[3].split(','))) if len(sys.argv) > 3 else (8, 16))
