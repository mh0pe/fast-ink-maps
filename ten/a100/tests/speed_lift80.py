"""this lane's steps through lift80.py's calls: ms, joules, watts, clock, a second each. speed4.py library [squares] [sizes]"""
import sys, os, ctypes, torch
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]; import chain as K, lift80 as U
def others():
    """who else is on the card"""
    import subprocess; return subprocess.run('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.split('\n')
def main(so, squares=(8, 16), only=None, long=1.):
    L = U.setup(ctypes.CDLL(os.path.abspath(so))); q = torch.cuda.current_stream().cuda_stream; print('on the card before:', [o for o in others() if o], flush=True)
    with torch.inference_mode():
        for B in squares:
            tot = [0, 0]; g = torch.Generator('cuda').manual_seed(2); N = lambda *s: torch.randn(s, generator=g, device='cuda'); over = torch.zeros(B, dtype=torch.int32, device='cuda'); book = torch.zeros((B, 320, 3), dtype=torch.int64, device='cuda')
            for nm in only or list(K.LEVELS) + ['end']:
                if nm == 'end': x = N(B, 384, 24, 4, 2, 8, 8).half(); T = K.table(None, B, 32, 384 * 384); n = (32, torch.ones(32, device='cuda'), torch.zeros(32, device='cuda'), 1e-5); v = N(32); go = lambda: U.end(L, q, True, x, T, n, v, .1)
                else:
                    CI, C, h = K.LEVELS[nm]; H = 2 * h; W = U.level(((N(4 * C, CI, 1, 1) / CI ** .5).half(), N(C) * .3, ((N(C, 2 * C, 3, 3) / (18 * C) ** .5).half(), None, (C, None, None, 1e-5), 1)))
                    if W is None: continue
                    first = CI == 320 and C == 320 or nm == '48' and U.level(((N(4 * 320, 320, 1, 1)).half(), N(320), (N(320, 640, 3, 3).half(), None, (320, None, None, 1e-5), 1))) is None; x = N(B, h, h // 16, CI // 8, 2, 8, 8).half() if h % 16 == 0 else N(B, CI, h, h).half().contiguous(memory_format=torch.channels_last); k = N(B, C, H, H).half().contiguous(memory_format=torch.channels_last); n = (CI, torch.ones(CI, device='cuda'), torch.zeros(CI, device='cuda'), 1e-5); T = None if first else K.table(None, B, CI, h * h); go = lambda: U.up(L, q, True, x, T, n, W, k, lambda b, G: book.data_ptr(), over)
                go(); r = K.meter(go, long); tot[0] += r[0]; tot[1] += r[2]; print(K.say(f'step {nm} {B} squares', r), flush=True)
            print(f'{os.path.basename(so)} together {B} squares {tot[0]:.3f} ms {tot[1]:.4f} J, {K.degrees()} degrees', flush=True)
    print('on the card after:', [o for o in others() if o], flush=True)
if __name__ == '__main__': print(torch.cuda.get_device_name()); main(sys.argv[1], tuple(map(int, sys.argv[2].split(','))) if len(sys.argv) > 2 else (8, 16), sys.argv[3].split(',') if len(sys.argv) > 3 else None)
