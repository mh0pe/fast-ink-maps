"""where today's program and the rewrite's separate steps stand on this card: ms for two squares of both readers, on real squares of a testing sheet (841), and how far each is from 32-bit arithmetic"""
import sys, os, json, time, torch
T0 = time.time(); r = {}; R = '/content/ink10/'; B_ = R + 'box/'
sys.path[:0] = [R + 'k', B_ + 'speed2', B_ + 'free', B_ + 'opt/v5']; os.makedirs(R + 'libs', exist_ok=True)
os.environ.update(VILLA=B_ + 'v3kit/src', READER3=B_ + 'v3kit/reader-v3.pth', NORMS_DIR=R + 'libs', NVCC=[p for p in (R + 'venv2/lib/python3.13/site-packages/nvidia/cu13/bin/nvcc', '/usr/local/cuda/bin/nvcc') if os.path.exists(p)][0])
def ms(f, n=6, warm=2): [f() for _ in range(warm)]; torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); [f() for _ in range(n)]; b.record(); b.synchronize(); return a.elapsed_time(b) / n
def d(a, b): s = torch.sigmoid; x = (s(a.float()) - s(b.float())).abs(); return [round(float(x.mean()), 7), round(float(x.max()), 5)]
f_ = lambda y: (lambda y: y[0] if isinstance(y, (list, tuple)) else y)(y['ink'] if isinstance(y, dict) else y).float()
def save(): json.dump(r, open(R + 'base80.json', 'w'), indent=1)
@torch.inference_mode()
def main(what=('today', 'steps'), sizes=(2, 4, 8)):
    import subprocess, both5 as O, v5_graphs2_t as S, v5_last as N5; from reader_v5 import infer as I; from reader_v5.network import load_reader
    r['card'] = [torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, torch.backends.cudnn.version()]; r['others on the card'] = subprocess.run('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip(); q = torch.load(R + 'squares.pt'); x5, x3 = q['v5'].cuda(), q['v3'].cuda()
    if 'today' in what:
        m = S.load(B_ + 'reader-v5.pt'); S.MODE_ = S.MODE; r['today: norm steps, last steps'] = [S.MODE, repr(N5.use(m))[:80]]; m3 = O.load3(); r['today: V3 norms'] = str(O.load3.quick)[:80]; r['ready'] = round(time.time() - T0, 1); save()
        for b in sizes:
            def v5():
                with I._amp('cuda'): return m(x5[:b])
            def v3():
                with torch.autocast('cuda', dtype=torch.float16): return m3(x3[:b])
            for n, f in (('V5', v5), ('V3', v3)):
                try: r[f'today {n}, {b} squares at a time: ms a pair'] = round(ms(f, 4) * 2 / b, 2)
                except Exception as e: r[f'today {n} {b}'] = repr(e)[:200]
                torch.cuda.empty_cache(); save()
        Y5, Y3 = v5(), v3() if b <= 8 else None; r['Y'] = True; torch.save([Y5[0].cpu(), Y5[1].cpu(), f_(Y3).cpu()], R + 'today_out.pt'); del m, m3, Y5, Y3; torch.cuda.empty_cache()
    if 'steps' in what:
        import ten, both6 as N; m = load_reader(B_ + 'reader-v5.pt'); s5 = ten.Ten(m, half=True, flow=False); w = N.planar(os.environ['READER3']); s3 = ten.Planar(w, half=True, flow=False); r['steps ready'] = round(time.time() - T0, 1); save()
        for b in sizes:
            for n, f in (('V5', lambda: s5(x5[:b])), ('V3', lambda: s3(x3[:b]))):
                try: r[f'separate steps {n}, {b} squares: ms a pair'] = round(ms(f, 4) * 2 / b, 2)
                except Exception as e: r[f'steps {n} {b}'] = repr(e)[-300:]
                torch.cuda.empty_cache(); save()
        Z5, Z3 = s5(x5), s3(x3); T5, _, T3 = torch.load(R + 'today_out.pt'); r['V5 separate steps against today'] = d(Z5[0].cpu(), T5); r['V3'] = d(Z3[0].cpu(), T3); r['too large'] = [Z5[2].tolist(), Z3[1].tolist()]
    r['seconds'] = round(time.time() - T0, 1); save(); return r
if __name__ == '__main__': print(json.dumps(main(tuple(sys.argv[1].split(',')) if len(sys.argv) > 1 else ('today', 'steps')), indent=1))
