"""which step takes how long on this card: one pass of each reader under the profiler"""
import sys, os, json, gzip, collections, torch
import base80 as A; R = A.R
@torch.inference_mode()
def main(b=8, flow=False, tag=''):
    import ten, both6 as N, speed1; from reader_v5.network import load_reader; q = torch.load(R + 'squares.pt'); m = load_reader(A.B_ + 'reader-v5.pt'); o = []
    for n, f, x in (('V5', ten.Ten(m, half=True, flow=flow), q['v5']), ('V3', ten.Planar(N.planar(os.environ['READER3']), half=True, flow=flow), q['v3'])):
        p = R + f'trace_{n}{tag}.json.gz'; speed1.trace(f, x[:b].cuda(), p, ten); E = json.load(gzip.open(p))['traceEvents']; ann = {}
        L = [e for e in E if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memset', 'gpu_memcpy')]; L.sort(key=lambda e: e['ts']); U = [e for e in E if e.get('cat') == 'user_annotation']; rt = {e['args']['correlation']: e for e in E if e.get('cat') in ('cuda_runtime', 'cuda_driver') and 'correlation' in e.get('args', {})}
        busy = sum(e['dur'] for e in L) / 1000; o.append(f'{n} {b} squares: busy {busy:.2f} ms, from first to last {(L[-1]["ts"] + L[-1]["dur"] - L[0]["ts"]) / 1000:.2f}, steps {len(L)}')
        for k, e in enumerate(L):
            c = rt.get(e.get('args', {}).get('correlation')); w = [u for u in U if c and u['tid'] == c['tid'] and u['ts'] <= c['ts'] <= u['ts'] + u['dur']]; w = min(w, key=lambda u: u['dur'])['name'] if w else '-'; o.append(f'{k:4d} {e["dur"] / 1000:.4f}  {w[:78]} | {e["name"][:46]}')
    open(R + f'trace{tag}.txt', 'w').write('\n'.join(o)); return o
if __name__ == '__main__': main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
