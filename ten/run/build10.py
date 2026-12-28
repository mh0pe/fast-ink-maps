"""makes the libraries that the packed readers ask for and that nobody has made yet, all at once, on a processor machine: the card never has to compile. The list is read from ten.py (KITS: library: its sources; the last one is compiled), the names as ten.py builds them: name_card_checksum.so"""
import ast, glob, os, subprocess, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
def wanted(D):
    """[(file name, what to compile, for which card)]"""
    K = next(ast.literal_eval(n.value) for n in ast.parse(open(D + '/ten.py').read()).body if isinstance(n, ast.Assign) and n.targets[0].id == 'KITS'); o = []
    for name, src in K.items(): c = f"{zlib.crc32(''.join(open(f'{D}/{f}').read() for f in src).encode()):08x}"; o += [(f'{name}_{a}_{c}.so', src[-1], a) for a in (('103', '86') if name == 'ten' else ('103a',))]
    return o
def todays(card='103'):
    """the three small libraries of today's program, which it would compile on the card: [(file name, its source, for which card, more flags)]"""
    sys.path[:0] = [p for p in ('/w/speed2', '/w', '/opt/v5') if p not in sys.path]; import v5_last, v5_graphs2_t; u = os.getuid(); c = lambda m: zlib.crc32(m.CU.encode()); o = []
    for m, w, more in [(v5_last, f'v5last_{u}_{card}_{k}_', [f'-DSPREAD={k}']) for k in (8, 16)] + [(v5_graphs2_t, f'norms_{u}_{card}_', [])]: f = f'/tmp/{w}.cu'; open(f, 'w').write(m.CU); o.append((f'{w}{c(m)}.so', f, card, more))
    return o
def main(D='/tmp/ten', root='/w/ten/run/', nvcc=None, today=True):
    nvcc = nvcc or os.environ.get('NVCC') or '/usr/local/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc'; t = time.time(); R = dict(there=[], made={}, failed={})
    def one(j):
        w, src, a, *more = j; d = f'{root}lib_{a[:-1] if a.endswith("a") else a}/'; os.makedirs(d, exist_ok=True); u = time.time()
        if any(os.path.exists(p + w) for p in (D + '/', d)): R['there'].append(w); return
        r = subprocess.run([nvcc, '-O3', '-std=c++17', '-shared', '-Xcompiler', '-fPIC', '-gencode', f'arch=compute_{a},code=sm_{a}', *(more[0] if more else []), src if src[0] == '/' else f'{D}/{src}', '-o', '/tmp/' + w], capture_output=True, text=True)
        if r.returncode: R['failed'][w] = r.stderr[-800:]
        else: subprocess.run(['cp', '/tmp/' + w, d + w + '.new'], check=True); os.replace(d + w + '.new', d + w); R['made'][w] = round(time.time() - u, 1)
    J = wanted(D)
    if today:
        try: J += todays()
        except Exception as e: R['today\'s libraries: not made'] = repr(e)[:300]
    with ThreadPoolExecutor(9) as p: list(p.map(one, J))
    R['s'] = round(time.time() - t, 1); return R
if __name__ == '__main__': print(main(*sys.argv[1:]))
