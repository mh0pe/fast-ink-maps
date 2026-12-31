"""The drawing programs of ../run as the A100's pack needs them: python names80.py FOLDER changes the copies there (build80.sh does it). The originals stay as they are: the B300's approved packs are made of them. Stops if a place isn't found.
- Names. The A100's maps differ from the B300's in the last digits, so they are another version and carry names of their own: __v5r1h__ and __v3h__ where the B300 has __v5r1g__ and __v3g__.
- An A100 only. On another card the last digits would be that card's, under the A100's names.
- sheet10.state() counts the A100's own steps too, so that a change there asks for the known sheet again.
- Squares at a time by what is free on the card now, because other work may share it: 32, 16 or 8. A map has the same bytes with each (eights.py).
- Places from the environment, if it names them: READER5, READER3, VILLA, NORMS_DIR, NVCACHE, NVCC (maps80.py sets them).
- The sources of steps for other cards aren't in this pack: state() and build10.py do without them. No prices: Colab's is a fixed fee."""
import os, sys
D = sys.argv[1]
def change(f, *pairs):
    s = open(f'{D}/{f}').read()
    for a, b, n in pairs: assert s.count(a) == n, (f, s.count(a), a[:140]); s = s.replace(a, b)
    open(f'{D}/{f}', 'w').write(s)
def rename(f):
    s = open(f'{D}/{f}').read(); n = s.count('v5r1g') + s.count('v3g')
    if n: open(f'{D}/{f}', 'w').write(s.replace('v5r1g', 'v5r1h').replace('v3g', 'v3h'))
    return n
if __name__ == '__main__':
    n = {f: k for f in sorted(os.listdir(D)) if f.endswith('.py') and (k := rename(f))}; assert set(n) >= {'both10.py', 'sheet10.py', 'compare10.py'}, n; print('names changed:', n)
    change('both10.py', ('import os, sys, json, time, zlib,', 'import gc, os, sys, json, time, zlib,', 1), ("w5='/w/reader-v5.pt'", "w5=os.environ.get('READER5', '/w/reader-v5.pt')", 2), ('''    """squares at a time for V5 and V3, lines, pieces ahead: what the card holds"""
    return (16, 32, 2, 4) if torch.cuda.get_device_properties(0).total_memory > 6e10 else (4, 8, 1, 2)
''', '''    """squares at a time for V5 and V3, lines, pieces ahead: by what is free on the card now, other work may share it; a map doesn't depend on it"""
    c = torch.cuda.get_device_capability(); assert c == (8, 0), f"this pack is for an A100: this card ({torch.cuda.get_device_name()}) would draw other last digits under the A100's names"
    run.last = None; gc.collect(); torch.cuda.empty_cache(); free = torch.cuda.mem_get_info()[0] / 1e9; assert free > 16, f'only {free:.1f} GB of the card are free, a run needs 17: other work is on it'; return (32, 32, 1, 1) if free > 34 else (16, 16, 1, 1) if free > 24 else (8, 8, 1, 1)
''', 1),
        ("(x or y for x, y in zip((nb5, nb3, ns, ahead), a)); lib();", "(x or y for x, y in zip((nb5, nb3, ns, ahead), a)); assert nb5 % 8 == 0 == nb3 % 8, 'squares at a time: only multiples of eight give the same bytes (eights.py)'; lib();", 1))
    change('sheet10.py', ('RATE = dict(card=8.99, core=.0473, gb=.008)', 'RATE = dict(card=0., core=0., gb=0.)', 1),
        ("os.environ.update(VILLA='/w/v3kit/src', READER3='/w/v3kit/reader-v3.pth', NORMS_DIR='/tmp/n', NVCC='/usr/local/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc')", "[os.environ.setdefault(*k) for k in dict(VILLA='/w/v3kit/src', READER3='/w/v3kit/reader-v3.pth', NORMS_DIR='/tmp/n').items()]", 1),
        ("quick10.fetch('/w/reader-v5.pt', os.environ['READER3'])", "quick10.fetch(os.environ.get('READER5', '/w/reader-v5.pt'), os.environ['READER3'])", 1),
        ("        if f == 'ten.py': K = next(ast.literal_eval(n.value) for n in ast.parse(open(HERE + '/ten.py').read()).body if isinstance(n, ast.Assign) and n.targets[0].id == 'KITS')\n",
         "        if f == 'ten.py': t = ast.parse(open(HERE + '/ten.py').read()).body; K = next(ast.literal_eval(n.value) for n in t if isinstance(n, ast.Assign) and n.targets[0].id == 'KITS'); u = next(n.value for n in t if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'KITS.update'); K.update((k.arg, ast.literal_eval(k.value)) for k in u.keywords)\n", 1),
        ("cache='/w/ten/run/nvcache'", "cache=os.environ.get('NVCACHE', '/w/ten/run/nvcache')", 1),
        ("for f in sorted(F | {x for s in K.values() for x in s} | {'map10.cu'})", "for f in sorted(F | {x for s in K.values() for x in s} | {'map10.cu'}) if os.path.exists(f'{HERE}/{f}')", 1),
        ("vector=8, gb=None, t0=None, machine=(4, 32), libs='/w/ten/run/lib_103'", "vector=8, gb=4, t0=None, machine=(4, 32), libs='/w/ten/run/lib_80'", 1))
    change('build10.py', ('    for name, src in K.items(): c = ', "    for name, src in ((n, s) for n, s in K.items() if all(os.path.exists(f'{D}/{f}') for f in s)): c = ", 1))
