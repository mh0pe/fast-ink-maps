"""The drawing programs of ../run for the selected GPU: [SAME=1] python3 names100.py FOLDER changes the copies there (build100.sh does it). The originals stay as they are: the B300's approved pack is made of them. Stops if a place isn't found.
- Names. Until a B200's maps were compared with the approved B300 maps they carry names of their own, __v5r1k__ and __v3k__. SAME=1: the B300's names, __v5r1g__ and __v3g__ (build100.sh asks for the comparison first); then the known sheet is checked in every run and nothing can be stored any more.
- A matching GPU and 16 squares at a time for V5 and 32 for V3 only, as on the B300 whose maps were approved: NVIDIA's own convolution chooses its way of adding by the kind of card, by the number of pictures, and where the card refuses it memory.
- Nothing is compiled when a run starts: every step is in the pack. One that is missing is named and stops the run.
- Places from the environment, if it names them: READER5, READER3, VILLA, NORMS_DIR, NVCACHE, NVCC (maps100.py sets them). CARD_PER_HOUR: what the machine costs, for `cents` in the record."""
import os, sys
D = sys.argv[1]; TARGET = os.environ.get('INK_SM', '100'); SAME = os.environ.get('SAME') == '1'; V5, V3 = ('__v5r1g__', '__v3g__') if SAME else ('__v5r1k__', '__v3k__'); MINE = 'names100.py', 'pack100.py', 'maps100.py'
if TARGET not in ('100', '103'):
    raise ValueError(f'Unsupported build target: {TARGET}')
F = [f for f in sorted(os.listdir(D)) if f.endswith('.py') and f not in MINE]
def change(f, *pairs):
    s = open(f'{D}/{f}').read()
    for a, b in pairs: assert s.count(a) == 1, f'{f}: {s.count(a)} places instead of one: {a[:160]}'; s = s.replace(a, b)
    open(f'{D}/{f}', 'w').write(s)
def rename(f):
    s = open(f'{D}/{f}').read(); n = s.count('__v5r1g__') + s.count('__v3g__')
    if n: open(f'{D}/{f}', 'w').write(s.replace('__v5r1g__', V5).replace('__v3g__', V3))
    return n
READER5 = "os.environ.get('READER5', '/w/reader-v5.pt')"; COMPILER = "os.path.basename(os.environ.get('NVCC', '')) == 'nvcc'"
change('pack100.py', ("TARGET = '100'", f"TARGET = '{TARGET}'"))
n = {f: k for f in F if (k := rename(f))}; assert set(n) >= {'both10.py', 'sheet10.py'}, n; print('names of the maps:', V5, 'and', V3, n)
change('both10.py', ('import os, sys, json, time, zlib,', 'import gc, pack100, os, sys, json, time, zlib,'), ("def load(w5='/w/reader-v5.pt',", f'def load(w5={READER5},'), ("out5, out3, w5='/w/reader-v5.pt',", f'out5, out3, w5={READER5},'),
    ("    if so is None:\n", f"    if so is None:\n        assert {COMPILER}, f'{{name}} is not in this pack: map10.cu was changed after it was built (build100.sh makes it; or set NVCC to an nvcc)'\n"),
    ('''    """squares at a time for V5 and V3, lines, pieces ahead: what the card holds"""
    return (16, 32, 2, 4) if torch.cuda.get_device_properties(0).total_memory > 6e10 else (4, 8, 1, 2)
''', '''    """squares at a time for V5 and V3, lines, pieces ahead: the B300's. The squares belong to the last digits and are never others; the card must have room for them"""
    pack100.card(); run.last = None; gc.collect(); torch.cuda.empty_cache(); free = torch.cuda.mem_get_info()[0] / 1e9; assert free > 65, f'only {free:.0f} GB of the card are free, a run needs up to 61 (measured on a B300): other work is on it'; return 16, 32, 2, 4
'''),
    ("zip((nb5, nb3, ns, ahead), a)); lib();", "zip((nb5, nb3, ns, ahead), a)); assert (nb5, nb3) == (16, 32), f'{nb5} squares at a time for V5 and {nb3} for V3 were never compared with the approved maps, only 16 and 32'; lib();"))
change('sheet10.py', ('import os, sys, json, time, zlib, glob, hashlib,', 'import pack100, shutil, os, sys, json, time, zlib, glob, hashlib,'),
    ('RATE = dict(card=0., core=0., gb=0.)          # dollars an hour', "RATE = dict(card=float(os.environ.get('CARD_PER_HOUR', 0)), core=0., gb=0.)          # what the whole machine costs an hour. 0: not told, then `cents` says nothing"),
    ("def ready_place(kit=HERE, libs='/w/ten/run/lib_103', cache='/w/ten/run/nvcache'):", 'def ready_place(kit=HERE, libs=None, cache=None):'),
    ("os.makedirs('/tmp/n', exist_ok=True); os.environ.update(VILLA='/w/v3kit/src', READER3='/w/v3kit/reader-v3.pth', NORMS_DIR='/tmp/n', NVCC='/usr/local/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc')", "[os.environ.setdefault(*k) for k in dict(VILLA='/w/v3kit/src', READER3='/w/v3kit/reader-v3.pth', NORMS_DIR='/tmp/ink-steps', NVCC=HERE + '/no_compiler.sh').items()]"),
    ("sys.path[:0] = [p for p in (kit, '/w/speed2', '/w', '/opt/v5') if p not in sys.path]", "sys.path[:] = [kit] + [p for p in sys.path if p != kit] + [p for p in ('/w/speed2', '/w', '/opt/v5') if p not in sys.path]"),          # the pack's own programs before any others of the same name
    ("quick10.start(cache); quick10.fetch('/w/reader-v5.pt', os.environ['READER3'])", f"quick10.start(cache or os.environ.get('NVCACHE', f'/w/ten/run/nvcache_{{pack100.TARGET}}')); quick10.fetch({READER5}, os.environ['READER3'])"),
    ("mine = {w for w, *_ in build10.wanted(kit)}          # the readers' ready-made steps: those of these very sources, and the three small ones of today's program", f"lost = [w for w, *_ in build10.wanted(kit) if not os.path.exists(f'{{kit}}/{{w}}')]; assert not lost or {COMPILER}, f'not in this pack: {{lost}}: a source was changed after it was built'          # every step lies in the pack, the three small ones of today's program too"),
    ("ready_place.libs = [p.submit(shutil.copy, f, '/tmp/n/') for f in glob.glob(libs + '/*.so') for n in [os.path.basename(f)] if (n in mine or n.startswith(('v5last_', 'norms_'))) and not os.path.exists('/tmp/n/' + n)]", 'ready_place.libs = [p.submit(pack100.todays_steps, kit)]'),
    ("machine=(4, 32), libs='/w/ten/run/lib_103', skip=False", 'machine=(4, 32), libs=None, skip=False'), ('(once after every change of the readers).', "(once after every change of the readers; refused where the B300's names are used)."),
    ('    t0 = t0 or time.time(); up =', "    assert FIVE[0][1] != '__v5r1g__fwd.png' or check is True, \"this pack draws under the B300's names: the known sheet is checked in every run and nothing is stored\"\n    t0 = t0 or time.time(); up ="),
    ("lap('card open'); R['sheets'] = A;", "lap('card open'); pack100.card(); R['sheets'] = A;"),
    ("zip(f, FIVE)}); [os.remove(p) for p in f]", "zip(f, FIVE)}); known or [os.makedirs(f'{maps}/prof/{run}_known', exist_ok=True), *(shutil.copy(p, f'{maps}/prof/{run}_known/') for p in f)]; [os.remove(p) for p in f]"),          # where nothing was stored yet, the five files are kept: they can then be compared number by number later
    ("f'the known sheet came out another way: {bad}'", "f'the known sheet came out another way: {bad}; this machine: {pack100.versions()}'"),
    ("card=torch.cuda.get_device_name(), ready=r['ready'],", "card=torch.cuda.get_device_name(), versions=pack100.versions(), packs_files_as_the_b300=pack100.packing(), memory_refused=torch.cuda.memory_stats().get('num_ooms', 0), ready=r['ready'],"))
target_tuple = "(('100', '103') if name == 'ten' else ('100a', '103a'))" if TARGET == '100' else "(('103',) if name == 'ten' else ('103a',))"
change('build10.py',
    ("sys.path[:0] = [p for p in ('/w/speed2', '/w', '/opt/v5') if p not in sys.path]", "sys.path += [p for p in ('/w/speed2', '/w', '/opt/v5') if p not in sys.path]"),
    ("(('103', '86') if name == 'ten' else ('103a',))", target_tuple),
    ("def todays(card='103'):", f"def todays(card='{TARGET}'):"))
forbidden = ('lib_100', "'100", '100a', '(10, 0)', 'lib_103') if TARGET == '103' else ('lib_103', 'lib_100')
left = [f'{f}: {line.strip()[:120]}' for f in F for line in open(f'{D}/{f}')
        if any(s in line for s in forbidden)]
assert not left, f'still asks for another card: {left}'
