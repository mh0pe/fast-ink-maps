"""Do the checks of a run on the A100 stop it when they should? In the unpacked pack: python guards80.py BASE ITEMS.json quick|draw   (ITEMS: one small sheet of PHerc. 841)
quick: refusals that need no drawing. draw: a run whose known sheet comes out another way must leave no map behind; a run that broke off must be finished by `skip` with the same bytes."""
import glob, hashlib, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); BASE, ITEMS, WAY = sys.argv[1:4]; res = {}
def refused(name, word, f):
    try: f(); res[name] = 'NOT REFUSED'
    except AssertionError as e: res[name] = 'refused' if word in str(e) else 'refused for another reason: ' + str(e)[:200]
def quick():
    import maps80; maps80.setup(os.path.abspath(BASE)); import torch, both10 as B, sheet10 as S, eights; one = json.load(open(ITEMS)); cap = torch.cuda.get_device_capability
    for s in ('PHerc0139', 'PHerc0009B', 'PHerc1447', 'PHerc1667', 'PHercParis3'): refused('closed scroll ' + s, 'no maps of this scroll', lambda: S.windows([dict(one[0], scroll=s)], None))
    refused('the same name twice', 'two sheets with one name', lambda: S.windows(one + one, None))
    torch.cuda.get_device_capability = lambda *a: (10, 3); refused('another card', 'this pack is for an A100', B.sizes); torch.cuda.get_device_capability = cap
    refused('twelve squares at a time', 'multiples of eight', lambda: eights.eight(12)); res['eight, sixteen, thirty-two squares'] = [(eights.eight(n), eights.parts)[1] for n in (8, 16, 32)]
    free = torch.cuda.mem_get_info()[0]; x = torch.empty(int(free - 14e9), dtype=torch.uint8, device='cuda'); refused('fourteen GB free', 'of the card are free', B.sizes); del x; res['sizes with what is free now'] = [round(torch.cuda.mem_get_info()[0] / 1e9, 1), B.sizes()]
    refused('nothing stored for these readers', 'no stored maps of the known sheet', lambda: none(S, one))
def none(S, one):
    p = HERE + '/check10/maps.json'; b = open(p).read(); open(p, 'w').write('{}')
    try: S.draw(one, 'none', maps='/tmp/g/none', keep='/tmp/g/keep', libs=os.path.abspath(BASE) + '/libs')
    finally: open(p, 'w').write(b)
def draw():
    P = lambda kit, *a: subprocess.run([sys.executable, '-B', kit + '/maps80.py', os.path.abspath(BASE), os.path.abspath(ITEMS), *a], capture_output=True, text=True); png = lambda d: sorted(f for q in ('png', 'npz') for f in glob.glob(f'{d}/**/*.{q}', recursive=True)); md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
    k = '/tmp/g/kit'; shutil.copytree(HERE, k); p = k + '/check10/maps.json'; m = json.load(open(p)); (key, v), = m.items(); v['__v3h__rev.png'] = '0' * 32; json.dump(m, open(p, 'w')); r = P(k, 'wrong', '/tmp/g/wrong')
    res['known sheet comes out another way'] = dict(exit=r.returncode, says='the known sheet came out another way' in r.stderr, maps_left=len(png('/tmp/g/wrong')))
    r = P(HERE, 'one', '/tmp/g/one'); F = png('/tmp/g/one'); a = {f: md(f) for f in F}; res['a run'] = dict(exit=r.returncode, files=len(F), wrong=r.stderr[-300:] if r.returncode else ''); gone = [f for f in F if '__v3h__rev' in f][:1]; [os.remove(f) for f in gone]
    r = P(HERE, 'rest', '/tmp/g/one', 'skip'); b = {f: md(f) for f in png('/tmp/g/one')}; o = json.loads(r.stdout) if not r.returncode else {}; res['broke off, finished with skip'] = dict(exit=r.returncode, taken_away=len(gone), windows_drawn=o.get('windows'), there_already=o.get('already_there'), same_bytes=a == b)
shutil.rmtree('/tmp/g', ignore_errors=True); os.makedirs('/tmp/g', exist_ok=True); dict(quick=quick, draw=draw)[WAY](); print(json.dumps(res, indent=0))
