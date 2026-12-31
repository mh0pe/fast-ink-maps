"""python approved100.py PACK BASE RES LAYERS OUT: does this card give the approved B300 maps? The approved pack (kit15a, readers 77fe66e6) drew them on a B300 on 24 December 2026, 19:11 UTC, from published layers of testing papyrus: three pieces of 841, two windows of 814. The same five windows are drawn here from the same public layers, both readers, front and back, also as 16-bit pictures, and compared with approved15.json (sums of files and of the numbers in them) and with the 16-bit pictures of one piece (approved15/).
Then both readers alone for a few seconds, with the squares of the last batches (speed100.py).
RES/approved.json: the record. RES/ours.json: {file: md5} of what was drawn here, as same100.py wants it. RES/differ841.npz: where numbers differ, this card's 16-bit numbers minus the B300's, for the piece in approved15/."""
import sys, os, json, time, glob, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(HERE); from job100 import Record, begin, rest; import numpy as np
W = {'/in/pub/20260220213127.vol': ('20260220213127', 0, None), '/in/pub/20260220214732.vol': ('20260220214732', 0, None), '/in/pub/20260221022814.vol': ('20260221022814', 0, None), '/in/p814/20250925212701x00000.vol': ('20250925212701', 0, 4096), '/in/p814/20250925212701x03584.vol': ('20250925212701', 3584, None)}
if os.environ.get('SCROLLS') == '841': W = {k: v for k, v in W.items() if '/pub/' in k}          # a machine that may read PHerc. 841 only
g = lambda n, a='__v5r1g__', b='__v3g__': n.replace('__v5r1k__', a).replace('__v3k__', b)                                # the B200's own names, until the bytes were compared
def numbers(f):
    """what a file says, apart from how it is packed"""
    import cv2
    if f.endswith('.npz'): z = np.load(f); return [z[k] for k in ('fwd', 'rev')]
    a = cv2.imread(f, cv2.IMREAD_UNCHANGED); assert a is not None, f; return [a]
def sums(f): h = hashlib.sha256(); [h.update(f'{a.dtype.str}{a.shape}'.encode() + np.ascontiguousarray(a).tobytes()) for a in numbers(f)]; return [hashlib.md5(open(f, 'rb').read()).hexdigest(), h.hexdigest()]
def wait(LAYERS, s=240):
    """the layers are fetched beside the first parts"""
    t = time.time(); want = sorted({k for k, *_ in W.values()})
    while (left := [k for k in want if not os.path.exists(f'{LAYERS}/{k}.npy')]):
        assert time.time() - t < s and not os.path.exists(LAYERS + '/failed'), f'no layers: {left}'
        time.sleep(.5)
    return round(time.time() - t, 1)
def look(OUT, known):
    """every file against the approved one"""
    o = dict(files=0, same_bytes=0, same_numbers=0, differ=[]); ours = {}
    for f in sorted(glob.glob(OUT + '/n[35]/*/*')):
        n = os.path.relpath(f, OUT); a = sums(f); ours[n] = a[0]; b = known.get(g(n)); assert b, f'no approved map to compare with: {n}'; o['files'] += 1; o['same_bytes'] += a[0] == b[0]; o['same_numbers'] += a[1] == b[1]; a[1] != b[1] and o['differ'].append(n)
    o['approved files not drawn'] = sorted(set(known) - set(map(g, ours))); return o, ours
def far(OUT, RES):
    """how far the numbers lie apart in the piece whose 16-bit pictures travel with the job; the redrawn square's place apart from the rest"""
    o = {}; D = {}
    for f in sorted(glob.glob(HERE + '/approved15/*.png')):
        n = os.path.basename(f); r = 'n5' if 'v5' in n else 'n3'; m = [p for p in glob.glob(f'{OUT}/{r}/pub/*') if g(os.path.basename(p)) == n]
        if not m: o[n] = 'not drawn'; continue
        a, b = (numbers(x)[0].astype('i4') for x in (m[0], f)); d = a - b; D[n[:-4]] = d; e = np.abs(d); bad = e > 0; y, x = np.nonzero(e == e.max()); o[n] = dict(numbers=int(e.size), differ=int(bad.sum()), largest=round(float(e.max()) / 65535, 6), mean=float(f'{e.mean() / 65535:.3g}'), largest_at=[int(y[0]) * 4, int(x[0]) * 4], rows=[int(v) * 4 for v in np.nonzero(bad.any(1))[0][[0, -1]]] if bad.any() else [], columns=[int(v) * 4 for v in np.nonzero(bad.any(0))[0][[0, -1]]] if bad.any() else [])
        if n.endswith('v5r1g__rev_16.png'): e[96:192, 144:240] = 0; o[n]['largest outside the redrawn square (384, 576)'] = round(float(e.max()) / 65535, 6)
    if any(d.any() for d in D.values()): np.savez_compressed(RES + '/differ841.npz', **{k: d.astype('i4') for k, d in D.items()})
    return o
def main(PACK, BASE, RES, LAYERS, OUT):
    R = Record(RES + '/approved.json'); known = {k: v for k, v in json.load(open(HERE + '/approved15.json')).items() if any('/' + '/'.join(f.split('/')[2:])[:-4] + '__' in k for f in W)}; torch, B, ten, m = begin(PACK, BASE); import pack100, cv2; R['card'] = [torch.cuda.get_device_name(), m.info]; R['versions'] = pack100.versions(); R['packs files as the B300\'s machine did (pictures, numbers)'] = pack100.packing(); R['waited for the layers, s'] = R.step('layers', wait, LAYERS); v = {}
    def layers(f): k, a, b = W[f]; k in v or v.setdefault(k, np.load(f'{LAYERS}/{k}.npy', mmap_mode='r')); return torch.from_numpy(np.ascontiguousarray(v[k][:, :, a:b])).cuda()
    def draw(): r = B.run(list(W), '', OUT + '/n5', OUT + '/n3', layers=layers, twins=False, sixteen=True); r['V3 and V5, ms a pair of squares, drawing time'] = round(r['drawing'] * 2000 / r['squares']['v5'], 3); return r
    if 'error' in R.step('drawn', draw): return 1
    def compare(): o, ours = look(OUT, known); json.dump(ours, open(RES + '/ours.json', 'w'), indent=0); return o
    c = R.step('against the approved B300 maps', compare); R.step('how far apart (one piece of 841)', far, OUT, RES); R['ANSWER'] = 'could not compare' if 'error' in c else f"{c['same_bytes']} of {c['files']} files have the approved bytes, {c['same_numbers']} the approved numbers"; print(R['ANSWER'], flush=True)
    expected = 27 if os.environ.get('SCROLLS') == '841' else len(known)
    R.save()
    if any(c.get(field) != expected for field in ('files', 'same_bytes', 'same_numbers')):
        return 1
    import speed100
    R.step('at rest', rest, m)
    R.step('readers alone', speed100.alone, torch, m, B.run.last, 1.2)
    return bool(R.get('failed'))
if __name__ == '__main__': sys.exit(main(*map(os.path.abspath, sys.argv[1:6])))
