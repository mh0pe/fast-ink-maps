"""Are the B200's maps the approved B300 maps, byte for byte? And one list of the known sheet's sums for both cards.
    python3 same100.py READERS OURS KNOWN [THEIRS] > known100.new && mv known100.new known100.json          (its place: beside build100.sh)
    SAME=1 KNOWN=... bash build100.sh WORK run                                                              (a pack with the B300's names)
READERS  the pack that drew OURS, as build100.sh and every record name it: d2d01b1a_100
OURS     its maps of the pieces of 841 and 814 that the approved pack drew: a folder, or a .json {file: md5} (res/ours.json of server.sh)
KNOWN    the known sheet's five sums, from the first run on either card that drew it: that run's record (OUT/prof/<RUN>.json), or what the run stored, scans/known_<readers>_<kind>.json, or the known100.json there is already
THEIRS   the approved maps, drawn on a B300 by kit15a (readers 77fe66e6) on 24 December 2026, 19:11 UTC: a folder, or a .json {file: md5 or [md5, ...]}. Default: run/approved15.json
0 files differ: the list belongs to the names __v5r1g__ and __v3g__, whatever card draws them. known100.json then holds it for the B300's pack (77fe66e6_103) and for this one and can lie in both as check10/maps.json: every run on either card first proves the same five files.
Files differ: this pack keeps names of its own, __v5r1k__ and __v3k__, and a list of its own. What differs is named, and the answer is 1."""
import glob, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); B300 = '77fe66e6_103'; FIVE = {'__v5r1g__fwd.png', '__v5r1g__rev.png', '__v5r1g__dz.npz', '__v3g__fwd.png', '__v3g__rev.png'}
g = lambda t: t.replace('__v5r1k__', '__v5r1g__').replace('__v3k__', '__v3g__')
def sums(p):
    if os.path.isdir(p): d = {os.path.relpath(f, p): hashlib.md5(open(f, 'rb').read()).hexdigest() for e in ('png', 'npz') for f in glob.glob(f'{p}/**/*.{e}', recursive=True)}
    else: d = {k: v[0] if isinstance(v, list) else v for k, v in json.load(open(p)).items()}
    return {g(k): v for k, v in d.items() if '__v5r1g__' in g(k) or '__v3g__' in g(k)}
def five(p):
    """the known sheet's sums under the B300's names, which readers drew them, and what known100.json said so far"""
    d = json.load(open(p)); old = d if 'compared' in d else {}
    if old: key = next(k for k in (B300, *d) if k[-4:] in ('_100', '_103')); v = d[key]
    elif 'known sheet' in d: assert isinstance(d['known sheet'], dict) and all(isinstance(v, dict) for v in d['known sheet'].values()), f'{p}: this run checked the known sheet and stored nothing'; (key, v), = d['known sheet'].items()
    else: key, v = os.path.basename(p)[6:-5], d
    v = {g(t): m for t, m in v.items()}; assert set(v) == FIVE and all(len(m) == 32 for m in v.values()), f'{p}: not the five sums of the known sheet'; return key, v, old
def main(readers, ours, known, theirs=HERE + '/run/approved15.json'):
    assert readers.endswith(('_100', '_103')) and len(readers) == 12, readers; a, b = sums(ours), sums(theirs); drew, v, old = five(known); lost = sorted(set(a) - set(b)); assert not lost, f'no approved map to compare with: {lost[:5]}'; sides = {s for s in FIVE for k in a if k.endswith(s)}
    assert sides == FIVE and len(a) >= 20, f'too little to compare: {len(a)} files, {sorted(sides)}'; bad = sorted(k for k in a if a[k] != b[k]); c = dict(old.get('compared', {})); c[readers] = dict(files=len(a), differ=len(bad), not_drawn=len(set(b) - set(a)), theirs='kit15a, readers 77fe66e6, 24 December 2026, 19:11 UTC')
    if bad: assert drew == readers, f'{len(bad)} files differ, so these readers need a known sheet of their own, not that of {drew}'; o = {readers: {t.replace('__v5r1g__', '__v5r1k__').replace('__v3g__', '__v3k__'): m for t, m in v.items()}}
    else: o = {k: v for k in (B300, *(k for k in old if k[-4:] in ('_100', '_103')), readers)}
    print(json.dumps({**o, 'compared': c, 'first drawn by': old.get('first drawn by', drew)}, indent=0)); print(f'{len(a)} files compared, {len(bad)} differ', *bad[:40], 'the same bytes: SAME=1 may be built, one known sheet for both cards' if not bad else 'the maps keep names of their own', sep='\n', file=sys.stderr); return bool(bad)
if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
