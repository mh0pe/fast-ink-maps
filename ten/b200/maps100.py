"""Ink maps on a B200 or B300, Reader V5 and Reader V3, front and back, straight from traced sheets:
    python maps100.py BASE ITEMS.json RUN OUT [store|skip]
BASE   a folder with what the readers need beside this pack: reader-v5.pt, v3kit/ (src, reader-v3.pth), opt/v5/ (the author's code; or /opt/v5). Kept there from run to run: nvcache_<SM>/ (what the card's driver translates), scans/ (packed copies compared with the plain ones, the stored known sheet)
ITEMS  the map queue's list: [dict(scroll, volume, src, name, out='/vol/in/<folder>'), ...]; shift=4 for layers 4 voxels further along the normal
RUN    a name for the record, OUT/prof/<RUN>.json
OUT    OUT/<folder>/<scroll>__<name>_y..._x...<tag>{fwd,rev}.png and <tag>dz.npz for V5, OUT/v3/<folder>/<scroll>__<name>_y..._x...<tag>{fwd,rev}.png for V3
`store`: the first run after the readers were changed stores the known sheet's sums and keeps its files in OUT/prof/<RUN>_known; `skip` draws only what isn't in OUT yet (after a run that broke off).
Every run first cuts and draws a small known sheet of PHerc. 841 (testing papyrus): its five files must have the stored bytes, otherwise nothing of the run is kept. Scrolls named in REFUSE are refused.
The GPU must match the pack; 16 squares at a time for V5, 32 for V3; nothing is compiled."""
import json, os, sys, tempfile, time
from pack100 import TARGET
T0 = time.time(); HERE = os.path.dirname(os.path.abspath(__file__))
def setup(base):
    """places and settings, before torch is loaded"""
    base = os.path.abspath(base); sys.dont_write_bytecode = True; os.environ.update(READER5=base + '/reader-v5.pt', READER3=base + '/v3kit/reader-v3.pth', VILLA=base + '/v3kit/src', NVCACHE=base + f'/nvcache_{TARGET}'); os.environ.setdefault('NVCC', HERE + '/no_compiler.sh'); os.environ.setdefault('NORMS_DIR', f'{tempfile.gettempdir()}/steps{TARGET}_{os.getuid()}'); os.makedirs(os.environ['NORMS_DIR'], exist_ok=True); code = next((d for d in (base + '/opt/v5', '/opt/v5') if os.path.isdir(d + '/reader_v5')), None)
    lost = [f for f in (os.environ['READER5'], os.environ['READER3'], os.environ['VILLA'] + '/vesuvius') if not os.path.exists(f)] + ([] if code else [base + '/opt/v5/reader_v5']); assert not lost, f'not in {base}: {lost}'
    way = [HERE, base + '/speed2', base + '/free', base, code]; sys.path[:] = way + [p for p in sys.path if p not in way]; return base          # the pack's own programs before any others of the same name
def main(base, items, run, out, *how):
    assert set(how) <= {'store', 'skip'}, how; base, out = setup(base), os.path.abspath(out); import sheet10
    return sheet10.draw(json.load(open(items)), run, maps=out, check='store' if 'store' in how else True, skip='skip' in how, keep=base + '/scans', t0=T0)
if __name__ == '__main__':
    r = main(*sys.argv[1:]); cm2 = sum(v[0] for v in r['sheets'].values()); print(json.dumps(dict(readers=r['readers'], card=r['card'], known_sheet=r['check'] or r.get('known sheet'), windows=len(r['files']), already_there=r['skipped'], cm2=round(cm2, 1), squares=r['squares'], batches=r['nb'], drawn_again=r['redrawn'], seconds=r['seconds'], total_s=r['total'], card_GB=r['card_GB'], memory_GB=r['memory_GB'], memory_refused=r['memory_refused'], network_GB=round(r['network']['bytes'] / 1e9, 2), versions=r['versions'], packs_files_as_the_b300=r['packs_files_as_the_b300']), indent=0))
