"""Ink maps on an A100 (Colab's), Reader V5 and Reader V3, front and back, straight from traced sheets:
    flock <lock> python maps80.py BASE ITEMS.json RUN OUT
BASE   a folder with what the readers need beside this pack: reader-v5.pt, v3kit/ (src, reader-v3.pth), speed2/, free/, opt/v5/. What need not be made twice is kept there too: libs/ (four small steps of today's program), nvcache/ (what the card's driver translates), scans/ (packed copies compared with the plain ones)
ITEMS  the map queue's list: [dict(scroll, volume, src, name, out='/vol/in/<folder>'), ...]; shift=4 for layers 4 voxels further along the normal
RUN    a name for the record, OUT/prof/<RUN>.json
OUT    OUT/<folder>/<scroll>__<name>_y..._x...__v5r1h__{fwd,rev}.png and __dz.npz, OUT/v3/<folder>/<scroll>__<name>_y..._x...__v3h__{fwd,rev}.png
A fifth word `skip` draws only what isn't in OUT yet (after a run that broke off); `store` stores the known sheet's files, once after a change of the readers.
Every run first cuts and draws a small known sheet of PHerc. 841 (testing papyrus): its five files must have the stored bytes, otherwise nothing of the run is kept. 139, 9B, 1447, 1667 and Paris 3 are refused; closed slices of other scrolls are the caller's business."""
import glob, json, os, sys, time
T0 = time.time(); HERE = os.path.dirname(os.path.abspath(__file__))
def setup(base):
    """places and settings, before torch is loaded"""
    sys.dont_write_bytecode = True; nvcc = next(iter(glob.glob(sys.prefix + '/lib/python3*/site-packages/nvidia/cu13/bin/nvcc')), None); os.makedirs(base + '/libs', exist_ok=True)
    os.environ.update(READER5=base + '/reader-v5.pt', READER3=base + '/v3kit/reader-v3.pth', VILLA=base + '/v3kit/src', NORMS_DIR=base + '/libs', NVCACHE=base + '/nvcache', **({'NVCC': nvcc} if nvcc else {}))
    sys.path[:0] = [HERE, base + '/speed2', base + '/free', base, base + '/opt/v5']
def main(base, items, run, out, *how):
    base, out = os.path.abspath(base), os.path.abspath(out); setup(base); import sheet10
    return sheet10.draw(json.load(open(items)), run, maps=out, check='store' if 'store' in how else True, skip='skip' in how, keep=base + '/scans', libs=base + '/libs', t0=T0)
if __name__ == '__main__':
    r = main(*sys.argv[1:]); cm2 = sum(v[0] for v in r['sheets'].values()); print(json.dumps(dict(readers=r['readers'], card=r['card'], known_sheet=r['check'] or r.get('known sheet'), windows=len(r['files']), already_there=r['skipped'], cm2=round(cm2, 1), squares=r['squares'], batches=r['nb'], drawn_again=r['redrawn'], seconds=r['seconds'], total_s=r['total'], card_GB=r['card_GB'], memory_GB=r['memory_GB'], network_GB=round(r['network']['bytes'] / 1e9, 2)), indent=0))
