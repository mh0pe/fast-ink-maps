"""python speed100.py PACK BASE RES [LAYERS]: both readers alone, 16 squares at a time for V5 and 32 for V3, recorded on two lines each and replayed as the drawing run does it, with real squares of PHerc. 841 where LAYERS is given.
ms, joules, watts and clock for a pair of squares: one line, two lines, both readers in turn. The B300 of 24 December: 3.076 + .470 ms (recorded, two lines, made-up squares), 3.159 + .517 J (one by one)."""
import sys, os, time
sys.path.append(os.path.dirname(os.path.abspath(__file__))); from job100 import Record, begin, rest, laps
def alone(torch, m, last, sec=2., both=True):
    """last: both10.run.last after a drawing run: networks and recorded lines -> the table"""
    A, B = last[2:]; o = {}; lines = {}
    for nm, l in (('V5', A), ('V3', B)):
        if l is None: continue
        L = lines[nm] = [(q, g, l.nb) for q, x, g, y, _ in l.L]; o[f'{nm}, {l.nb} squares, one line'] = laps(torch, m, L[:1], sec); o[f'{nm}, {l.nb} squares, {len(L)} lines'] = laps(torch, m, L, sec)
    if both and len(lines) == 2:                                # as many squares of each reader: two passes of V5 for one of V3
        a, b = lines['V5'], lines['V3']; r = laps(torch, m, [a[0], a[1], b[0], a[0], a[1], b[1]], sec * 1.5); f = 6 * r['ms'] / (4 * a[0][2] / 2); o['both readers in turn, four lines'] = dict(r, ms_a_pair=round(f, 4), J_a_pair=round(f * r['W'] / 1000, 4), note='a pair of squares, read by both readers')
    n = [k for k in o if '2 lines' in k]
    if len(n) == 2: o['V5 and V3 added, two lines each'] = dict(ms_a_pair=round(sum(o[k]['ms_a_pair'] for k in n), 4), J_a_pair=round(sum(o[k]['J_a_pair'] for k in n), 4))
    return o
def drawn(torch, B, LAYERS, n=2):
    """a middle part of a published piece of 841, drawn once: its last squares stay in the recorded lines"""
    import numpy as np; v = np.load(LAYERS + '/20260220213127.npy', mmap_mode='r')[:, 1536:1536 + 384 * n + 192, 1536:1536 + 1536]; x = torch.from_numpy(np.ascontiguousarray(v)).cuda(); r = B.run(['/in/s/a.vol'], '', '/tmp/s100/v5', '/tmp/s100/v3', layers=lambda f: x.clone(), twins=False); return dict(squares=r['squares'], ready=r['ready'], drawing=r['drawing'], again=r['redrawn'])
if __name__ == '__main__':
    PACK, BASE, RES = sys.argv[1:4]; R = Record(RES + '/speed.json'); torch, B, ten, m = begin(PACK, BASE); R['card'] = [torch.cuda.get_device_name(), m.info]; torch.set_grad_enabled(False)
    if sys.argv[4:] and os.path.exists(sys.argv[4] + '/20260220213127.npy'): R.step('squares of 841', drawn, torch, B, sys.argv[4])
    if B.run.__dict__.get('last') is None:                      # no layers: made-up squares
        def made(): B.run([], '', '/tmp/s100/v5', '/tmp/s100/v3'); return 'random numbers in every place'
        R.step('squares made up', made)
    R.step('at rest', rest, m)
    for k in (1, 2): R.step(f'readers alone, {k}', alone, torch, m, B.run.last, 2. if k == 1 else 3.)
    sys.exit(bool(R.get('failed')))
