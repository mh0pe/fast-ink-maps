"""From traced sheets straight to their ink maps, on one drawing card: Reader V5 and Reader V3, front and back. The layers are cut out of the scan on the card while it draws, no layer files in between.
    draw(items, 'both_<run>')          items as for the queue's sheet-cut `windows`: [dict(scroll, volume, src, name, out)], and shift=4 for layers 4 voxels further along the normal
One call in place of three (sheet-cut windows, sheet-cut cut, both-draw draw). The windows, their names and the places of the maps are the queue's; only the readers' tags are new:
    out '/vol/in/<folder>'  ->  <maps>/<folder>/<scroll>__<name>_y…_x…__v5r1g__fwd.png, __rev.png, __dz.npz  and  <maps>/v3/<folder>/<scroll>__<name>_y…_x…__v3g__fwd.png, __rev.png
    <maps>/prof/both_<run>.json: the record. Its keys are those of the queue's own records, read from the records and not from the source of both-draw; more keys are added.
The windows of one sheet are drawn one after the other, the sheets in an order in which neighbours follow one another (cardcut.order), because they share blocks of the scan.
Safety: a small sheet of PHerc. 841 (testing papyrus; folder check10) is cut and drawn first in every run and its five files must have the stored bytes, otherwise the run stops and takes its maps back; the packed copy of a scan is compared with the plain one before its first use; scrolls named in REFUSE (names with spaces between them) are refused.
Needs beside it both10.py with the readers, cardcut.py with its libraries, and network access to the public scans."""
import os, sys, json, time, zlib, glob, hashlib, threading, collections, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); SHUT = tuple(os.environ.get('REFUSE', '').split()); UM = 9.596e-4; WIRES = int(os.environ.get('SCAN_WIRES') or (256 if (os.cpu_count() or 1) >= 16 else 96)); RATE = dict(card=0., core=0., gb=0.)          # dollars an hour
# WIRES: connections to the public store. Making one costs 12 ms of a processor, just when everything else begins, so 96 on small machines; far from the store one connection brings little more than 1 MB a second, and drawing needs 75 to 450 (b200/run/net100.py measures it; SCAN_WIRES=number)
FIVE = ('v5', '__v5r1g__fwd.png'), ('v5', '__v5r1g__rev.png'), ('v5', '__v5r1g__dz.npz'), ('v3', '__v3g__fwd.png'), ('v3', '__v3g__rev.png')
def ready_place(kit=HERE, libs='/w/ten/run/lib_103', cache='/w/ten/run/nvcache'):
    """settings and folders, before anything touches the card"""
    sys.setswitchinterval(2e-4); os.makedirs('/tmp/n', exist_ok=True); os.environ.update(VILLA='/w/v3kit/src', READER3='/w/v3kit/reader-v3.pth', NORMS_DIR='/tmp/n', NVCC='/usr/local/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc'); sys.path[:0] = [p for p in (kit, '/w/speed2', '/w', '/opt/v5') if p not in sys.path]
    import quick10, shutil; quick10.start(cache); quick10.fetch('/w/reader-v5.pt', os.environ['READER3']); p = ThreadPoolExecutor(8); import build10; mine = {w for w, *_ in build10.wanted(kit)}          # the readers' ready-made steps: those of these very sources, and the three small ones of today's program
    ready_place.libs = [p.submit(shutil.copy, f, '/tmp/n/') for f in glob.glob(libs + '/*.so') for n in [os.path.basename(f)] if (n in mine or n.startswith(('v5last_', 'norms_'))) and not os.path.exists('/tmp/n/' + n)]; return quick10
def cutter():
    """cardcut, without waiting for torch, which takes two seconds: only the cutting itself needs it"""
    if 'torch' in sys.modules: import cardcut; return cardcut
    sys.modules['torch'] = None
    try: import cardcut
    finally: del sys.modules['torch']
    return cardcut
def windows(items, pool):
    """every window of every sheet that holds papyrus -> {'/in/<folder>/<key>.vol': job}, {name: (cm2, [height, width])}: what sheet-cut's `windows` gives"""
    C, J, A = cutter(), {}, {}
    for i in items: assert i['out'].startswith('/vol/in/'), 'out is a folder of layers, like /vol/in/title: ' + i['out']; assert not any(k in i['volume'] or k in i['scroll'] for k in SHUT), 'no maps of this scroll: ' + i['scroll']
    assert len({(i['scroll'], i['name'], i['out']) for i in items}) == len(items), 'two sheets with one name'
    # Each depth of a trace uses the same geometry, normals and cropped windows.
    # Load them once. Keep different volumes separate even with the same src.
    sources = [(i['volume'], i['src'] if isinstance(i['src'], str) else id(i['src'])) for i in items]
    groups = collections.defaultdict(list)
    for n, src in enumerate(sources):
        groups[src].append(n)
    keys = list(groups)
    sheets = dict(zip(keys, pool.map(lambda k: C.Sheet(items[groups[k][0]]['src']), keys)))
    ordered = os.environ.get('SCAN_ORDER') != '0'
    if ordered and len(keys) > 2:
        # Different scans cannot share blocks. Restrict the overlap search
        # to one scan at a time, even for manifests with many volumes.
        volumes = collections.defaultdict(list)
        for src in keys:
            volumes[src[0]].append(src)
        keys = []
        for batch in volumes.values():
            if len(batch) < 2:
                keys.extend(batch)
                continue
            geometry = [lambda s=sheets[k]: np.where(s.ok[..., None], np.moveaxis(s.g[4:], 0, -1), np.nan)
                        for k in batch]
            sequence = C.order(geometry)
            if sorted(sequence) != list(range(len(batch))):
                raise ValueError('scan ordering lost or duplicated a sheet')
            keys.extend(batch[k] for k in sequence)

    crops = {k: list(C.named_windows(s.windows())) for k, s in sheets.items()}
    counts = collections.Counter(i['name'] for i in items)
    for i, src in zip(items, sources):
        s = sheets[src]
        label = i['name'] if counts[i['name']] == 1 else f"{i['out'][4:]}/{i['scroll']}__{i['name']}"
        if label in A:
            raise ValueError(f'two sheets would overwrite the record for {label}')
        A[label] = round(float(s.ok.sum()) * (8 * UM) ** 2, 1), [s.H, s.W]

    # Interleave depths within each window, before moving to the next window.
    # This also works for sheets too large to fit in the block ring as a whole.
    if ordered:
        work = ((n, crop) for src in keys for crop in crops[src] for n in groups[src])
    else:
        work = ((n, crop) for n, src in enumerate(sources) for crop in crops[src])
    for n, ((y0, x0, h, w), copies) in work:
        i = items[n]
        key = f"{i['scroll']}__{i['name']}_y{y0:05d}_x{x0:05d}"
        k = f"{i['out'][4:]}/{key}.vol"
        if k in J:
            raise ValueError(f'two sheets would overwrite {k}')
        J[k] = dict(scroll=i['scroll'], volume=i['volume'], src=i['src'], out=i['out'],
                    key=key, y0=y0, x0=x0, h=h, w=w, sheet=sheets[sources[n]],
                    shift=i.get('shift', 0), crops=copies)
    return J, A


def remaining(J, maps):
    # A previous runner may have saved the smaller crop under the shared name.
    # Existence of all five files is insufficient proof of coverage in that case.
    return {k: j for k, j in J.items() if j['crops'] > 1 or
            not all(os.path.isfile(p) and os.path.getsize(p) for p in files(maps, k))}


def shared(J):
    """the places of squares that another window of the same sheet holds too -> {window: [(top, left)]}: only these can be twins"""
    from reader_v5.infer import _starts
    at, o = {}, {k: [] for k in J}
    for k, j in J.items():
        if min(j['h'], j['w']) >= 384: [at.setdefault((id(j['sheet']), j['shift'], j['y0'] + y, j['x0'] + x), []).append((k, y, x)) for y in _starts(j['h'], 192) for x in _starts(j['w'], 192)]
    [o[k].append((y, x)) for a in at.values() if len(a) > 1 for k, y, x in a]; return o
class Scans:
    """layers(name) -> the 21 layers of a window, cut on the card on the current stream. One cutter a scan; the next scan's starts while the last windows of the one before are drawn, and a finished one gives its memory back"""
    def __init__(s, J, keep=None, vector=8, gb=None, n=12, feed=None):
        """n: windows on their way at once; only four until the readers are ready, because fetching and unpacking would keep the processors from them"""
        C = s.C = cutter(); s.J, s.keep, s.how = J, keep, dict(vector=vector, gb=gb); s.n, s.few = n, 4; s.vols = list(dict.fromkeys(j['volume'] for j in J.values())); s.many = collections.Counter(j['volume'] for j in J.values()); s.left = collections.Counter(s.many); s.lock = threading.RLock(); s.pool = ThreadPoolExecutor(3); s.feed = feed or C.Feed(WIRES); s.begun = 0; s.A, s.clock, s.same, s.looks, s.marks = {}, collections.Counter(), {}, {}, []; s.more(0)
    def more(s, k):
        """starts the cutter of scan k, and of the next ones if k is nearly through; three at work at most, unless one is asked for"""
        with s.lock:
            while k < len(s.vols):
                v = s.vols[k]
                if v not in s.A: s.A[v] = s.pool.submit(s.begin, v)
                if s.left[v] > s.n or sum(a is not None for a in s.A.values()) >= 3: break
                k += 1
    def begin(s, v):
        C, f = s.C, s.keep and f"{s.keep}/same_{zlib.crc32(v.encode()):08x}.json"
        if f and os.path.exists(f): r = json.load(open(f))
        else:
            try: n, bad = C.same(v); r = dict(volume=v, blocks=n, differ=bad)
            except AssertionError as e: r = dict(volume=v, blocks=0, differ=None, why=str(e)[:200])          # no packed copy
            if f: os.makedirs(s.keep, exist_ok=True); open(f + '.t', 'w').write(json.dumps(r)); os.replace(f + '.t', f)
        s.same[v] = r; K = C.Cutter(v, packed=None if r['blocks'] and r['differ'] == 0 else False, feed=s.feed, **s.how); step = K.cut
        def cut(p):                                             # the same step with its beginning and end on the card written down
            import torch; q = torch.cuda.current_stream(); p[4] and q.wait_event(p[4]); e = [torch.cuda.Event(enable_timing=True) for _ in 'ab']; q.record_event(e[0]); x = step(p); q.record_event(e[1]); s.marks.append(e); return x
        class Line(C.Ahead):
            few = s.few
            def more(l, i):
                with l.lock:
                    while l.sent < min(len(l.names), i + (l.few or l.n)): l.F[l.sent] = l.T.submit(l.plan, l.sent); l.sent += 1
            def plan(l, i):
                import torch; hasattr(l.own, 'q') or setattr(l.own, 'q', torch.cuda.Stream(priority=-1)); return super().plan(i)          # small steps go before the readers' long ones
        K.cut = cut; return K, Line(K, {k: (j['sheet'], j['y0'], j['x0'], j['h'], j['w'], j['shift']) for k, j in s.J.items() if j['volume'] == v}, n=s.n)
    def layers(s, name):
        import torch; j = s.J[name]; v = j['volume']; s.more(s.vols.index(v))
        with s.lock: s.begun += 1; go = s.begun == 5                    # both10 opens four windows while the readers get ready, and the fifth when they are
        if go:
            s.few = 0
            for a in [a for a in s.A.values() if a]: l = a.result()[1]; l.few = 0; l.more(0)
        K, L = s.A[v].result(); x = L.layers(name)
        a = x[:, ::16, ::16].float(); m = a[10] > 0; s.looks[name] = torch.cat([(a * m).sum((1, 2)) / m.sum().clamp_min(1), (x[10] > 0).float().mean()[None]]).cpu().tolist(); g, y, z = j['sheet'].g, slice(j['y0'] // 8, (j['y0'] + j['h']) // 8 + 1), slice(j['x0'] // 8, (j['x0'] + j['w']) // 8 + 1); h = (g[4] + j['shift'] * g[1])[y, z][g[0][y, z] > 0]; s.J[name]['z'] = [int(h.min()), int(h.max())] if h.size else [0, 0]
        with s.lock: s.left[v] -= 1; last = not s.left[v]
        if last:                                                # every window of this scan is on its way: once the card is through, its blocks may go
            torch.cuda.synchronize(); s.clock.update(K.clock)
            with s.lock: s.A[v] = None
        s.more(s.vols.index(v)); return x
    def close(s): c = s.feed.count(); s.feed.close(); return c
def state():
    """a short name for the packed readers: every source of theirs and the runner's card steps. Not the runner and the cutter themselves: a change there has to give the stored files again"""
    import ast, build10; F, todo = set(), ['ten.py']
    while todo:
        f = todo.pop()
        if f in F or not os.path.exists(f'{HERE}/{f}'): continue
        F.add(f)
        for n in ast.walk(ast.parse(open(f'{HERE}/{f}').read())): todo += [m.split('.')[0] + '.py' for m in ([a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ''] if isinstance(n, ast.ImportFrom) else [])]
        if f == 'ten.py': K = next(ast.literal_eval(n.value) for n in ast.parse(open(HERE + '/ten.py').read()).body if isinstance(n, ast.Assign) and n.targets[0].id == 'KITS')
    return '%08x' % zlib.crc32(b''.join(open(f'{HERE}/{f}', 'rb').read() for f in sorted(F | {x for s in K.values() for x in s} | {'map10.cu'})))
def files(maps, k): d, key = os.path.dirname(k)[4:], os.path.basename(k)[:-4]; return [f"{maps}{'/v3' if r == 'v3' else ''}/{d}/{key}{t}" for r, t in FIVE]          # the five files of a window
def md5(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def draw(items, run, maps='/m', check=True, commit=None, keep='/w/ten/run/scans', vector=8, gb=None, t0=None, machine=(4, 32), libs='/w/ten/run/lib_103', skip=False, more=None):
    """draws all windows of the sheets `items` -> the record. check=False: without the known sheet; check='store': its files become the stored ones for these readers and this kind of card (once after every change of the readers). t0: when the machine began. skip: leave out windows whose five files are there already (after a run that broke off). more: further settings for both10.run
    vector: today's cut depends a little on its machine: 16 with AVX-512, 8 without (7 of 8 machines on 24 December). All windows are a multiple of 8 wide, so with 8 no column is cut another way than its neighbours"""
    t0 = t0 or time.time(); up = float(open('/proc/uptime').read().split()[0]) - time.time() + t0; laps = {}; lap = lambda k: laps.__setitem__(k, round(time.time() - t0, 2)); q10 = ready_place(libs=libs); lap('kit'); pool = ThreadPoolExecutor(8); R = dict(files=[], start=t0, machine_up_before=round(up, 2), check={}, v5_last=None, quick=True); assert run and '/' not in run
    name = pool.submit(state); C = cutter(); plan = pool.submit(windows, items, ThreadPoolExecutor(4)); feed = pool.submit(C.Feed, WIRES); import torch; C.torch = torch; lap('torch'); import both10 as B; B.load(); lap('programs'); J, A = plan.result(); lap('windows'); q10.wait(); [x.result() for x in ready_place.libs]; lap('card open'); R['sheets'] = A; n = len(J)
    R['repeated_origins'] = {k: j['crops'] for k, j in J.items() if j['crops'] > 1}
    if skip:
        J = remaining(J, maps)
    R['skipped'] = n - len(J)
    assert J, 'nothing to draw'
    volumes = {v: n for n, v in enumerate(dict.fromkeys(i['volume'] for i in items))}
    J = dict(sorted(J.items(), key=lambda pair: volumes[pair[1]['volume']]))
    name = name.result() + '_%d%d' % torch.cuda.get_device_capability(); R['readers'] = name; store = f'{keep}/known_{name}.json'; first = {}; known = json.load(open(HERE + '/check10/maps.json')).get(name) or (json.load(open(store)) if os.path.exists(store) else None) if check is True else None
    if check is True: assert known, f'no stored maps of the known sheet for these readers on this card ({name}): draw something once with check="store"'
    if check: first, _ = windows([dict(scroll='PHerc0841', volume='PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0', src=HERE + '/check10/sheet', name='check10', out='/vol/in/check10')], pool); assert len(first) == 1
    if first.keys() & J.keys():
        raise ValueError('a requested window would overwrite the known sheet')
    J = {**first, **J}; near = shared(J); S = Scans(J, keep, vector, gb, feed=feed.result()); lap('cutter begins'); R['begin'] = laps; B.WORK = []; seen = {}
    over, saved = threading.Event(), []
    def look(k):
        saved.append(k); len(saved) > len(J) - 5 and over.set()          # the last maps are handed over at the end, in one go
        if k in first:                                          # the known sheet: every file as stored, or nothing of this run is to be used
            f = files(maps, k); seen.update({t: md5(p) for p, (_, t) in zip(f, FIVE)}); [os.remove(p) for p in f]
            if known: bad = [t for t in seen if seen[t] != known[t]]; R['check'] = {'PHerc0841__check10': len(bad)}; assert not bad, f'the known sheet came out another way: {bad}'
    def now_and_then():                                         # what is saved goes to the volume while the card draws, so that little is left at the end; nothing before the known sheet is right
        while not over.wait(1.5):
            if commit and (seen or not check): commit()
    hand = threading.Thread(target=now_and_then); hand.start()
    try: r = B.run(list(J), '', maps, maps + '/v3', layers=S.layers, look=look, twins=lambda k: near[k], **(more or {}))
    except BaseException:
        over.set(); [p.shutdown(wait=True, cancel_futures=True) for p in getattr(B.run, 'pools', ())]
        if R['check'].get('PHerc0841__check10') != 0 and check is True: [os.remove(p) for k in J for p in files(maps, k) if os.path.exists(p) and os.path.getmtime(p) >= t0]          # not checked: the maps go back
        S.feed.close(); hand.join(); commit and commit(); raise
    t1 = time.time(); torch.cuda.synchronize(); mark = torch.cuda.Event(enable_timing=True); torch.cuda.current_stream().record_event(mark); mark.synchronize(); at = time.time(); T = sorted((at - a.elapsed_time(mark) / 1e3, at - b.elapsed_time(mark) / 1e3) for a, b in B.WORK); busy, end = 0., 0.
    gaps = []
    for a, b in T: end and a > end and gaps.append((round(end - T[0][0], 2), round(a - end, 3))); busy += max(0., b - max(a, end)); end = max(end, b)
    cut = sum(a.elapsed_time(b) for a, b in S.marks) / 1e3; net = S.close(); new = q10.save()
    keys = collections.Counter(j['key'] for j in J.values())
    W = {(j['key'] if keys[j['key']] == 1 else k): dict(shape=[21, j['h'], j['w']], full=round(S.looks[k][21], 3), z=j['z'], prof=[round(x, 1) for x in S.looks[k][:21]]) for k, j in J.items() if k not in first}; todo = [k for k in J if k not in first]
    lost = [p for k in todo for p in files(maps, k) if not os.path.isfile(p) or not os.path.getsize(p)]; assert not lost, f'{len(lost)} maps are missing: {lost[:3]}'; px = r['squares']['papyrus px'] - sum(round(S.looks[k][21] * j['h'] * j['w']) for k, j in first.items()); import resource
    R.update(files=todo, sha={f: hashlib.sha256(open(f'{HERE}/{f}', 'rb').read()).hexdigest()[:16] for f in ('sheet10.py', 'both10.py', 'ten.py', 'cardcut.py')}, card=torch.cuda.get_device_name(), ready=r['ready'], drawing=r['drawing'], pieces=[p for p in r['pieces'] if p[0] not in first], clock=r['clock'], again=len(r['redrawn']), redrawn=r['redrawn'], old_unpacking={}, squares=r['squares'], twins=r['twins'], twins_looked_at=sum(map(len, near.values())), longest_waits=sorted(gaps, key=lambda g: -g[1])[:8], batches=r['batches'], start_steps=r['start'], nb=r['nb'], windows=W, cutter={k: round(v, 2) for k, v in S.clock.items()}, network=net, same=S.same, driver_files_new=new, memory_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1), card_GB=r['gb'], processor_s=round(sum(resource.getrusage(resource.RUSAGE_SELF)[:2]), 1), papyrus_px=int(px))
    if check == 'store': R['known sheet'] = {name: seen}; os.makedirs(keep, exist_ok=True); open(store, 'w').write(json.dumps(seen))
    p = f'{maps}/prof/{run}.json'; os.makedirs(os.path.dirname(p), exist_ok=True)
    def split(now): s = dict(start=T[0][0] - t0, drawing=busy, waiting=end - T[0][0] - busy, saving=now - end); tot = now - t0; rate = (RATE['card'] + max(machine[0], R['processor_s'] / tot) * RATE['core'] + max(machine[1], R['memory_GB']) * RATE['gb']) / 36.; return dict(seconds={k: round(v, 2) for k, v in s.items()}, cutting_beside_the_drawing=dict(card_s=round(cut, 2), processor_s=round((net['fetch processor us'] + net['unpack processor us']) / 1e6, 1)), total=round(tot, 1), cents=round(tot * rate, 2))
    R.update(split(time.time())); open(p, 'w').write(json.dumps(R, default=str)); t = time.time(); over.set(); hand.join(); commit and commit(); R['handed over s'] = round(time.time() - t, 2); R.update(split(time.time())); open(p, 'w').write(json.dumps(R, default=str)); return R
def tar(maps, to, *runs):
    """the maps of one or more runs in one file, laid out as in the queue's own: v5/<key>…png, v3/<key>…png, prof/<run>.json"""
    import tarfile, io; n = 0; os.makedirs(os.path.dirname(to), exist_ok=True)
    with tarfile.open(to + '.t', 'w') as t:
        for r in runs:
            for k in json.load(open(f'{maps}/prof/{r}.json'))['files']:
                for f, (rd, e) in zip(files(maps, k), FIVE):
                    if e.endswith('.png'): t.add(f, f'{rd}/{os.path.basename(f)}'); n += 1
            t.add(f'{maps}/prof/{r}.json', f'prof/{r}.json')
    os.replace(to + '.t', to); return n
