"""Cuts the layers straight out of the public scan on the drawing card: no files in between, the numbers of sheetcut.py and sheets.py (with quick_cut) byte for byte.
    C = Cutter('PHerc0841/volumes/…-masked.zarr/0')      # one per scan; gb: how much of the card's memory keeps blocks of the scan
    S = Sheet('/w/…/piece-0173')                          # a traced sheet with a place every 8 voxels: x.tif y.tif z.tif, or a _pos.npz as in sheetcut.grid, or an array (rows, columns, z y x) with nan where nothing is
    v = C.window(S, y0, x0, h, w)                         # (21, h, w) uint8 on the card, on the current stream: what sheetcut.window gives
    L = Ahead(C, {name: (sheet, y0, x0, h, w), …}); both10.run(list of names, …, layers=L.layers)      # a whole run: while one window is drawn the blocks of the next dozen are fetched. Names in an order in which neighbours follow one another (pieces by number, or by height): then blocks are shared, about six times in a whole scroll
    o = C.layers(A, B, E)                                 # (len(E), n): what sheets.layers gives for places A and directions B (n, 3); replace_layers(sheets) puts it into the older cutter
How: the card enlarges the surface and lists the blocks of the scan it needs; missing blocks are fetched from the packed copy (64 voxels wide, vc-delta3d) and unpacked on the processor by feed.cpp straight into memory the card can reach; they stay on the card, so windows, turns and faces that touch the same block share it.
Several threads may ask for windows at once, each on its own stream.
What was fetched once stays in the machine's memory (class Feed; SCAN_MEMORY=GB, 0: off) for the next wraps, faces and depths, and all programs of the machine share it. order(sheets) says in which order to draw them so that neighbours follow one another; two programs should begin at its two ends.
Needs beside it feed.so and cut_<card>.so (or cut_cpu.so: works without a card, for checks)."""
import os, sys, json, time, zlib, ctypes, threading, collections, urllib.parse, numpy as np
from concurrent.futures import Future, ThreadPoolExecutor
try: import torch
except ImportError: torch = None
HOST, HERE, NONE = 'vesuvius-challenge-open-data.s3.amazonaws.com', os.path.dirname(os.path.abspath(__file__)), 2 ** 64 - 1; P, I, N = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64; LAYERS = np.arange(21) - 10.
class Vol(ctypes.Structure): _fields_ = [('sh', I * 3), ('lo', I * 3), ('n', I * 3), ('s', I), ('at', P), ('pool', P)]
class Win(ctypes.Structure): _fields_ = [(k, I) for k in 'y0 x0 h w tail rows cols ne'.split()] + [('shift', ctypes.c_float), ('g', P)]
class Feed:
    """many connections and the unpacker (feed.cpp). memory: how many GB of the machine's memory keep the blocks that were fetched, packed as they came, for the next wrap, face or depth that touches them; taken as it fills. Default: SCAN_MEMORY, or else a third of what is free now, 64 at most. 0: none, everything as before. All programs of this machine and user share one, as large as the first of them made it; name: a file's name, for those that shall have another one ('': for this Feed alone; default: SCAN_MEMORY_NAME)"""
    def __init__(s, threads=256, memory=None, name=None):
        l = s.l = ctypes.CDLL(HERE + '/feed.so'); l.feed_new.restype = P; l.feed_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, I, ctypes.c_char_p, I, ctypes.c_char_p, I]; l.feed_get.argtypes = [P, I, I] + [P] * 10 + [ctypes.c_char_p, I]; l.feed_count.argtypes = [P, P]; l.feed_end.argtypes = [P]; e = ctypes.create_string_buffer(300)
        u = urllib.parse.urlparse(os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or ''); ca = next(c for c in (os.environ.get('SSL_CERT_FILE'), '/etc/ssl/certs/ca-certificates.crt', sys.modules.get('certifi') and sys.modules['certifi'].where()) if c and os.path.exists(c)); s.h = l.feed_new(HOST.encode(), (u.hostname or '').encode(), u.port or 0, ca.encode(), threads, e, 300)
        if not s.h: raise OSError(e.value.decode())
        l.feed_keep.restype = N; l.feed_keep.argtypes = [P, N, ctypes.c_char_p]; l.feed_kept.argtypes = [P, P]
        if memory is None: memory = os.environ.get('SCAN_MEMORY') or min(64, free() / 3e9)
        if name is None: name = os.environ.get('SCAN_MEMORY_NAME', f'/dev/shm/scan_memory_{os.getuid()}')
        s.memory = l.feed_keep(s.h, int(float(memory) * 1e9), name.encode()) / 1e9
    def get(s, keys, a, b, how, first, parts, off, ln, size, to):
        n = len(keys); got = np.zeros(n, 'i8'); K = (ctypes.c_char_p * n)(*[k.encode() for k in keys]); A = [np.ascontiguousarray(x, 'i8') for x in (a, b, first, parts, off, ln, size)]; to = np.ascontiguousarray(to, 'u8'); e = ctypes.create_string_buffer(400)
        if s.l.feed_get(s.h, n, how, K, *[x.ctypes.data for x in A], to.ctypes.data, got.ctypes.data, e, 400): raise OSError(e.value.decode())
        return got
    def raw(s, req, room):
        """whole files or ranges (key, from, to; from < 0: the last bytes) -> bytes, None where nothing is stored"""
        if not req: return []
        q = np.empty((len(req), room), 'u1'); n = len(req); g = s.get([r[0] for r in req], [r[1] for r in req], [r[2] for r in req], 0, np.arange(n), np.ones(n), np.zeros(n), np.zeros(n), np.full(n, room), q.ctypes.data + np.arange(n) * room); return [None if k < 0 else q[i, :k].tobytes() for i, k in enumerate(g)]
    def count(s): o = np.zeros(12, 'i8'); s.l.feed_count(s.h, o.ctypes.data); s.l.feed_kept(s.h, o[6:].ctypes.data); return dict(zip(('bytes', 'tried again', 'connections', 'fetch processor us', 'unpack processor us', 'addresses', 'blocks from memory', 'bytes from memory', 'spoiled in memory', 'memory processor us', 'memory filled', 'memory written'), o.tolist()))
    def close(s): s.h and s.l.feed_end(s.h); s.h = None
def free():
    """bytes of memory that are free on this machine, or in this container if it has a limit of its own"""
    n = next(int(l.split()[1]) << 10 for l in open('/proc/meminfo') if l.startswith('MemAvailable'))
    for d in '/sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/memory/memory.usage_in_bytes':
        try: a, b = (int(open(p).read()) for p in d.split()); n = min(n, a - b)
        except (OSError, ValueError): pass
    return max(0, n)
class Scan:
    """where the blocks of one scan lie. packed: the copy in blocks of 64 voxels, if it is there and in the known packing; otherwise the plain copy in its own chunks"""
    def __init__(s, path, feed, packed=None):
        s.path, s.f = path.strip('/'), feed; m = json.loads(feed.raw([(s.path + '/.zarray', 0, 0)], 1 << 16)[0]); s.sh = tuple(m['shape']); c = m['chunks'][0]; assert m['chunks'] == [c] * 3 and m['dtype'] == '|u1' and not m['compressor'] and not m.get('filters') and m['order'] == 'C', m; s.sep = m.get('dimension_separator', '.')
        d, lv = s.path.rsplit('/', 1); s.b = 4; s.pk = d.replace('-masked.zarr', '-masked-fast-q1-c64-v0.3.2.vcd3d.zarr') + '/' + lv; ok = False
        if packed is not False and s.pk != s.path and 'vctomo' not in s.path:          # the packed copy of a vctomo scan is another picture
            z = feed.raw([(s.pk + '/zarr.json', 0, 0)], 1 << 16)[0]
            if z: z = json.loads(z); k = z['codecs'][0]; g = k['configuration']; ok = tuple(z['shape']) == s.sh and z['data_type'] == 'uint8' and not z['fill_value'] and k['name'] == 'sharding_indexed' and g['chunk_shape'] == [64] * 3 and g['index_location'] == 'end' and z['chunk_grid']['configuration']['chunk_shape'] in ([1024] * 3, [512] * 3) and g['codecs'][1]['name'] == 'vc-delta3d' and g['codecs'][1]['configuration']['quant'] == 1
        assert ok or not packed, 'no packed copy of ' + s.path; s.b = (z['chunk_grid']['configuration']['chunk_shape'][0] // 64).bit_length() - 1 if ok else 4; s.idx = (16 << 3 * s.b) + 4          # one file holds 1 << b blocks a side: 16 at full size, 8 at level 2
        s.packed = ok; s.s = 6 if ok else c.bit_length() - 1; assert 1 << s.s == (64 if ok else c); s.I, s.pending, s.lock = {}, {}, threading.Lock()
    def index(s, Q):
        """what lies where in the files Q, 1 << b blocks a side: (z, y, x, 2) from and length, None: nothing"""
        # Concurrent windows often touch the same shards. Elect a single fetch for
        # each index, but let disjoint reads proceed while the network is busy.
        if not s.packed:
            return
        mine, wait = {}, set()
        with s.lock:
            for q in dict.fromkeys(Q):
                if q in s.I:
                    continue
                if q in s.pending:
                    wait.add(s.pending[q])
                else:
                    mine[q] = s.pending[q] = Future()
        if mine:
            # Fetch before waiting, so an overlap cannot make a cycle.
            try:
                data = s.f.raw([(f'{s.pk}/c/%d/%d/%d' % q, -s.idx, 0) for q in mine], s.idx)
                if len(data) != len(mine):
                    raise OSError('missing shard index response')
                result = {}
                for q, b in zip(mine, data):
                    if b is not None and len(b) != s.idx:
                        raise OSError(f'truncated shard index: {q}')
                    result[q] = None if b is None else np.frombuffer(b[:-4], '<u8').reshape(*[1 << s.b] * 3, 2)
            except BaseException as error:
                with s.lock:
                    for q in mine:
                        s.pending.pop(q).set_exception(error)
                raise
            with s.lock:
                s.I.update(result)
                for q in mine:
                    s.pending.pop(q).set_result(None)
        for fetch in wait:
            fetch.result()
    def read(s, q, k, of, n, to):
        """the blocks k in the shards q, packed from `of` on, n long, to the addresses `to`"""
        c3 = 1 << 3 * s.s; m = len(k)
        if not s.packed: a = (q << s.b) + k; g = s.f.get([s.path + '/' + s.sep.join(map(str, t)) for t in a.tolist()], np.zeros(m), np.zeros(m), 2, np.arange(m), np.ones(m), np.zeros(m), np.zeros(m), np.full(m, c3), to); [ctypes.memset(int(to[i]), 0, c3) for i in np.nonzero(g < 0)[0]]; assert ((g == c3) | (g < 0)).all(); return
        new = np.ones(m, bool); new[1:] = (q[1:] != q[:-1]).any(1) | (of[1:] != of[:-1] + n[:-1]); run = np.arange(m) - np.maximum.accumulate(np.where(new, np.arange(m), 0)); new |= run % 8 == 0; f = np.nonzero(new)[0]; cnt = np.diff(np.append(f, m)); l = f + cnt - 1          # blocks that follow one another come in one request, up to 8
        s.f.get([f'{s.pk}/c/%d/%d/%d' % tuple(t) for t in q[f].tolist()], of[f], of[l] + n[l], 1, f, cnt, of - np.repeat(of[f], cnt), n, np.full(m, c3), to)
def grid(src):
    """sheetcut.grid; .tif without the tifffile package if it isn't there"""
    if isinstance(src, np.ndarray): return src.astype('f8')
    if src.endswith('.npz'): z = np.load(src); a = np.concatenate([np.repeat(z['z'].astype('f8')[:, None, None], z['yx'].shape[1], 1), z['yx'] / 8.], -1); a[(z['yx'] == 0).any(-1)] = np.nan; return a
    a = np.stack([tif(f'{src}/{c}.tif') for c in 'zyx'], -1).astype('f8'); a[~(a > 0).all(-1)] = np.nan; return a
def tif(p):
    try: import tifffile; return tifffile.imread(p)
    except ImportError: import cv2; a = cv2.imread(p, cv2.IMREAD_UNCHANGED); assert a is not None and a.dtype == np.float32 and a.ndim == 2, p; return a
def normals(Y, ok):
    """sheetcut.normals"""
    gy = np.zeros_like(Y); gx = np.zeros_like(Y); gy[1:-1] = Y[2:] - Y[:-2]; gx[:, 1:-1] = Y[:, 2:] - Y[:, :-2]; n = np.cross(gy, gx); l = np.linalg.norm(n, axis=-1); v = ok.copy(); v[1:-1] &= ok[2:] & ok[:-2]; v[:, 1:-1] &= ok[:, 2:] & ok[:, :-2]; v[[0, -1]] = False; v[:, [0, -1]] = False; v &= l > 1e-6; return np.where(v[..., None], n / np.maximum(l, 1e-9)[..., None], 0), v
class Sheet:
    def __init__(s, src):
        a = grid(src); ok = np.isfinite(a).all(-1); Y = np.where(ok[..., None], a, 0).astype('f8'); n, v = normals(Y, ok); s.src, s.ok = src, ok; s.H, s.W = [int((k - 1) * 8.) for k in ok.shape]; s.on, s.lock = None, threading.Lock(); s.g = np.ascontiguousarray(np.concatenate([v[None].astype('f4'), np.moveaxis(n, -1, 0).astype('f4'), np.moveaxis(Y, -1, 0).astype('f4')]))
    def windows(s, size=4224, step=3840, um=9.596):
        """the windows sheetcut.windows cuts a sheet into: (y0, x0, h, w)"""
        J = []
        for y in range(0, max(1, s.H - 384), step):
            for x in range(0, max(1, s.W - 384), step):
                h, w = min(size, s.H - y), min(size, s.W - x); q = s.ok[int(y / 8.):int((y + h) / 8.) + 1, int(x / 8.):int((x + w) / 8.) + 1]
                if q.sum() * (8. * um * 1e-4) ** 2 < .1: continue
                yy, xx = np.nonzero(q); y0 = y + int(max(0, yy.min() - 2) * 8.); x0 = x + int(max(0, xx.min() - 2) * 8.); h1 = min(size, int((yy.max() + 3) * 8.), s.H - y); w1 = min(size, int((xx.max() + 3) * 8.), s.W - x); y0 -= y0 % 4; x0 -= x0 % 4; J.append((y0, x0, min(size, y + h1 - y0), min(size, x + w1 - x0)))
        return J
class Cutter:
    def __init__(s, path, gb=None, threads=256, packed=None, card=None, feed=None, vector=16):
        """gb: memory for blocks (default: 24 on a card with more than 100 GB, a quarter of a smaller one, 4 without a card). vector: how many numbers cv2 takes at a time on the processor whose layers are to be copied: 16 with AVX-512, 8 with AVX2 only (some clouds hand out both kinds). It only matters for the last columns of a window whose width is no multiple of it: there cv2 adds in another order, and a few numbers differ by 1"""
        s.card = bool(torch and torch.cuda.is_available()) if card is None else card; s.vec = vector; s.feed = feed or Feed(threads); s.scan = Scan(path, s.feed, packed); s.c3 = 1 << 3 * s.scan.s
        if s.card: t = torch.cuda.get_device_properties(0).total_memory / 1e9; gb = gb or (24 if t > 100 else t / 4)
        s.S = int((gb or 4) * 1e9) // s.c3; s.pool = torch.empty(s.S * s.c3, dtype=torch.uint8, device='cuda') if s.card else np.empty(s.S * s.c3, 'u1'); s.seq, s.head, s.fly, s.lock, s.free, s.busy = {}, 0, collections.deque(), threading.Condition(), [], []; s.clock = collections.Counter(); s.l = lib(s.card)
    # ---- the card's memory of the scan: a ring. Block number `seq` lies in place seq % S; what is older than half the ring counts as gone, and nobody gets new places before every window in work that might still read the old ones is cut
    def blocks(s, a, turn=None):
        """a: (n, 3) block numbers. Sees to it that they lie on the card -> their places, -1 where the scan holds nothing"""
        t = time.time(); b = s.scan.b; q = a >> b; k = a & (1 << b) - 1; u, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.ravel(); U = [tuple(x) for x in u.tolist()]; s.scan.index(U); at = np.full(len(a), -1, 'i8'); of = np.zeros(len(a), 'i8'); ln = np.zeros(len(a), 'i8'); there = np.ones(len(a), bool)
        if s.scan.packed:
            for i, t3 in enumerate(U):
                m = inv == i; J = s.scan.I[t3]
                if J is None: there[m] = False; continue
                e = J[tuple(k[m].T)]; there[m] = e[:, 0] != NONE; of[m] = e[:, 0].astype('i8'); ln[m] = e[:, 1].astype('i8')
        s.clock['index'] += time.time() - t; wait = []; turn and turn.wait()
        with s.lock:
            while True:                    # until there is room
                for t3 in U: t3 in s.seq or s.seq.__setitem__(t3, np.full([1 << b] * 3, -1, 'i8'))
                for i, t3 in enumerate(U): m = inv == i; at[m] = s.seq[t3][tuple(k[m].T)]
                here = there & (at >= 0) & (at >= s.head - s.S // 2); new = np.nonzero(there & ~here)[0]; n = len(new); assert n < s.S // 2, 'a window needs more of the scan than the ring holds: give it more memory'
                old = next((w for w in s.busy if s.head + n - w[0] >= s.S // 2), None)
                if old is None: break
                if old[1] is None: s.lock.wait()
                else: old[1].synchronize(); s.busy.remove(old)
            new = new[np.lexsort((of[new], inv[new]))]; at[~there] = -1; me = [s.head, None]; s.busy.append(me); old = at[here]
            while s.fly and s.fly[0][1] < s.head - s.S: s.fly.popleft()
            wait = [f for f in s.fly if not (f[2].is_set() and f[4] is None and (f[3] is None or f[3].query())) and ((old >= f[0]) & (old < f[1])).any()]; lo = s.head; s.head += n; at[new] = lo + np.arange(n)
            for i in np.unique(inv[new]): m = new[inv[new] == i]; s.seq[U[i]][tuple(k[m].T)] = at[m]
            mine = [lo, lo + n, threading.Event(), None, None]; n and s.fly.append(mine); s.clock['blocks'] += int(there.sum()); s.clock['fetched'] += n
        turn and turn.over()
        if n:
            t = time.time(); b = s.stage(n); base = b[0].data_ptr() if s.card else b[0].ctypes.data
            try: s.scan.read(q[new], k[new], of[new], ln[new], base + np.arange(n) * s.c3)
            except BaseException as e: mine[4] = e; mine[2].set(); s.done(me); raise
            s.clock['fetch and unpack'] += time.time() - t; p = lo % s.S; m = min(n, s.S - p)
            for d, c, w in ((p, 0, m), (0, m, n - m)):
                if not w: continue
                x, y = s.pool[d * s.c3:(d + w) * s.c3], b[0][c * s.c3:(c + w) * s.c3]
                if s.card: x.copy_(y, non_blocking=True)
                else: x[:] = y
            if s.card: mine[3] = b[1] = torch.cuda.current_stream().record_event()
            mine[2].set()
            with s.lock: s.free.append(b)
        for f in wait:
            f[2].wait()
            if f[4]: raise RuntimeError('another window could not fetch a block this one needs too') from f[4]
            if f[3] is not None: torch.cuda.current_stream().wait_event(f[3])
        return np.where(at < 0, -1, at % s.S), me
    def done(s, me):
        """the window that asked for blocks is cut (or, on the card, will be when its stream gets there)"""
        with s.lock:
            if s.card and me in s.busy: me[1] = torch.cuda.current_stream().record_event(); s.busy = [w for w in s.busy if w[1] is None or not w[1].query()]
            elif me in s.busy: s.busy.remove(me)
            s.lock.notify_all()
    def stage(s, n):
        """memory the card can copy from, used again and again"""
        with s.lock:
            k = min((i for i, b in enumerate(s.free) if len(b[0]) >= n * s.c3), key=lambda i: len(s.free[i][0]), default=None); b = s.free.pop(k) if k is not None else None
        if b is None: m = -(-n // 1024) * 1024 * s.c3; return [torch.empty(m, dtype=torch.uint8, pin_memory=True) if s.card else np.empty(m, 'u1'), None]
        if b[1] is not None: b[1].synchronize()
        return b
    # ---- cutting
    def vol(s, lo, hi, mark, turn=None):
        """the blocks between the corners lo and hi that mark(V, K) names, on the card -> the scan as the steps read it"""
        sh = np.array(s.scan.sh); lo, hi = np.clip(np.floor(lo).astype(int), 0, sh - 1) >> s.scan.s, np.clip(np.ceil(hi).astype(int), 0, sh - 1) >> s.scan.s; n = hi - lo + 1; V = Vol((I * 3)(*s.scan.sh), (I * 3)(*lo.tolist()), (I * 3)(*n.tolist()), s.scan.s); t = time.time(); m = int(n.prod())
        if s.card: K = torch.zeros(m, dtype=torch.uint8, device='cuda'); ok(mark(V, K.data_ptr())); f = torch.nonzero(K)[:, 0].cpu().numpy()
        else: K = np.zeros(m, 'u1'); ok(mark(V, K.ctypes.data)); f = np.nonzero(K)[0]
        s.clock['which blocks'] += time.time() - t; a = np.stack(np.unravel_index(f, n), 1).astype('i8') + lo; p, V.me = s.blocks(a, turn) if len(a) else (np.zeros(0, 'i4'), None); p = p.astype('i4')
        if s.card: T = torch.full((m,), -1, dtype=torch.int32, device='cuda'); T[torch.from_numpy(f).cuda()] = torch.from_numpy(p).cuda(); V.at, V.pool = T.data_ptr(), s.pool.data_ptr()
        else: T = np.full(m, -1, 'i4'); T[f] = p; V.at, V.pool = T.ctypes.data, s.pool.ctypes.data
        V.keep = T; return V
    def window(s, S, y0, x0, h=4224, w=4224, shift=0, E=LAYERS): return s.cut(s.plan(S, y0, x0, h, w, shift, E))
    def plan(s, S, y0, x0, h=4224, w=4224, shift=0, E=LAYERS, turn=None):
        """everything before the cutting itself: which blocks, and all of them on the card"""
        q = torch.cuda.current_stream().cuda_stream if s.card else None; h, w = min(h, S.H - y0), min(w, S.W - x0); E = np.ascontiguousarray(E, 'f8')
        if s.card:
            with S.lock:
                if S.on is None: S.on = torch.from_numpy(S.g).cuda()
            e = torch.from_numpy(E).cuda(); g, ep = S.on.data_ptr(), e.data_ptr()
        else: e = E; g, ep = S.g.ctypes.data, E.ctypes.data
        r, c = slice(y0 >> 3, (y0 + h - 1 >> 3) + 2), slice(x0 >> 3, (x0 + w - 1 >> 3) + 2); a = S.g[4:, r, c][:, S.g[0, r, c] > 0]; W = Win(y0, x0, h, w, w - w % s.vec, *S.g.shape[1:], len(E), shift, g); m = np.abs(E).max() + abs(shift) + 2
        V = s.vol(a.min(1) - m, a.max(1) + m, lambda V, K: s.l.mark_sheet(q, ctypes.byref(V), ctypes.byref(W), ep, K), turn) if a.size else None; return V, W, e, S, torch.cuda.current_stream().record_event() if s.card else None
    def cut(s, p):
        """the layers of a planned window, on the current stream"""
        V, W, e, S, ev = p; n = (W.ne, W.h, W.w); t = time.time()
        if s.card: torch.cuda.current_stream().wait_event(ev); o = torch.empty(n, dtype=torch.uint8, device='cuda')
        if V is None: return torch.zeros(n, dtype=torch.uint8, device='cuda') if s.card else np.zeros(n, 'u1')
        if not s.card: o = np.empty(n, 'u1')
        ok(s.l.cut_sheet(torch.cuda.current_stream().cuda_stream if s.card else None, ctypes.byref(V), ctypes.byref(W), e.data_ptr() if s.card else e.ctypes.data, o.data_ptr() if s.card else o.ctypes.data))
        if s.card: [x.record_stream(torch.cuda.current_stream()) for x in (V.keep, e, S.on)]
        s.done(V.me); s.clock['cutting (handing over)' if s.card else 'cutting'] += time.time() - t; return o
    def layers(s, A, B, E, back=True):
        """sheets.layers: the scan at A + e*B. back: as a numpy array, else a tensor on the card"""
        A = np.ascontiguousarray(A, 'f8'); B = np.ascontiguousarray(np.broadcast_to(np.asarray(B, 'f8'), A.shape)); E = np.ascontiguousarray(E, 'f8'); n, ne = len(A), len(E); q = torch.cuda.current_stream().cuda_stream if s.card else None
        if not n: return np.zeros((ne, 0), 'u1')
        if s.card: a, b, e = (torch.from_numpy(x.copy() if not x.flags.writeable else x).cuda() for x in (A, B, E)); p = [x.data_ptr() for x in (a, b, e)]; lo, hi = (torch.stack([getattr(a + k * b, f)(0) for k in (float(E.min()), float(E.max()))]).cpu().numpy() for f in ('amin', 'amax')); o = torch.empty((ne, n), dtype=torch.uint8, device='cuda')
        else: p = [x.ctypes.data for x in (A, B, E)]; lo, hi = (np.stack([f(A + k * B, 0) for k in (E.min(), E.max())]) for f in (np.min, np.max)); o = np.zeros((ne, n), 'u1')
        V = s.vol(lo.min(0) - 1, hi.max(0) + 2, lambda V, K: s.l.mark_list(q, ctypes.byref(V), p[0], p[1], n, p[2], ne, K)); ok(s.l.cut_list(q, ctypes.byref(V), p[0], p[1], n, p[2], ne, o.data_ptr() if s.card else o.ctypes.data)); s.done(V.me); return o.cpu().numpy() if s.card and back else o
def named_windows(windows):
    """Return (window, number of crops) once per origin, in first-seen order.

    Cropping an overlap strip can give it the next window's filename. Only
    discard a strip when a real window contains all its pixels. Inventing a
    larger rectangle would change the reader input and its normalisation.
    """
    groups = collections.defaultdict(list)
    for window in windows:
        groups[tuple(window[:2])].append(window)
    for origin, group in groups.items():
        largest = max(group, key=lambda w: w[2] * w[3])
        if any(h > largest[2] or w > largest[3] for _, _, h, w in group):
            raise ValueError(f'no single crop covers all windows at {origin}: {group}')
        yield largest, len(group)


def jobs(items, where='/in/sheets'):
    """Return jobs for Ahead, recording narrow windows in jobs.small."""
    J = {}
    jobs.small = []
    for sc, name, src in items:
        for (y0, x0, h, w), _ in named_windows(Sheet(src).windows()):
            k = f'{where}/{sc}__{name}_y{y0:05d}_x{x0:05d}.vol'
            if k in J:
                raise ValueError(f'two sheets would overwrite {k}')
            if min(h, w) < 384:
                jobs.small.append(k)
            J[k] = (src, y0, x0, h, w)
    return J
def order(sheets, scans=None, room=15000):
    """the order in which sheets should be drawn so that neighbours follow one another: a list of places in `sheets`. sheets: sources as for grid(), or functions that return one (an array (..., 3) of some of a sheet's places z, y, x will do); scans: the scan of each, if they aren't all of one.
    One after the other, always the sheet of which the largest part lies in blocks of the scan that the last ones touched; if none shares anything, the nearest. room: how many blocks count as "the last ones" (15,000 of 64 voxels: the usable half of a ring of 8 GB).
    No number of any map depends on the order; only how often a block is fetched. Reads the traces only: 3 s for 519 sheets of PHerc. 841 (811 cm2)"""
    scans = [str(v) for v in scans] if scans else [''] * len(sheets); V = sorted(set(scans)); assert len(V) < 32
    def look(s, v):
        a = grid(s() if callable(s) else s); p = a[np.isfinite(a).all(-1)]; k = (p // 64).astype('i8'); return np.unique(V.index(v) << 58 | k[:, 0] << 38 | k[:, 1] << 19 | k[:, 2]), np.append(p.mean(0) if len(p) else np.zeros(3), 1e9 * V.index(v))
    with ThreadPoolExecutor(8) as T: C, m = zip(*T.map(look, sheets, scans)) if sheets else ((), ())
    if not C: return []
    n = len(C); z = np.array([len(c) for c in C]); m = np.array(m); u, i = np.unique(np.concatenate(C), return_inverse=True); own = np.split(i, np.cumsum(z)[:-1]); who = np.repeat(np.arange(n), z)[np.argsort(i, kind='stable')]; first = np.append(0, np.cumsum(np.bincount(i, minlength=len(u)))); held, share, left, out, line, total = np.zeros(len(u), bool), np.zeros(n), np.ones(n, bool), [], collections.deque(), 0; j = int(np.lexsort((m[:, 0], m[:, 3]))[0])          # who[first[b]:first[b + 1]]: the sheets that touch block b
    def turn(b, w):          # blocks come (w = 1) or go
        held[b] = w > 0; l = first[b + 1] - first[b]; np.add.at(share, who[np.repeat(first[b] - np.append(0, np.cumsum(l)[:-1]), l) + np.arange(l.sum())], w)
    while True:
        out.append(j); left[j] = False; new = own[j][~held[own[j]]]; total += len(new); len(new) and (turn(new, 1), line.append(new))
        while total > room and len(line) > 1: b = line.popleft(); total -= len(b); turn(b, -1)
        if not left.any(): return out
        s = np.where(left, share / np.maximum(z, 1), -1); k = int(s.argmax()); j = k if s[k] > 0 else int(np.where(left, ((m - m[j]) ** 2).sum(1), np.inf).argmin())
class Turn:
    """places on the card are given out in the order of the windows, so that a window only ever waits for earlier ones"""
    def __init__(s, line, i): s.l, s.i, s.gone = line, i, False
    def wait(s):
        with s.l.c: s.l.c.wait_for(lambda: s.l.now == s.i)
    def over(s):
        if s.gone: return
        s.wait(); s.gone = True
        with s.l.c: s.l.now += 1; s.l.c.notify_all()
class Ahead:
    """a run of many windows in a known order. jobs: {name: (Sheet or its source, y0, x0, h, w)}; n: windows on their way at once"""
    def __init__(s, C, jobs, n=12):
        s.C, s.J, s.n, s.names, s.F, s.sent, s.now, s.S = C, jobs, n, list(jobs), {}, 0, 0, {}; s.at = {k: i for i, k in enumerate(s.names)}; s.left = collections.Counter(str(j[0]) if isinstance(j[0], str) else id(j[0]) for j in jobs.values()); s.c, s.lock, s.own = threading.Condition(), threading.RLock(), threading.local(); s.T = ThreadPoolExecutor(n); s.more(0)
    def more(s, i):
        with s.lock:
            while s.sent < min(len(s.names), i + s.n): s.F[s.sent] = s.T.submit(s.plan, s.sent); s.sent += 1
    def sheet(s, src):
        if isinstance(src, Sheet): return src
        with s.lock:
            f = s.S.get(src)
            if f is None: f = s.S[src] = threading.Event(), []
            else: src = None
        if src is not None: f[1].append(Sheet(src)); f[0].set()
        f[0].wait(); return f[1][0]
    def plan(s, i):
        turn = Turn(s, i)
        try:
            src, *w = s.J[s.names[i]]
            if not s.C.card: return s.C.plan(s.sheet(src), *w, turn=turn)
            if not hasattr(s.own, 'q'): s.own.q = torch.cuda.Stream()
            with torch.inference_mode(), torch.cuda.stream(s.own.q): return s.C.plan(s.sheet(src), *w, turn=turn)
        finally: turn.over()
    def layers(s, name):
        """the layers of the window `name`, on the current stream; may be called from several threads. Every window has to be asked for, about in the order given"""
        i = s.at[name]; s.more(i + 1); t = time.time(); f = s.F.pop(i, None); p = f.result() if f else s.C.plan(s.sheet(s.J[name][0]), *s.J[name][1:])          # asked for a second time: planned again
        s.C.clock['drawing waits for blocks'] += time.time() - t; v = s.C.cut(p); src = s.J[name][0]; k = src if isinstance(src, str) else id(src)
        with s.lock:
            s.left[k] -= 1
            if not s.left[k]: s.S.pop(src, None) if isinstance(src, str) else setattr(src, 'on', None)          # the sheet's last window: its grid leaves the card
        return v
def ok(e): assert e == 0, f'the card refused a step: {e}'
def lib(card):
    """the cutting steps, ready-made beside this file"""
    if card: c = torch.cuda.get_device_capability(); p = f'{HERE}/cut_{c[0]}{c[1]}_{zlib.crc32(b"".join(open(f"{HERE}/{f}", "rb").read() for f in ("cut.h", "cut_api.h", "cut.cu"))):08x}.so'
    else: p = HERE + '/cut_cpu.so'
    l = ctypes.CDLL(p); L = ctypes.c_long; l.mark_sheet.argtypes = l.cut_sheet.argtypes = [P] * 5; l.mark_list.argtypes = l.cut_list.argtypes = [P, P, P, P, L, P, I, P]; return l
def same(path, n=48, seed=0, threads=128):
    """is the packed copy of a scan the plain one, number for number? n random blocks of 128 voxels round the middle, from both. -> (blocks with something in them, numbers that differ). Once per scan before the first real cut"""
    f = Feed(threads, 0); a, b = Scan(path, f, True), Scan(path, f, False); c = 1 << b.s; g = np.array([-(-k // c) for k in a.sh]); K = np.unique((g * (.5 + np.random.default_rng(seed).uniform(-.22, .22, (4 * n, 3)))).astype('i8'), axis=0); K = K[np.random.default_rng(seed).permutation(len(K))[:n]]; x = np.zeros((len(K), c, c, c), 'u1'); b.read(K >> 4, K & 15, np.zeros(len(K), 'i8'), np.zeros(len(K), 'i8'), x.ctypes.data + np.arange(len(K)) * c ** 3); y = np.zeros_like(x); m = c // 64
    B = np.concatenate([K * m + np.array(d) for d in np.ndindex(m, m, m)]); at = np.tile(np.arange(len(K)), m ** 3); D = np.repeat(np.array(list(np.ndindex(m, m, m))), len(K), 0); q, k = B >> a.b, B & (1 << a.b) - 1; U = [tuple(t) for t in np.unique(q, axis=0).tolist()]; a.index(U); e = np.array([a.I[tuple(t)][tuple(j)] if a.I[tuple(t)] is not None else (NONE, 0) for t, j in zip(q.tolist(), k.tolist())], 'u8'); w = np.nonzero(e[:, 0] != NONE)[0]; w = w[np.lexsort((e[w, 0], *q[w].T))]; z = np.empty((len(w), 64, 64, 64), 'u1')
    if len(w): a.read(q[w], k[w], e[w, 0].astype('i8'), e[w, 1].astype('i8'), z.ctypes.data + np.arange(len(w)) * 64 ** 3)
    for i, t in enumerate(w.tolist()): o = D[t] * 64; y[at[t], o[0]:o[0] + 64, o[1]:o[1] + 64, o[2]:o[2] + 64] = z[i]
    f.close(); return int(x.any((1, 2, 3)).sum()), int((x != y).sum())
def replace_layers(S, **k):
    """puts the card's cutter into the older program sheets.py: S.layers then fetches, samples and hands back the same numbers"""
    C, lock, f, old = {}, threading.Lock(), Feed(k.pop('threads', 256)), S.layers
    def layers(z, A, B, E, pool=None):
        if getattr(z, 'd', None): return old(z, A, B, E, pool)          # packed another way, like the sheet prediction: the old steps
        p = z.p
        with lock: p in C or C.__setitem__(p, Cutter(p, feed=f, **k))
        return C[p].layers(A, B, E)
    S.layers = layers; return C
