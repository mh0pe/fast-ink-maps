"""Unpacks Blosc data on the card (NVIDIA's nvCOMP), the same bytes as numcodecs. One reader for every task.
What it reads on the card: Blosc 1 with zstd, lz4/lz4hc or zlib inside, any byte shuffle: our .vol layers and the public scans' sheet predictions (zarr, blosc/zstd). Everything else (blosclz, snappy, bit shuffle, a file that doesn't add up, no card, no nvCOMP) goes the old way through numcodecs, by itself; CPU counts how often and why.
The scans themselves (…masked.zarr) are not packed at all, and the packed copies (….vcd3d.zarr) have a packing nvCOMP doesn't know.
    from card_unpack import vol, zarr, many
    head, v = vol('x.vol')                     # v: uint8 tensor on the card, (layers, H, W)
    T = many([bytes, bytes, ...])              # one flat uint8 tensor on the card for each Blosc block; put many small chunks in one call
    T = zarr([bytes, ...], compressor, shape)  # chunks of a zarr whose .zarray says "compressor"; None: not packed, just sent over
Needs: pip install nvidia-libnvcomp-cu13==6.1.0.15 (-cu12 for CUDA 12) and torch. Works on the current CUDA stream, waits for it, and may run in several threads, each on a stream of its own."""
import os, sys, glob, json, struct, ctypes, collections, threading, numpy as np, torch
CPU = collections.Counter(); L = None; WHY = None; LOCK = threading.Lock(); NAMES = {1: 'LZ4', 3: 'Deflate', 4: 'Zstd'}; BACKEND = int(os.environ.get('CARD_UNPACK', '0'))
class Opts(ctypes.Structure): _fields_ = [('backend', ctypes.c_int), ('rest', ctypes.c_char * 60)]        # 0: the hardware unpacker where the card has one and it knows the packing, otherwise the normal cores; 2: always the cores
class No(Exception): pass
def lib():
    global L, WHY
    with LOCK:
        if L is None and WHY is None:
            try:
                f = [x for p in (os.environ.get('NVCOMP', ''), *sys.path) if p for x in glob.glob(p + '/nvidia/libnvcomp/lib64/libnvcomp.so.6') + glob.glob(p + '/libnvcomp.so.6')]; assert torch.cuda.is_available(), 'no card'; assert f, 'nvCOMP is not installed'; l = ctypes.CDLL(f[0]); p, n = ctypes.c_void_p, ctypes.c_size_t
                for a in NAMES.values():
                    t, d = getattr(l, f'nvcompBatched{a}DecompressGetTempSize'), getattr(l, f'nvcompBatched{a}DecompressAsync'); t.argtypes = [n, n, Opts, ctypes.POINTER(n), n, p]; d.argtypes = [p, p, p, p, n, p, n, p, Opts, p, p]
                L = l
            except Exception as e: WHY = str(e)[:200]
    if L is None: raise No(WHY)
    return L
def parse(b):
    """a Blosc block -> bytes it gives, packing, shuffle, element size, [(where in b, how long, where it goes, how long, packed?)]"""
    b = memoryview(b); ver, _, fl, ts, nb, bs, cb = struct.unpack('<BBBBIII', b[:16])
    if ver != 2: raise No(f'Blosc format {ver}')
    if cb > len(b): raise No('cut short')
    if fl & 2: return nb, 0, False, ts, bs, [(16, nb, 0, nb, False)] if nb else []
    a = fl >> 5
    if a not in NAMES: raise No(f'packing number {a}')
    if fl & 4: raise No('bit shuffle')
    n = -(-nb // bs) if nb else 0; at = np.frombuffer(b[16:16 + 4 * n], '<i4'); S = []
    for i, p in enumerate(at.tolist()):
        z = min(bs, nb - i * bs); k = ts if not fl & 16 and z == bs and ts > 1 else 1
        for j in range(k):
            c = struct.unpack('<i', b[p:p + 4])[0]; o = z // k
            if c <= 0 or p + 4 + c > cb: raise No('a block that does not add up')
            S.append((p + 4, c, i * bs + j * o, o, c != o)); p += 4 + c
    return nb, a, bool(fl & 1) and ts > 1, ts, bs, S
def cpu(b, why):
    import numcodecs; CPU[why] += 1; r = numcodecs.Blosc().decode(b); return torch.from_numpy(np.frombuffer(r, 'u1').copy()).cuda()
@torch.inference_mode()
def many(bufs, backend=None):
    out, P = [None] * len(bufs), []
    for i, b in enumerate(bufs):
        try: lib(); P.append((i, *parse(b)))
        except No as e: out[i] = cpu(b, str(e))
    if not P: return out
    q = torch.cuda.current_stream(); al = lambda n: (n + 7) & ~7; src = np.zeros(1, 'i8'); J = []; at = to = 0; big = []
    for i, nb, a, sh, ts, bs, S in P:
        big.append(to)
        for p, c, o, n, packed in S: s = 2 if packed and a == 3 else 0; J.append((i, p + s, c - s, at, to + o, n, a if packed else 0)); at += al(c - s)
        to += (nb + 255) & ~255
    h = torch.empty(max(at, 8), dtype=torch.uint8, pin_memory=True); H = h.numpy(); V = {i: np.frombuffer(b, 'u1') for i, b in enumerate(bufs)}
    for i, p, c, x, _, _, _ in J: H[x:x + c] = V[i][p:p + c]
    d = h.to('cuda', non_blocking=True); y = torch.empty(max(to, 8), dtype=torch.uint8, device='cuda'); keep = [h, d]; checks = []
    for k in sorted({j[6] for j in J}):
        op = Opts(2 if k == 3 else BACKEND if backend is None else backend, b'')          # zlib on the B300's hardware unpacker stops the card: always on the cores
        K = [j for j in J if j[6] == k]
        if k == 0:
            for _, _, c, x, o, n, _ in K: y[o:o + n] = d[x:x + n]
            continue
        t = np.array([(d.data_ptr() + x, c, n, y.data_ptr() + o) for _, _, c, x, o, n, _ in K], 'i8').T.copy(); g = torch.from_numpy(t).pin_memory(); G = g.to('cuda', non_blocking=True); m = len(K); got = torch.zeros(m, dtype=torch.int64, device='cuda'); st = torch.full((m,), -1, dtype=torch.int32, device='cuda'); z = ctypes.c_size_t(); f = getattr(L, f'nvcompBatched{NAMES[k]}DecompressGetTempSize'); e = f(m, int(t[2].max()), op, ctypes.byref(z), int(t[2].sum()), q.cuda_stream)
        if e: raise RuntimeError(f'nvCOMP temp size: {e}')
        w = torch.empty(z.value + 8, dtype=torch.uint8, device='cuda'); e = getattr(L, f'nvcompBatched{NAMES[k]}DecompressAsync')(G[0].data_ptr(), G[1].data_ptr(), G[2].data_ptr(), got.data_ptr(), m, w.data_ptr(), z.value, G[3].data_ptr(), op, st.data_ptr(), q.cuda_stream)
        if e: raise RuntimeError(f'nvCOMP: {e}')
        keep += [g, G, w]; checks.append(([j[0] for j in K], (st != 0) | (got != G[2])))
    bad = {i for I, c in checks for i, x in zip(I, c.cpu().tolist()) if x}; q.synchronize()
    for (i, nb, a, sh, ts, bs, S), o in zip(P, big):
        r = y[o:o + nb]
        if i in bad: out[i] = cpu(bufs[i], 'the card could not read it'); continue
        if sh:                                                                # put the shuffled bytes back in order, block by block
            f = nb // bs * bs; r2 = torch.empty_like(r); r2[:f] = r[:f].view(-1, ts, bs // ts).transpose(1, 2).reshape(-1) if bs % ts == 0 else 0
            if bs % ts: out[i] = cpu(bufs[i], 'odd block size'); continue
            if nb > f: l = r[f:]; n = len(l) // ts * ts; r2[f:f + n] = l[:n].view(ts, -1).t().reshape(-1); r2[f + n:] = l[n:]
            r = r2
        out[i] = r
    q.synchronize(); return out
def vol(f):
    """one of our .vol layer files -> its head, the layers on the card"""
    b = open(f, 'rb').read() if isinstance(f, str) else f; h = json.loads(bytes(b[:4096]).decode().strip().strip('\0')); return h, many([memoryview(b)[4096:]])[0].view(h.get('shape', (21, 2048, 2048)))
def zarr(bufs, compressor, shape):
    """whole chunks of a zarr of bytes ('|u1', order C) -> tensors on the card; an empty place (None) stays None"""
    k = [i for i, b in enumerate(bufs) if b is not None]; o = [None] * len(bufs)
    if compressor and compressor.get('id') != 'blosc':
        import numcodecs; c = numcodecs.get_codec(compressor); r = [torch.from_numpy(np.frombuffer(c.decode(bufs[i]), 'u1').copy()).cuda() for i in k]; CPU[compressor.get('id')] += len(k)
    elif compressor: r = many([bufs[i] for i in k])
    else: r = [torch.from_numpy(np.frombuffer(bufs[i], 'u1').copy()).cuda() for i in k]
    for i, t in zip(k, r): o[i] = t.view(shape)
    return o
def check(names=('zstd', 'lz4', 'lz4hc', 'zlib', 'blosclz')):
    """made-up data in every packing, sizes that don't come out even, and broken files: all bytes against numcodecs. python3 card_unpack.py"""
    import numcodecs; r = np.random.default_rng(0); B = numcodecs.Blosc; n = bad = 0; lib(); E = []
    for cname in names:
        for sh in (B.NOSHUFFLE, B.SHUFFLE, B.BITSHUFFLE):
            for dt in ('u1', '<u2', '<f4', '<f8'):
                for size in (1, 100, 4096, 131072, 262147, 1000003):
                    a = [(r.normal(100, 9, size).astype(dt)), np.zeros(size, dt), r.integers(0, 255, size).astype(dt)]
                    for x in a: E.append((B(cname, 3, sh).encode(x), x.tobytes()))
    for i in range(0, len(E), 64):
        for t, (_, x) in zip(many([e[0] for e in E[i:i + 64]]), E[i:i + 64]): n += 1; bad += t.cpu().numpy().tobytes() != x
    return dict(tried=n, wrong=bad, old_way=dict(CPU))
if __name__ == '__main__': r = check(*[sys.argv[1:]] if sys.argv[1:] else []); print(r); sys.exit(r['wrong'] > 0)
