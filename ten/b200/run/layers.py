"""python layers.py FOLDER [scroll/name ...]: the published layers of testing papyrus that the B300's stored maps were drawn from, straight from the public store, as raw arrays FOLDER/<name>.npy (21, H, W).
841: three published pieces; 814: one, in two windows (x 0 to 4096 and 3584 to the end), as the comparison of 24 December drew them. The store has 28 layers a piece; layers 4 to 24 are the readers' 21 (14 is the sheet)."""
import concurrent.futures, hashlib, json, os, sys, time, urllib.error, urllib.request, numpy as np
B = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
P = {'20260220213127': 'PHerc0841/segments/20260220213127-w00/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/0', '20260220214732': 'PHerc0841/segments/20260220214732-auto_grown_20260220144552896/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/0',
     '20260221022814': 'PHerc0841/segments/20260221022814-auto_grown_20260220174252405/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/0', '20250925212701': 'PHerc0814/segments/20250925212701-auto_grown_20250925212701145/surface-volumes/9.362um-1.2m-113keV-volume-20250804134230.zarr/0'}
def get(k, tries=4):
    for n in range(tries):
        try: return urllib.request.urlopen(B + k, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
            if n == tries - 1: raise
        except OSError:
            if n == tries - 1: raise
        time.sleep(.5 * 2 ** n)
def whole(name, a=4, b=25, threads=48):
    """layers a to b - 1 of a published piece"""
    p = P[name]; m = json.loads(get(p + '/.zarray')); D, H, W = m['shape']; d, cy, cx = m['chunks']; assert d == D and m['compressor'] is None and m['dtype'] == '|u1', m; v = np.zeros((b - a, H, W), 'u1')
    def one(q):
        r = get(f'{p}/0/{q[0]}/{q[1]}')
        if r is None: return 0
        r = np.frombuffer(r, 'u1').reshape(D, cy, cx)[a:b]; y, x = q[0] * cy, q[1] * cx; v[:, y:y + cy, x:x + cx] = r[:, :H - y, :W - x]; return 1
    with concurrent.futures.ThreadPoolExecutor(threads) as T: n = sum(T.map(one, [(i, j) for i in range(-(-H // cy)) for j in range(-(-W // cx))]))
    return v, n
if __name__ == '__main__':
    o = sys.argv[1]; os.makedirs(o, exist_ok=True)
    for k in sys.argv[2:] or P:
        t = time.time(); v, n = whole(k); np.save(f'{o}/{k}.npy', v); print(k, v.shape, n, 'blocks', hashlib.sha256(v.tobytes()).hexdigest()[:16], 'papyrus', int((v[10] > 0).sum()), round(time.time() - t, 1), 's', flush=True)
