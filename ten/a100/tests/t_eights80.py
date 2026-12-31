"""Does a map depend on how many squares are drawn at a time? In the unpacked pack: python t_eights80.py BASE FOLDER NAMES 8x8 16x16 32x32 ...   (squares for V5 x squares for V3; FOLDER/in/.../*.vol: layers cut beforehand; NAMES: a word every file name must hold)
Each pair of sizes is drawn in a process of its own; then every map, 16-bit pictures included, is compared with the first pair's. 25 December, 01:29 UTC, two windows of PHerc. 841: 0 of 36 files differ between 8, 16 and 32; before eights.py 16 of 36 did (places that differ: 4 to 10%, by at most 9 of 65,535)."""
import glob, hashlib, json, os, subprocess, sys, time
def one(base, folder, names, a, b, out):
    import maps80; maps80.setup(os.path.abspath(base)); import quick10; quick10.start(os.environ['NVCACHE']); import both10 as B; F = sorted(f[len(folder):] for f in glob.glob(folder + '/in/*/*.vol') if names in f); t = time.time()
    r = B.run(F, folder, out + '/v5', out + '/v3', nb5=a, nb3=b, ns=1, ahead=1, sixteen=True); s = {os.path.relpath(p, out): hashlib.md5(open(p, 'rb').read()).hexdigest() for p in glob.glob(out + '/**/*.*', recursive=True)}; json.dump(dict(files=s, nb=r['nb'], redrawn=r['redrawn'], gb=r['gb'], s=round(time.time() - t, 1)), open(out + '.json', 'w'))
def differ(a, b, A, B):
    """places that differ in the 16-bit pictures of each reader, of how many, by how much at most"""
    import cv2, numpy as np; most = {}
    for k in a:
        if a[k] != b[k] and k.endswith('_16.png'): x, y = (cv2.imread(f'{o}/{k}', -1).astype('i4') for o in (A, B)); d = abs(x - y); m = most.setdefault(k[:2], [0, 0, 0]); m[0] += int((d > 0).sum()); m[1] += d.size; m[2] = max(m[2], int(d.max()))
    return most
if __name__ == '__main__':
    base, folder, names, *sizes = sys.argv[1:]
    if sizes[0] == 'one': one(base, folder, names, *map(int, sizes[1].split('x')), sizes[2]); sys.exit()
    O = f'/tmp/eights{os.getpid()}/'; R = {}
    for z in sizes: subprocess.run([sys.executable, '-B', __file__, base, folder, names, 'one', z, O + z], check=True, stdout=subprocess.DEVNULL); R[z] = json.load(open(O + z + '.json'))
    f = R[sizes[0]]['files']; print(json.dumps({z: dict(files=len(r['files']), differ=sum(r['files'].get(k) != v for k, v in f.items()), places=differ(f, r['files'], O + sizes[0], O + z), redrawn=r['redrawn'], gb=r['gb'], s=r['s']) for z, r in R.items()}, indent=0))
