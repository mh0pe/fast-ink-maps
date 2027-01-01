"""What the GPU-specific pack needs, beside the drawing programs.
card()                 verify that the GPU matches the pack
versions(), others()   card, driver, PyTorch, NVIDIA's convolutions: what last digits may depend on besides the steps; and which of them are not those of the B300 whose maps were approved
packing()              does this machine pack the same numbers into the same file bytes as that B300's machine did? If not, other bytes don't mean other numbers
todays_steps()         the three small steps that today's program (both5.py) would compile for itself, ready-made"""
import glob, hashlib, io, os, shutil, subprocess, sys, zipfile, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); B300 = dict(torch='2.16.0+cu132', cuda='13.2', convolutions=92801, driver='620.70.10')          # run/compared/2026-12-24_1911/draw.json: the maps drawn by the approved readers (state 77fe66e6)
TARGET = '100'  # Replaced by names100.py in the generated pack.
COMPATIBLE = {'100': ('100', '103'), '103': ('103',)}

def compatible(target, found):
    allowed = COMPATIBLE.get(target)
    if allowed is None:
        raise ValueError(f'Unknown pack target: {target!r}')
    return found in allowed

def detect():
    import torch
    major, minor = torch.cuda.get_device_capability()
    target = {(10, 0): '100', (10, 3): '103'}.get((major, minor))
    if target is None:
        raise RuntimeError(f'Expected B200 (10.0) or B300 (10.3), got {major}.{minor}')
    return target

def card():
    found = detect()
    if not compatible(TARGET, found):
        raise RuntimeError(f'Pack built for sm_{TARGET}, current GPU is sm_{found}. Rebuild with server.sh on this GPU.')

if __name__ == '__main__':
    print(detect())

def versions():
    import torch, cv2
    try: smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm', '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip().split('\n')[0]
    except Exception as e: smi = repr(e)[:120]
    return dict(card=torch.cuda.get_device_name(), smi=smi, driver=(smi.split(', ') + ['?', '?'])[1], torch=torch.__version__, cuda=torch.version.cuda, convolutions=torch.backends.cudnn.version(), python=sys.version.split()[0], opencv=cv2.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION, processors=os.cpu_count())
def others(): v = versions(); return ', '.join(f'{k} {v[k]} instead of {w}' for k, w in B300.items() if v[k] != w)
def made_up():
    """a picture and an array from whole numbers alone, the same on every machine: slopes, bands, a hole and something like noise"""
    import numpy as np; y, x = np.mgrid[0:480, 0:656].astype('i8'); a = (y * x // 97 + (y * 7919 + x * 104729) % 61 + (y // 40) * 9) % 255; a[100:220, 300:420] = 0
    return a.astype('u1'), (((y * y + 3 * x) % 2003 - 1001) / 128).astype('f2')
def packing():
    """(pictures, number files): True where this machine packs as the B300's did. The two sums are of made_up(), packed on a machine that packs all 81 files which the B300 saved of 841 and 814 into the very same bytes again (OpenCV 5.1.0, zlib 1.3; tests/repack.py)"""
    import cv2, numpy as np; a, b = made_up(); f = io.BytesIO(); md5 = lambda b: hashlib.md5(b).hexdigest()
    with zipfile.ZipFile(f, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:                                    # as both10.npz
        for k, x in dict(fwd=b, rev=b[::-1]).items():
            with z.open(k + '.npy', 'w', force_zip64=True) as g: np.lib.format.write_array(g, np.ascontiguousarray(x), allow_pickle=False)
    return md5(cv2.imencode('.png', a)[1].tobytes()) == '8b715a4243a97aa363b3641848cb16db', md5(f.getvalue()) == 'dd035d3cafbf6ab7a78fbe803dc16b15'
def todays_steps(kit=HERE):
    """puts them where today's program looks, under names with this user's number. Each appears only when it is whole: two programs may do this at once"""
    d = os.environ['NORMS_DIR']; os.makedirs(d, exist_ok=True); o = []; os.environ.setdefault('NVCC', kit + '/no_compiler.sh')          # today's program wants to see a compiler before it looks for the ready-made steps
    for f in sorted(glob.glob(kit + '/today/*.so')):
        t = f"{d}/{os.path.basename(f).replace('_U_', f'_{os.getuid()}_', 1)}"; o.append(t)
        if not os.path.exists(t): shutil.copy(f, f'{t}.{os.getpid()}'); os.replace(f'{t}.{os.getpid()}', t)
    return o
