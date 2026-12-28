"""A quick start on the big card. NVIDIA's own convolution programs come ready for another card of the family; the card's driver translates each of them the first time it is used (B300: 17 of the 20 seconds before the first square). Two remedies, both only settings of the driver, the programs that run are the same:
  it translates with many processors at once (CUDA_BINARY_LOADER_THREAD_COUNT; default: one);
  what it has translated is kept in a folder that outlives the machine (176 MB for both readers).
    import quick10; quick10.start('/w/ten/run/nvcache')     # before anything touches the card, best before `import torch`
    ... both10.run(...) ...
    quick10.save()                                          # at the end: puts what is new into the folder; nothing new: does nothing
And the card is opened (about a second) while python still loads its packages. Without the folder a start costs about 8 s, with it about 4. A new driver, card or torch simply translates again and adds to the folder"""
import ctypes, os, shutil, threading, time
from concurrent.futures import ThreadPoolExecutor
HERE = '/tmp/nvcache'; kept = None; waits = []; took = {}
def files(d): return {os.path.relpath(os.path.join(p, f), d): os.path.getsize(os.path.join(p, f)) for p, _, F in os.walk(d) for f in F}
def copy(a, b, names):
    """many files at once; each appears under its name only when it is whole"""
    def one(n): p = os.path.join(b, n); os.makedirs(os.path.dirname(p), exist_ok=True); t = f'{p}.{os.getpid()}.part'; shutil.copyfile(os.path.join(a, n), t); os.replace(t, p)
    with ThreadPoolExecutor(16) as q: list(q.map(one, names))
def start(keep=None, here=HERE):
    """keep: the folder that outlives the machine (may be empty or not there yet)"""
    global kept, HERE
    HERE, kept = here, keep; os.makedirs(here, exist_ok=True); os.environ.update(CUDA_CACHE_PATH=here, CUDA_CACHE_MAXSIZE=str(4 << 30)); os.environ.setdefault('CUDA_BINARY_LOADER_THREAD_COUNT', str(min(16, os.cpu_count() or 1)))
    def work():
        t = time.time()
        try:
            if keep and os.path.isdir(keep): n = files(keep); copy(keep, here, n); took.update(files=len(n), mb=round(sum(n.values()) / 1e6), s=round(time.time() - t, 2))
        except OSError as e: took['trouble'] = repr(e)[:200]           # then the driver translates what is missing
        t = time.time()                                                # the settings above count from here on: the driver reads them once
        try: d, c = ctypes.c_int(), ctypes.c_void_p(); u = ctypes.CDLL('libcuda.so.1'); took['card opened'] = [u.cuInit(0), u.cuDeviceGet(ctypes.byref(d), 0), u.cuDevicePrimaryCtxRetain(ctypes.byref(c), d), round(time.time() - t, 2)]      # the same place on the card that torch uses
        except (OSError, AttributeError) as e: took['card not opened'] = repr(e)[:200]
    x = threading.Thread(target=work); x.start(); waits.append(x)
def fetch(*paths):
    """reads files that are needed in a moment, so that they lie in the machine's memory by then"""
    def one(p):
        try:
            with open(p, 'rb', buffering=0) as f:
                while f.read(1 << 24): pass
        except OSError: pass
    for p in paths: threading.Thread(target=one, args=(p,), daemon=True).start()
def wait():
    """before the first step on the card"""
    for x in list(waits): x.join()
def save():
    """-> how many files were new, MB"""
    if not kept: return 0, 0
    a, b = files(HERE), files(kept) if os.path.isdir(kept) else {}; new = [n for n in a if n not in b and n.endswith('.bin')]
    if new: copy(HERE, kept, new + [n for n in a if not n.endswith('.bin') and n not in b])
    return len(new), round(sum(a[n] for n in new) / 1e6)
