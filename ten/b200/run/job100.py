"""What the parts of a run on either GPU share: start, instruments, records. Every part is a program of its own: python <part>.py PACK BASE RES ...
PACK: the unpacked run100.tgz; BASE: the folder of base.sh; RES: where records go. A record is written again after every step, so that what was measured stays when a part breaks off."""
import json, os, sys, threading, time, traceback
T0 = time.time(); HERE = os.path.dirname(os.path.abspath(__file__))
class Record(dict):
    """a dictionary that knows its file"""
    def __init__(s, path, **k): super().__init__(**k); s.path = path; s['began'] = time.strftime('%H:%M:%S UTC', time.gmtime(T0)); s.save()
    def save(s): s['seconds so far'] = round(time.time() - T0, 1); t = s.path + '.t'; json.dump(s, open(t, 'w'), indent=1, default=str); os.replace(t, s.path)
    def step(s, name, f, *a, **k):
        """one step; a failure is written down and the next one goes on"""
        t = time.time()
        try: s[name] = f(*a, **k); print(f'{time.time() - T0:7.1f} s  {name}: done in {time.time() - t:.1f} s', flush=True)
        except Exception: s[name] = dict(error=traceback.format_exc()[-1800:]); s.setdefault('failed', []).append(name); print(f'{time.time() - T0:7.1f} s  {name}: FAILED\n{traceback.format_exc()[-1500:]}', flush=True)
        s.save(); return s[name]
def begin(pack, base):
    """places, the driver's own store of translated steps, torch, the pack's programs -> torch, both10, ten, meter"""
    pack, base = os.path.abspath(pack), os.path.abspath(base); sys.dont_write_bytecode = True; sys.path.insert(0, pack); import maps100; maps100.setup(base); import quick10; quick10.start(os.environ['NVCACHE']); import torch, pack100, both10, ten; quick10.wait(); pack100.card(); pack100.todays_steps(); assert all(os.path.dirname(os.path.abspath(m.__file__)) == pack for m in (maps100, quick10, pack100, both10, ten)), 'a program from another place than the pack'
    if HERE not in sys.path: sys.path.append(HERE)
    import joule; print(f'{time.time() - T0:7.1f} s  programs there', flush=True); return torch, both10, ten, joule.Meter()
def laps(torch, m, L, sec=2., first=.5):
    """replays recorded passes again and again, in turn, as a drawing run does. L: [(stream, graph, squares), ...] -> ms, joules, watts, MHz, and the same for two squares.
    watts: from the card's own energy counter while the passes run (as joule.py); joules a pass: watts times time"""
    def go(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for i in range(n):
            q, g, _ = L[i % len(L)]
            with torch.cuda.stream(q): g.replay()
        torch.cuda.synchronize(); return t, time.perf_counter()
    k = len(L); a, b = go(2 * k); a, b = go(2 * k); one = (b - a) / (2 * k); go(max(k, int(first / one) // k * k)); n = max(2 * k, int(sec / one) // k * k); stop, out, clocks = threading.Event(), [], []; w = threading.Thread(target=m.watch, args=(stop, out, clocks)); w.start(); a, b = go(n); stop.set(); w.join()
    o = [x for x in out if a + .1 * (b - a) <= x[0] <= b]; W = (o[-1][1] - o[0][1]) / (o[-1][0] - o[0][0]) if len(o) > 2 else float('nan'); sq = sum(s for *_, s in L) / k; ms = (b - a) * 1000 / n; c = clocks[len(clocks) // 4:]
    return dict(ms=round(ms, 3), W=round(W, 1), J=round(W * ms / 1000, 3), MHz=round(sum(c) / max(1, len(c))), passes=n, readings=len(o), ms_a_pair=round(ms * 2 / sq, 4), J_a_pair=round(W * ms / 1000 * 2 / sq, 4))
def rest(m, sec=2.):
    """the card with nothing to do"""
    return m.run(None, sec)
