"""python card100.py PACK BASE RES: which card and machine is this, what does it allow, and how quick are memory and arithmetic at what watts. No serial numbers, no addresses."""
import sys, os, json, time, subprocess, ctypes, platform, shutil, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.append(HERE); from job100 import Record, begin, rest
Q = 'name,driver_version,vbios_version,memory.total,memory.used,power.draw,power.limit,power.default_limit,power.min_limit,power.max_limit,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,clocks.max.gr,persistence_mode,mig.mode.current,ecc.mode.current,compute_mode,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,temperature.gpu,clocks_event_reasons.active'
def sh(*a, s=25): r = subprocess.run(a, capture_output=True, text=True, timeout=s); return r.stdout.strip() if r.returncode == 0 else f'exit {r.returncode}: {(r.stderr or r.stdout).strip()[:300]}'
def smi():
    o = {}; a = sh('nvidia-smi', '--query-gpu=' + Q, '--format=csv,noheader'); v = a.split('\n')[0].split(', ')
    if len(v) == len(Q.split(',')): o = dict(zip(Q.split(','), v))
    else:                                                       # a name this driver doesn't know spoils the whole line: one by one
        for k in Q.split(','): o[k] = sh('nvidia-smi', '--query-gpu=' + k, '--format=csv,noheader').split('\n')[0][:120]
    o['cards seen'] = len(sh('nvidia-smi', '--query-gpu=name', '--format=csv,noheader').split('\n')); o['CUDA of the driver'] = (re.search(r'CUDA Version\s*:?\s*([\d.]+)', sh('nvidia-smi')) or [0, '?'])[1]; return o
def clocks():
    a = sh('nvidia-smi', '-q', '-d', 'SUPPORTED_CLOCKS'); m = [int(x) for x in re.findall(r'Memory\s*:\s*(\d+) MHz', a)]; g = [int(x) for x in re.findall(r'Graphics\s*:\s*(\d+) MHz', a)]; return dict(memory=m[:4], graphics=[max(g), min(g), len(g)] if g else a[:200])
def allowed():
    """clocks and power: what the machine lets us set. Nothing is changed"""
    a = sh('nvidia-smi', '-q', '-d', 'CLOCK,POWER,PERFORMANCE,VOLTAGE'); return [l.rstrip() for l in a.split('\n') if ':' in l and 'Timestamp' not in l and 'GPU 0' not in l][:90]
def machine():
    r = lambda f: open(f).read().strip() if os.path.exists(f) else None; c = r('/proc/cpuinfo'); m = dict(l.split(':', 1) for l in r('/proc/meminfo').split('\n') if ':' in l); f = re.search(r'^flags\s*:(.*)$', c, re.M)[1].split()
    return dict(processor=re.search(r'^model name\s*:\s*(.*)$', c, re.M)[1], processors=os.cpu_count(), usable=len(os.sched_getaffinity(0)), limit=r('/sys/fs/cgroup/cpu.max'), memory_GB=round(int(m['MemTotal'].split()[0]) / 1e6), memory_limit=r('/sys/fs/cgroup/memory.max'), avx512='avx512f' in f, avx2='avx2' in f, system=(re.search(r'PRETTY_NAME="(.*)"', r('/etc/os-release') or '') or [0, '?'])[1], kernel=platform.release(), python=sys.version.split()[0], disks={d: [round(x / 1e9) for x in shutil.disk_usage(d)[:3]] for d in ('/', '/tmp', os.environ.get('DATA', '/data')) if os.path.isdir(d)}, mounts=[' '.join(l.split()[:3])[:100] for l in r('/proc/mounts').split('\n') if l.split()[1] in ('/', '/data', '/dev/shm', os.environ.get('DATA', '/data'))])
def torch_says(torch):
    p = torch.cuda.get_device_properties(0); import pack100; o = {k: getattr(p, k) for k in dir(p) if not k.startswith('_') and isinstance(getattr(p, k), (int, float, str, bool)) and 'uuid' not in k and 'pci' not in k}; f = torch.cuda.mem_get_info(); return dict(properties=o, kind=torch.cuda.get_device_capability(), cards=torch.cuda.device_count(), free_GB=round(f[0] / 1e9, 1), all_GB=round(f[1] / 1e9, 1), versions=pack100.versions(), not_as_the_b300=pack100.others())
def attributes():
    """what the driver says of the chip (cuDeviceGetAttribute)"""
    L = ctypes.CDLL('libcuda.so.1'); d = ctypes.c_int(); assert L.cuInit(0) == 0 and L.cuDeviceGet(ctypes.byref(d), 0) == 0; o = {}
    for k, n in dict(clock_kHz=13, memory_clock_kHz=36, memory_bus_bits=37, L2_cache_bytes=38, units=16, copy_engines=40, shared_memory_a_block=8, shared_memory_a_unit=81, shared_memory_a_block_at_most=97).items(): v = ctypes.c_int(); o[k] = v.value if L.cuDeviceGetAttribute(ctypes.byref(v), n, d) == 0 else None
    return o
def memory(torch, m):
    """one stream over 4 GB, far more than any cache: reading and copying"""
    n = 1 << 30; x = torch.ones(n, device='cuda'); y = torch.zeros_like(x); o = {}
    for k, f, b in (('copy', lambda: y.copy_(x), 8 * n), ('read (sum)', lambda: x.sum(), 4 * n), ('write (fill)', lambda: y.fill_(1.), 4 * n)): a = m.run(f, .8); o[k] = dict(a, TB_a_second=round(b / a['ms'] / 1e9, 2))
    return o
def arithmetic(torch, m):
    """large matrix products of NVIDIA's own library: how near the card comes to its data sheet, and the watts it takes"""
    o = {}
    for k, t, n in (('float32', torch.float32, 16384), ('bfloat16', torch.bfloat16, 24576), ('float16', torch.float16, 24576)): a = torch.randn((n, n), device='cuda', dtype=t); b = torch.randn((n, n), device='cuda', dtype=t); c = torch.empty_like(a); r = m.run(lambda: torch.mm(a, b, out=c), .8); o[f'{k}, {n}'] = dict(r, T_multiplications_a_second=round(n ** 3 / r['ms'] / 1e9, 1)); del a, b, c
    return o
def main(PACK, BASE, RES):
    R = Record(RES + '/card.json'); R.step('nvidia-smi', smi); R.step('machine', machine); torch, B, ten, m = begin(PACK, BASE); R['energy meter'] = m.info; R.step('torch', torch_says, torch); R.step('chip', attributes); R.step('clocks it knows', clocks); R.step('at rest', rest, m); R.step('memory', memory, torch, m); R.step('arithmetic', arithmetic, torch, m); R.step('clock and power settings', allowed); R.step('after work', smi); print(json.dumps({k: R['nvidia-smi'].get(k) for k in ('name', 'driver_version', 'power.limit', 'power.max_limit', 'clocks.max.sm', 'memory.total')}), flush=True); return bool(R.get('failed'))
if __name__ == '__main__': sys.exit(main(*map(os.path.abspath, sys.argv[1:4])))
