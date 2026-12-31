import ctypes, torch, time, os, sys
N = ctypes.CDLL('libnvidia-ml.so.1'); N.nvmlInit_v2(); H = ctypes.c_void_p(); N.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(H))
def en(): v = ctypes.c_ulonglong(); N.nvmlDeviceGetTotalEnergyConsumption(H, ctypes.byref(v)); return v.value / 1000
def ck(): v = ctypes.c_uint(); N.nvmlDeviceGetClockInfo(H, 1, ctypes.byref(v)); return v.value
P, i = ctypes.c_void_p, ctypes.c_int; L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prx80.so')); L.prx.argtypes = [P] + [i] * 3 + [P] * 3 + [i]; q = torch.cuda.current_stream().cuda_stream
g = torch.Generator('cuda').manual_seed(0); silu = lambda x: x * torch.sigmoid(x); A = {'real': silu(torch.randn(8 * 16 * 64, device='cuda', generator=g)).half(), 'zero': torch.zeros(8 * 16 * 64, device='cuda').half(), 'one': torch.ones(8 * 16 * 64, device='cuda').half()}; B = {'real': (torch.randn(8 * 16 * 64, device='cuda', generator=g) * .03).half(), 'zero': A['zero'], 'one': A['one']}; O = torch.zeros(256, device='cuda')
def go(m, a, b, same, blocks=108, n=6000, s=.7):
    f = lambda: L.prx(q, m, blocks, n, A[a].data_ptr(), B[b].data_ptr(), O.data_ptr(), same); t = time.time()
    while time.time() - t < .3: f(); torch.cuda.synchronize()
    e, t, k = en(), time.time(), 0
    while time.time() - t < s: f(); f(); torch.cuda.synchronize(); k += 2
    c = ck(); t = time.time() - t; e = en() - e; I = k * blocks * 8 * 16 * n; print(f'mode {m} a {a} b {b} same {same} units {blocks}: {e / I * 1e9:.2f} nJ an instruction (with idle), {(e - 85 * t) / I * 1e9:.2f} without 85 W idle; {e / t:.0f} W, clock {c}, clocks an instruction and quarter unit {t * c * 1e6 / (k * 2 * 16 * n):.2f}', flush=True)
def main():
    import io, contextlib; b = io.StringIO()
    with contextlib.redirect_stdout(b):
        for x in [(0, 'zero', 'zero', 0), (0, 'real', 'real', 0), (1, 'real', 'real', 0), (2, 'real', 'real', 0)]: go(*x, blocks=54, s=.4)
        for x in [(0, 'zero', 'zero', 0), (0, 'real', 'real', 0), (2, 'real', 'real', 0)]: go(*x, s=.6)
    return b.getvalue().split('\n')
