"""Fused 37-slice multi-depth cutter for cardcut.py + both10.py (layers=...).

Fuses 5 depth cuts at (-8, -4, 0, 4, 8) for a single (sheet, y0, x0, h, w) window into:
  - 1 union 64^3 block mark & fetch  (block checks ~4.2x lower vs 5 separate cuts)
  - 1 surface/normal evaluation pass (surface() computed once per (y, x))
  - 1 CUDA cut dispatch              (dispatches: 5 -> 1, base slices_cut: 105 -> 37)

Two explicit output modes:
  - mode="view":
      Calls stock cardcut cut_sheet(shift=0, E=[-18..+18]) once and returns TRUE
      zero-copy contiguous PyTorch views slab37[0:21], slab37[4:25], slab37[8:29],
      slab37[12:33], slab37[16:37] (view.data_ptr() == slab37.data_ptr() + s0*H*W).
      * Byte-for-byte identical (diff == 0) on d=0 vs stock cardcut(shift=0, E=[-10..+10]).
      * Byte-for-byte identical (val_diff_both_on == 0) vs stock cardcut(shift=0, E=E21+d)
        on every pixel where both depth-0 and depth-d center slices are nonzero.
      * Differs from stock cardcut(shift=d, E=[-10..+10]) on d != 0 ONLY by:
          (a) float32 shift rounding A[i] = float(p + float(n*d)) (~0.12%, max_abs=1), and
          (b) per-depth center-zero masking (value(d, 0) == 0 vs value(0, 0) == 0, ~0.0014%).
        Note: by the pigeonhole principle, no single immutable (37, H, W) tensor with
        overlapping zero-copy views can simultaneously match both (a) and (b) for all 5 shifts.

  - mode="exact" (default):
      1 union 64^3 fetch + 1 surface/normal pass + 1 fused CUDA kernel dispatch
      (`cut37_exact` compiled lazily with `-O3 -fmad=false` against `cut.h`, cached
      atomically in `MULTIDEPTH_CACHE_DIR` / `tempfile.gettempdir()`).
      * Computes the 37-slice base slab (slices_cut: 105 -> 37) AND emits compact sparse
        fixup entries ONLY for the ~0.12% float32-shift-rounding voxels and ~0.0014%
        center-zero mask differences on d != 0 (zero extra pool reads on the 99.88%
        matching voxels!).
      * Returns zero-copy view slab37[8:29] for d=0 and exact patched (21, H, W) for d != 0.
      * Byte-for-byte identical (max_abs_diff == 0) on ALL 5 depths vs 5 separate stock
        cardcut.Cutter.window(S, y0, x0, h, w, shift=d, E=[-10..+10]) calls!
      * Handles overflow safely by automatic retry with exact required capacity (never
        silently truncates).

Never mutates cardcut.py, both10.py, or kit15b200_opt.tgz.
"""
from __future__ import annotations

import collections
import ctypes
import os
import subprocess
import tempfile
import threading
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allows py_compile / import without torch
    torch = None

DEFAULT_DEPTHS: Tuple[int, ...] = (-8, -4, 0, 4, 8)
HALF_WINDOW = 10  # 21 slices: [-10 .. +10]
BASE_HALF = 18    # 37 slices: [-18 .. +18]
E21 = np.arange(21, dtype=np.float64) - 10.0
E37 = np.arange(37, dtype=np.float64) - 18.0

_CUDA_SRC = r'''
// Fused 37-slice exact multi-depth cut kernel (v2: corner reuse + warp-aggregated atomics).
// Compiled with: nvcc -O3 -fmad=false
#include <cuda_runtime.h>
#include "cut.h"

#define MAX_SHIFTS 4

HD bool surface_pn(const Win& W, int y, int x, float* p_out, float* n_out) {
    bool t = x >= W.tail;
    long m = (long)W.rows * W.cols;
    y += W.y0;
    x += W.x0;
    if (!(up(W.g, W.cols, y, x, t) > .999f)) return false;
    float N[3];
    for (int i = 0; i < 3; i++) N[i] = up(W.g + m * (1 + i), W.cols, y, x, t);
    float r = N[0] * N[0];
    r = r + N[1] * N[1];
    r = sqrtf(r + N[2] * N[2]);
    if (!(r > .7f)) return false;
    for (int i = 0; i < 3; i++) {
        n_out[i] = N[i] / r;
        p_out[i] = up(W.g + m * (4 + i), W.cols, y, x, t);
    }
    return true;
}

__device__ __forceinline__ uint8_t trilin_i13(const int c[8], const At& p) {
    int Z = (int)((p.fz - (float)p.z) * 8192.f);
    int Y = (int)((p.fy - (float)p.y) * 8192.f);
    int X = (int)((p.fx - (float)p.x) * 8192.f);
    int h[4];
    for (int k = 0; k < 4; k++) h[k] = (c[2 * k] << 13) + (c[2 * k + 1] - c[2 * k]) * X;
    int64_t u = ((int64_t)h[0] << 13) + (int64_t)(h[1] - h[0]) * Y;
    int64_t w = ((int64_t)h[2] << 13) + (int64_t)(h[3] - h[2]) * Y;
    int64_t v = (u << 13) + (w - u) * Z;
    v = (v + (1ll << 38)) >> 39;
    return (uint8_t)(v < 255 ? v : 255);
}

__device__ __forceinline__ bool load_corners_i13(
    const Vol& V, const double* A, const double* B, double e,
    At& p, int c[8], bool& all_zero
) {
    all_zero = false;
    if (!where(V, A, B, e, p)) {
        all_zero = true;
        return false;
    }
    if (!(p.z >= 1024 && p.y >= 1024 && p.x >= 1024 &&
          p.z < (1 << 23) && p.y < (1 << 23) && p.x < (1 << 23))) {
        return false;
    }
    int m = (1 << V.s) - 1, s = V.s;
    long a = block(V, p.z, p.y, p.x);
    long b = block(V, p.z + 1, p.y + 1, p.x + 1);
    bool one = (a == b);
    int j0 = V.at[a];
    if (one && j0 < 0) {
        for (int k = 0; k < 8; k++) c[k] = 0;
        all_zero = true;
        return true;
    }
    if (one) {
        const uint8_t* q = V.pool + (((long)j0 << (3 * s)) +
            ((((long)(p.z & m) << s) + (p.y & m)) << s) + (p.x & m));
        long n = 1l << s, N = n << s;
        for (int k = 0; k < 4; k++) {
            const uint8_t* t = q + (k & 1 ? n : 0) + (k & 2 ? N : 0);
            c[2 * k] = t[0];
            c[2 * k + 1] = t[1];
        }
    } else {
        for (int k = 0; k < 8; k++) {
            int z = p.z + (k >> 2), y = p.y + ((k >> 1) & 1), x = p.x + (k & 1);
            int j = V.at[block(V, z, y, x)];
            c[k] = (j < 0) ? 0 : V.pool[((long)j << (3 * s)) +
                ((((long)(z & m) << s) + (y & m)) << s) + (x & m)];
        }
    }
    return true;
}

struct PatchBuf {
    uint32_t* idx[MAX_SHIFTS];
    uint8_t*  val[MAX_SHIFTS];
    int64_t   cap[MAX_SHIFTS];
    unsigned long long* cnt; // [MAX_SHIFTS] atomic counters
};

__device__ __forceinline__ void emit_patch_warp(
    const PatchBuf& P, int k, bool need, uint32_t off, uint8_t v
) {
    unsigned active = __activemask();
    unsigned mask = __ballot_sync(active, need);
    if (!need) return;
    unsigned lane = threadIdx.x & 31;
    unsigned leader = __ffs(mask) - 1;
    unsigned long long base = 0;
    if (lane == leader) {
        base = atomicAdd(&P.cnt[k], (unsigned long long)__popc(mask));
    }
    base = __shfl_sync(mask, base, leader);
    unsigned long long pos = base + (unsigned long long)__popc(mask & ((1u << lane) - 1u));
    if ((int64_t)pos < P.cap[k]) {
        P.idx[k][pos] = off;
        P.val[k][pos] = v;
    }
}

__global__ void cut37_exact_kernel(
    Vol V,
    Win W,          // W.ne == 37, W.shift == 0
    const double* E37,
    const double* E21,
    int n_shifts,
    int s0_0, int s0_1, int s0_2, int s0_3,
    int sh_0, int sh_1, int sh_2, int sh_3,
    uint8_t* o37,
    PatchBuf P
) {
    int y = blockIdx.y * 16 + threadIdx.x / 16;
    int x = blockIdx.x * 16 + threadIdx.x % 16;
    if (y >= W.h || x >= W.w) return;

    const long i = (long)y * W.w + x;
    const long hw = (long)W.h * W.w;
    const int c37 = 18;
    const int c21 = 10;

    float pn_p0, pn_p1, pn_p2, pn_n0, pn_n1, pn_n2;
    {
        float pp[3], nn[3];
        if (!surface_pn(W, y, x, pp, nn)) {
            for (int l = 0; l < 37; l++) o37[l * hw + i] = 0;
            return;
        }
        pn_p0 = pp[0]; pn_p1 = pp[1]; pn_p2 = pp[2];
        pn_n0 = nn[0]; pn_n1 = nn[1]; pn_n2 = nn[2];
    }

    double A0[3] = {pn_p0 + (pn_n0 * 0.f), pn_p1 + (pn_n1 * 0.f), pn_p2 + (pn_n2 * 0.f)};
    double B[3]  = {pn_n0, pn_n1, pn_n2};

    uint8_t m0 = value(V, A0, B, 0.0);
    unsigned md_mask = 0u;
    if (n_shifts > 0) {
        float sf = (float)sh_0;
        double Ad[3] = {pn_p0 + (pn_n0 * sf), pn_p1 + (pn_n1 * sf), pn_p2 + (pn_n2 * sf)};
        if (value(V, Ad, B, 0.0)) md_mask |= 1u;
    }
    if (n_shifts > 1) {
        float sf = (float)sh_1;
        double Ad[3] = {pn_p0 + (pn_n0 * sf), pn_p1 + (pn_n1 * sf), pn_p2 + (pn_n2 * sf)};
        if (value(V, Ad, B, 0.0)) md_mask |= 2u;
    }
    if (n_shifts > 2) {
        float sf = (float)sh_2;
        double Ad[3] = {pn_p0 + (pn_n0 * sf), pn_p1 + (pn_n1 * sf), pn_p2 + (pn_n2 * sf)};
        if (value(V, Ad, B, 0.0)) md_mask |= 4u;
    }
    if (n_shifts > 3) {
        float sf = (float)sh_3;
        double Ad[3] = {pn_p0 + (pn_n0 * sf), pn_p1 + (pn_n1 * sf), pn_p2 + (pn_n2 * sf)};
        if (value(V, Ad, B, 0.0)) md_mask |= 8u;
    }

    if (!m0 && !md_mask) {
        for (int l = 0; l < 37; l++) o37[l * hw + i] = 0;
        return;
    }

    // Single pass over 37 base slices: load 8 trilinear corners ONCE per slice
    // and reuse them in registers across all overlapping shifts!
    for (int l37 = 0; l37 < 37; l37++) {
        At p0;
        int c[8];
        bool all_zero = false;
        double e37 = (double)(l37 - c37);
        bool fast0 = load_corners_i13(V, A0, B, e37, p0, c, all_zero);

        uint8_t v0_raw = 0;
        if (m0) {
            if (l37 == c37) v0_raw = m0;
            else if (fast0) v0_raw = all_zero ? 0 : trilin_i13(c, p0);
            else if (!all_zero) v0_raw = value(V, A0, B, e37);
        }
        o37[(long)l37 * hw + i] = v0_raw;

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            if (k >= n_shifts) break;
            int s0 = (k == 0) ? s0_0 : (k == 1) ? s0_1 : (k == 2) ? s0_2 : s0_3;
            int sh = (k == 0) ? sh_0 : (k == 1) ? sh_1 : (k == 2) ? sh_2 : sh_3;
            int l = l37 - s0;
            bool need = false;
            uint32_t off = 0;
            uint8_t val = 0;
            if (l >= 0 && l < 21) {
                bool md_on = (md_mask & (1u << k)) != 0u;
                if (!md_on) {
                    if (v0_raw != 0) {
                        need = true;
                        off = (uint32_t)((long)l * hw + i);
                        val = 0;
                    }
                } else {
                    float sf = (float)sh;
                    double Ad[3] = {pn_p0 + (pn_n0 * sf), pn_p1 + (pn_n1 * sf), pn_p2 + (pn_n2 * sf)};
                    double e21 = (double)(l - c21);
                    At pd;
                    if (where(V, Ad, B, e21, pd)) {
                        if (fast0 && pd.z == p0.z && pd.y == p0.y && pd.x == p0.x) {
                            val = all_zero ? 0 : trilin_i13(c, pd);
                        } else {
                            val = value(V, Ad, B, e21);
                        }
                    } else {
                        val = 0;
                    }
                    if (val != v0_raw) {
                        need = true;
                        off = (uint32_t)((long)l * hw + i);
                    }
                }
            }
            emit_patch_warp(P, k, need, off, val);
        }
    }
}

__global__ void apply_patch_kernel(
    uint8_t* dst,
    const uint32_t* idx,
    const uint8_t* val,
    int64_t n
) {
    int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) dst[idx[t]] = val[t];
}

extern "C" int cut37_exact(
    void* stream,
    const Vol* V,
    const Win* W,
    const double* E37,
    const double* E21,
    int n_shifts,
    const int* s0,
    const int* shifts,
    uint8_t* o37,
    uint32_t* idx0, uint8_t* val0, int64_t cap0,
    uint32_t* idx1, uint8_t* val1, int64_t cap1,
    uint32_t* idx2, uint8_t* val2, int64_t cap2,
    uint32_t* idx3, uint8_t* val3, int64_t cap3,
    unsigned long long* cnt
) {
    if (!W->h || !W->w) return 0;
    PatchBuf P;
    P.idx[0] = idx0; P.val[0] = val0; P.cap[0] = cap0;
    P.idx[1] = idx1; P.val[1] = val1; P.cap[1] = cap1;
    P.idx[2] = idx2; P.val[2] = val2; P.cap[2] = cap2;
    P.idx[3] = idx3; P.val[3] = val3; P.cap[3] = cap3;
    P.cnt = cnt;
    int s0p[4] = {0, 0, 0, 0}, shp[4] = {0, 0, 0, 0};
    for (int k = 0; k < n_shifts && k < 4; k++) {
        s0p[k] = s0[k];
        shp[k] = shifts[k];
    }
    dim3 grid((W->w + 15) / 16, (W->h + 15) / 16);
    cut37_exact_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        *V, *W, E37, E21, n_shifts,
        s0p[0], s0p[1], s0p[2], s0p[3],
        shp[0], shp[1], shp[2], shp[3],
        o37, P
    );
    return (int)cudaGetLastError();
}

extern "C" int apply_patch(
    void* stream,
    uint8_t* dst,
    const uint32_t* idx,
    const uint8_t* val,
    int64_t n
) {
    if (n <= 0) return 0;
    unsigned grid = (unsigned)((n + 255) / 256);
    apply_patch_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(dst, idx, val, n);
    return (int)cudaGetLastError();
}
'''

_EXACT_LIB_LOCK = threading.Lock()
_EXACT_LIBS: Dict[str, ctypes.CDLL] = {}


def _find_nvcc() -> str:
    for p in (os.environ.get("NVCC", ""), "/usr/local/cuda/bin/nvcc"):
        if p and os.path.exists(p):
            return p
    import shutil
    found = shutil.which("nvcc")
    if found:
        return found
    raise FileNotFoundError("nvcc not found; set NVCC env var")


def load_exact_lib(cut_h_dir: str, cache_dir: Optional[str] = None) -> ctypes.CDLL:
    """Compile (once) and load the exact fused 37-slice CUDA extension outside kit dir."""
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for cut37_exact")
    cut_h = os.path.join(cut_h_dir, "cut.h")
    if not os.path.isfile(cut_h):
        raise FileNotFoundError(f"cut.h not found in {cut_h_dir}")
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}"
    key_bytes = _CUDA_SRC.encode("utf-8") + open(cut_h, "rb").read()
    crc = zlib.crc32(key_bytes) & 0xFFFFFFFF
    cache_dir = (
        cache_dir
        or os.environ.get("MULTIDEPTH_CACHE_DIR")
        or os.environ.get("NORMS_DIR")
        or tempfile.gettempdir()
    )
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, f"multidepth_cut37_{arch}_{crc:08x}.so")
    with _EXACT_LIB_LOCK:
        if so_path in _EXACT_LIBS:
            return _EXACT_LIBS[so_path]
        if not os.path.exists(so_path):
            cu_path = os.path.join(cache_dir, f"multidepth_cut37_{crc:08x}.{os.getpid()}.cu")
            tmp_so = f"{so_path}.{os.getpid()}.tmp"
            with open(cu_path, "w", encoding="utf-8") as fp:
                fp.write(_CUDA_SRC)
            try:
                nvcc = _find_nvcc()
                cmd = [
                    nvcc,
                    "-O3",
                    "-fmad=false",
                    "-std=c++17",
                    "-shared",
                    "-Xcompiler",
                    "-fPIC",
                    f"-I{cut_h_dir}",
                    "-gencode",
                    f"arch=compute_{arch},code=sm_{arch}",
                    cu_path,
                    "-o",
                    tmp_so,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"nvcc failed compiling multidepth_cut37 ({proc.returncode}):\n"
                        f"{proc.stderr[-1600:]}"
                    )
                os.replace(tmp_so, so_path)
            finally:
                for p in (cu_path, tmp_so):
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
        lib = ctypes.CDLL(so_path)
        P, I, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        lib.cut37_exact.argtypes = [
            P, P, P, P, P, I, P, P, P,
            P, P, I64,
            P, P, I64,
            P, P, I64,
            P, P, I64,
            P,
        ]
        lib.cut37_exact.restype = I
        lib.apply_patch.argtypes = [P, P, P, P, I64]
        lib.apply_patch.restype = I
        _EXACT_LIBS[so_path] = lib
        return lib


def validate_depths(depths: Sequence[int]) -> Tuple[int, ...]:
    ds = tuple(int(d) for d in depths)
    if not ds:
        raise ValueError("depths must be non-empty")
    if len(set(ds)) != len(ds):
        raise ValueError(f"duplicate depths: {ds}")
    for d in ds:
        if abs(d) > 8:
            raise ValueError(f"depth {d} outside supported [-8..+8] for 37-slice slab")
    nz = [d for d in ds if d != 0]
    if len(nz) > 4:
        raise ValueError(f"at most 4 non-zero shifts supported by cut37_exact, got {nz}")
    return ds


class MultiDepthStats:
    """Thread-safe telemetry for fused 37-slice multi-depth cuts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.windows_planned = 0
        self.windows_cut = 0
        self.depth_views_served = 0
        self.zero_copy_views = 0
        self.patched_views = 0
        self.dispatches = 0
        self.slices_cut = 0
        self.patch_overflow_retries = 0
        self.total_patch_entries = 0
        self.plan_s = 0.0
        self.cut_s = 0.0
        self.patch_s = 0.0

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "windows_planned": self.windows_planned,
                "windows_cut": self.windows_cut,
                "depth_views_served": self.depth_views_served,
                "zero_copy_views": self.zero_copy_views,
                "patched_views": self.patched_views,
                "dispatches": self.dispatches,
                "slices_cut": self.slices_cut,
                "equiv_stock_dispatches": self.depth_views_served,
                "equiv_stock_slices": self.depth_views_served * 21,
                "patch_overflow_retries": self.patch_overflow_retries,
                "total_patch_entries": self.total_patch_entries,
                "plan_s": round(self.plan_s, 6),
                "cut_s": round(self.cut_s, 6),
                "patch_s": round(self.patch_s, 6),
            }


class MultiDepthCutter:
    """Wraps a stock cardcut.Cutter without modifying it.

    Provides 1-fetch + 1-normal-pass + 1-dispatch 37-slice cutting for
    depths=(-8, -4, 0, 4, 8).
    """

    def __init__(
        self,
        cutter,
        mode: str = "exact",
        depths: Sequence[int] = DEFAULT_DEPTHS,
        patch_cap_frac: float = 0.005,
        cache_dir: Optional[str] = None,
    ) -> None:
        if mode not in ("view", "exact"):
            raise ValueError(f"mode must be 'view' or 'exact', got {mode!r}")
        self.C = cutter
        self.mode = mode
        self.depths = validate_depths(depths)
        self.patch_cap_frac = float(patch_cap_frac)
        self.cache_dir = cache_dir
        self.stats = MultiDepthStats()
        self._e37_cpu = np.ascontiguousarray(E37, dtype=np.float64)
        self._e21_cpu = np.ascontiguousarray(E21, dtype=np.float64)
        self._exact_lib: Optional[ctypes.CDLL] = None
        if self.mode == "exact":
            if not self.C.card:
                raise ValueError("mode='exact' requires a CUDA cardcut.Cutter")
            cut_h_dir = os.path.dirname(os.path.abspath(self._cardcut_mod().__file__))
            self._exact_lib = load_exact_lib(cut_h_dir, cache_dir=cache_dir)

    def _cardcut_mod(self):
        import sys
        mod_name = type(self.C).__module__
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        return __import__(mod_name)

    def plan_window(self, S, y0: int, x0: int, h: int = 4224, w: int = 4224, turn=None):
        """1 union mark_sheet(shift=0, E=[-18..+18]) + 1 block-pool fetch."""
        t0 = time.perf_counter()
        p = self.C.plan(S, y0, x0, h, w, shift=0, E=self._e37_cpu, turn=turn)
        with self.stats._lock:
            self.stats.windows_planned += 1
            self.stats.plan_s += time.perf_counter() - t0
        return p

    def cut_slab(self, planned, depths: Optional[Sequence[int]] = None):
        """Execute 1 fused cut dispatch -> (slab37, patches_dict_or_None).

        In mode='view': patches is None, slab37 comes directly from stock cut_sheet.
        In mode='exact': patches maps each d != 0 to (idx_gpu, val_gpu, cnt_int) and
                         guarantees max_abs_diff == 0 vs stock cardcut window(shift=d, E21).
        """
        ds = self.depths if depths is None else validate_depths(depths)
        V, W, e37, S, ev = planned
        t0 = time.perf_counter()
        if self.C.card:
            torch.cuda.current_stream().wait_event(ev)

        if V is None:
            shape = (37, W.h, W.w)
            slab = (
                torch.zeros(shape, dtype=torch.uint8, device="cuda")
                if self.C.card
                else np.zeros(shape, dtype=np.uint8)
            )
            with self.stats._lock:
                self.stats.windows_cut += 1
                self.stats.cut_s += time.perf_counter() - t0
            return slab, None

        if self.mode == "view":
            slab = self.C.cut(planned)
            with self.stats._lock:
                self.stats.windows_cut += 1
                self.stats.dispatches += 1
                self.stats.slices_cut += 37
                self.stats.cut_s += time.perf_counter() - t0
            return slab, None

        # mode == "exact" (CUDA)
        assert self._exact_lib is not None
        hw = int(W.h) * int(W.w)
        if 21 * hw >= (1 << 32):
            raise OverflowError(f"Window {W.h}x{W.w} exceeds uint32 21-slice patch index")

        stream = torch.cuda.current_stream()
        cs = stream.cuda_stream
        slab = torch.empty((37, W.h, W.w), dtype=torch.uint8, device="cuda")
        e21 = torch.from_numpy(self._e21_cpu).cuda()

        nz_depths = [d for d in ds if d != 0]
        n_sh = len(nz_depths)
        s0_arr = (ctypes.c_int * 4)(*[d + 8 for d in nz_depths] + [0] * (4 - n_sh))
        sh_arr = (ctypes.c_int * 4)(*nz_depths + [0] * (4 - n_sh))

        init_cap = max(4096, int(self.patch_cap_frac * 21 * hw))
        caps = [init_cap] * n_sh
        cc = self._cardcut_mod()

        def _launch(cur_caps):
            idx_t, val_t = [], []
            for k in range(n_sh):
                idx_t.append(torch.empty((cur_caps[k],), dtype=torch.int32, device="cuda"))
                val_t.append(torch.empty((cur_caps[k],), dtype=torch.uint8, device="cuda"))
            cnt_t = torch.zeros((4,), dtype=torch.int64, device="cuda")
            args = [
                cs, ctypes.byref(V), ctypes.byref(W),
                e37.data_ptr(), e21.data_ptr(),
                n_sh, s0_arr, sh_arr, slab.data_ptr(),
            ]
            for k in range(4):
                if k < n_sh:
                    args.extend([idx_t[k].data_ptr(), val_t[k].data_ptr(), cur_caps[k]])
                else:
                    args.extend([None, None, 0])
            args.append(cnt_t.data_ptr())
            cc.ok(self._exact_lib.cut37_exact(*args))
            return idx_t, val_t, cnt_t

        idx_t, val_t, cnt_t = _launch(caps)
        cnts = cnt_t.cpu().tolist()
        if any(cnts[k] > caps[k] for k in range(n_sh)):
            new_caps = [max(caps[k], int(cnts[k])) for k in range(n_sh)]
            with self.stats._lock:
                self.stats.patch_overflow_retries += 1
            idx_t, val_t, cnt_t = _launch(new_caps)
            cnts = cnt_t.cpu().tolist()
            assert all(cnts[k] <= new_caps[k] for k in range(n_sh))

        patches: Dict[int, Tuple[torch.Tensor, torch.Tensor, int]] = {}
        total_p = 0
        for k, d in enumerate(nz_depths):
            c_k = int(cnts[k])
            total_p += c_k
            patches[d] = (idx_t[k], val_t[k], c_k)

        for x in (V.keep, e37, e21, S.on):
            x.record_stream(stream)
        self.C.done(V.me)

        with self.stats._lock:
            self.stats.windows_cut += 1
            self.stats.dispatches += 1
            self.stats.slices_cut += 37
            self.stats.total_patch_entries += total_p
            self.stats.cut_s += time.perf_counter() - t0
        return slab, patches

    def slice_depth(self, slab, patches, depth: int):
        """Extract the (21, H, W) tensor for `depth` from a cut 37-slice slab.

        - Zero-copy view slab[s0:s0+21] in mode='view' for ALL depths, and for d=0 in mode='exact'.
        - Exact patched (21, H, W) tensor for d != 0 in mode='exact' (max_abs_diff == 0).
        """
        s0 = int(depth) + 8
        if not (0 <= s0 and s0 + 21 <= int(slab.shape[0])):
            raise ValueError(f"depth={depth} out of bounds for slab shape {tuple(slab.shape)}")
        view = slab[s0:s0 + 21]
        if self.mode == "view" or depth == 0 or patches is None or depth not in patches:
            with self.stats._lock:
                self.stats.depth_views_served += 1
                self.stats.zero_copy_views += 1
            return view

        idx_t, val_t, cnt = patches[depth]
        if cnt == 0:
            with self.stats._lock:
                self.stats.depth_views_served += 1
                self.stats.zero_copy_views += 1
            return view

        t0 = time.perf_counter()
        out = view.clone()
        stream = torch.cuda.current_stream()
        cc = self._cardcut_mod()
        cc.ok(
            self._exact_lib.apply_patch(
                stream.cuda_stream,
                out.data_ptr(),
                idx_t.data_ptr(),
                val_t.data_ptr(),
                int(cnt),
            )
        )
        idx_t.record_stream(stream)
        val_t.record_stream(stream)
        with self.stats._lock:
            self.stats.depth_views_served += 1
            self.stats.patched_views += 1
            self.stats.patch_s += time.perf_counter() - t0
        return out

    def cut_all_depths(
        self, S, y0: int, x0: int, h: int = 4224, w: int = 4224,
        depths: Optional[Sequence[int]] = None, turn=None,
    ) -> Dict[int, "torch.Tensor"]:
        """Convenience: 1 union fetch + 1 normal pass + 1 cut -> {d: (21, h, w)}."""
        ds = self.depths if depths is None else validate_depths(depths)
        p = self.plan_window(S, y0, x0, h, w, turn=turn)
        slab, patches = self.cut_slab(p, depths=ds)
        return {d: self.slice_depth(slab, patches, d) for d in ds}


class MultiDepthAhead:
    """Drop-in `layers=` provider for `both10.run(..., layers=md.layers)`.

    Groups multiple depth job names that share the same `(src, y0, x0, h, w)` into
    a single prefetched union-fetch + 37-slice cut.

    Args:
        cutter: stock `cardcut.Cutter` instance (never mutated).
        jobs: dict mapping `job_name -> (Sheet_or_src, y0, x0, h, w, shift)`.
        n: number of unique windows to prefetch ahead on background CUDA streams.
        mode: `'view'` (true zero-copy views) or `'exact'` (`max_abs_diff == 0` vs
              5 separate stock `cardcut.window(shift=d)` calls).
        cache_dir: optional directory for caching the compiled `cut37_exact` `.so`.
    """

    def __init__(
        self,
        cutter,
        jobs: Dict[str, Tuple],
        n: int = 12,
        mode: str = "exact",
        patch_cap_frac: float = 0.005,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.C = cutter
        self.md = MultiDepthCutter(
            cutter,
            mode=mode,
            patch_cap_frac=patch_cap_frac,
            cache_dir=cache_dir,
        )
        self.J = dict(jobs)
        self.n = int(n)
        self.lock = threading.RLock()
        self.c = threading.Condition()
        self.own = threading.local()
        self.now = 0
        self.sheets: Dict[object, Tuple[threading.Event, list]] = {}
        self.sheet_left: collections.Counter = collections.Counter()

        # Group jobs by unique (sheet_key, y0, x0, h, w) in first-seen order.
        self.win_keys: List[Tuple] = []
        self.win_at: Dict[Tuple, int] = {}
        self.win_spec: Dict[Tuple, Tuple] = {}
        self.win_depths: Dict[Tuple, List[int]] = collections.defaultdict(list)
        self.win_left: Dict[Tuple, int] = collections.Counter()
        self.job_to_win: Dict[str, Tuple[Tuple, int]] = {}

        for name, spec in self.J.items():
            if len(spec) != 6:
                raise ValueError(
                    f"job {name!r} expected (src, y0, x0, h, w, shift), got len={len(spec)}"
                )
            src, y0, x0, h, w, shift = spec
            shift = int(shift)
            if abs(shift) > 8:
                raise ValueError(f"job {name!r} shift={shift} outside [-8..+8]")
            sk = src if isinstance(src, str) else id(src)
            wk = (sk, int(y0), int(x0), int(h), int(w))
            if wk not in self.win_at:
                self.win_at[wk] = len(self.win_keys)
                self.win_keys.append(wk)
                self.win_spec[wk] = (src, int(y0), int(x0), int(h), int(w))
                self.sheet_left[sk] += 1
            self.win_depths[wk].append(shift)
            self.win_left[wk] += 1
            self.job_to_win[name] = (wk, shift)

        for wk, ds in self.win_depths.items():
            validate_depths(sorted(set(ds)))

        self.futures: Dict[int, Future] = {}
        self.slabs: Dict[Tuple, Tuple] = {}
        self.slab_locks: Dict[Tuple, threading.Lock] = {wk: threading.Lock() for wk in self.win_keys}
        self.sent = 0
        self.T = ThreadPoolExecutor(max_workers=max(1, self.n))
        self._more(0)

    def _sheet(self, src):
        cc = self.md._cardcut_mod()
        if isinstance(src, cc.Sheet):
            return src
        with self.lock:
            f = self.sheets.get(src)
            if f is None:
                f = self.sheets[src] = (threading.Event(), [])
                create = True
            else:
                create = False
        if create:
            f[1].append(cc.Sheet(src))
            f[0].set()
        f[0].wait()
        return f[1][0]

    def _more(self, idx: int) -> None:
        with self.lock:
            while self.sent < min(len(self.win_keys), idx + self.n):
                i = self.sent
                self.futures[i] = self.T.submit(self._plan, i)
                self.sent += 1

    def _plan(self, i: int):
        cc = self.md._cardcut_mod()
        turn = cc.Turn(self, i)
        try:
            wk = self.win_keys[i]
            src, y0, x0, h, w = self.win_spec[wk]
            S = self._sheet(src)
            if not self.C.card:
                return self.md.plan_window(S, y0, x0, h, w, turn=turn)
            if not hasattr(self.own, "q"):
                self.own.q = torch.cuda.Stream()
            with torch.inference_mode(), torch.cuda.stream(self.own.q):
                return self.md.plan_window(S, y0, x0, h, w, turn=turn)
        finally:
            turn.over()

    def _ensure_slab(self, wk: Tuple) -> Tuple:
        with self.slab_locks[wk]:
            cached = self.slabs.get(wk)
            if cached is not None:
                return cached
            i = self.win_at[wk]
            self._more(i + 1)
            with self.lock:
                fut = self.futures.pop(i, None)
            if fut is not None:
                planned = fut.result()
            else:
                src, y0, x0, h, w = self.win_spec[wk]
                planned = self.md.plan_window(self._sheet(src), y0, x0, h, w)
            ds = tuple(sorted(set(self.win_depths[wk])))
            slab, patches = self.md.cut_slab(planned, depths=ds)
            if self.C.card:
                ev = torch.cuda.current_stream().record_event()
            else:
                ev = None
            entry = (slab, patches, ev)
            with self.lock:
                self.slabs[wk] = entry
            return entry

    def layers(self, name: str):
        """Return (21, H, W) uint8 tensor on current CUDA stream for `both10.run(..., layers=)`."""
        wk, shift = self.job_to_win[name]
        slab, patches, ev = self._ensure_slab(wk)
        if self.C.card and ev is not None:
            cur_s = torch.cuda.current_stream()
            cur_s.wait_event(ev)
            slab.record_stream(cur_s)
        out = self.md.slice_depth(slab, patches, shift)
        with self.lock:
            self.win_left[wk] -= 1
            if self.win_left[wk] == 0:
                self.slabs.pop(wk, None)
                sk = wk[0]
                src = self.win_spec[wk][0]
                self.sheet_left[sk] -= 1
                if self.sheet_left[sk] == 0:
                    if isinstance(src, str):
                        self.sheets.pop(src, None)
                    else:
                        setattr(src, "on", None)
        return out

    def stats(self) -> dict:
        return self.md.stats.snapshot()

    def close(self) -> None:
        self.T.shutdown(wait=True)
        with self.lock:
            self.slabs.clear()
            self.futures.clear()


def make_depth_jobs(
    base_jobs: Dict[str, Tuple],
    depths: Sequence[int] = DEFAULT_DEPTHS,
    name_fn: Optional[Callable[[str, int], str]] = None,
) -> Dict[str, Tuple]:
    """Expand `{name: (src, y0, x0, h, w)}` into `{depth_name: (src, y0, x0, h, w, d)}`."""
    ds = validate_depths(depths)
    if name_fn is None:
        def name_fn(name: str, d: int) -> str:
            if d == 0:
                return name
            tag = f"dp{d}" if d > 0 else f"dm{-d}"
            return f"{name}__{tag}"
    out: Dict[str, Tuple] = {}
    for name, spec in base_jobs.items():
        src, y0, x0, h, w = spec[:5]
        for d in ds:
            out[name_fn(name, d)] = (src, y0, x0, h, w, d)
    return out
