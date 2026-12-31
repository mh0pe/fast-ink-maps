#!/usr/bin/env python3
"""Non-mutating runtime tuner and launcher for ten.py / both10.py on sm_120 (RTX PRO 6000 Blackwell).

Why this exists:
  ten.py gates its custom tcgen05 (sm_100a/sm_103a) fused kernels strictly to
  compute capability (10, 0) / (10, 3) (B200/B300). On RTX PRO 6000 Blackwell
  (sm_120, 188 SMs, 96 GB GDDR7), ten.py falls back to generic ten.cu plus
  PyTorch F.conv3d/F.conv2d with hardcoded batch sizes (nb5=16, nb3=32, ns=2)
  and default Ten.CFG.

This module NEVER mutates ten.py, both10.py, or kit15b200_opt.tgz on disk.
On sm_100/sm_103 (B200/B300), preset='auto' is a strict no-op preserving the
custom tcgen05 path untouched.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


DEFAULT_KIT_PATHS = [
    p for p in (
        os.environ.get("FAST_INK_MAPS_KIT_DIR", ""),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ten", "run"),
    ) if p
]
DEFAULT_W5 = os.environ.get("READER5", "")
DEFAULT_W3 = os.environ.get("READER3", "")
DEFAULT_NORMS_DIR = os.environ.get("NORMS_DIR", "")
TILE = 384


@dataclass(frozen=True)
class Sm120Preset:
    name: str
    cudnn_benchmark: bool = False
    cudnn_allow_tf32: Optional[bool] = None
    matmul_allow_tf32: Optional[bool] = None
    channels_last_3d: bool = False
    compile_mode: Optional[str] = None
    compile_scope: str = "none"  # none | full | wide_only | conv
    nb5: int = 16
    nb3: int = 32
    ns: int = 2
    ahead: int = 4
    ten_cfg: Dict[str, Any] = field(default_factory=dict)
    description: str = ""


# Presets are updated from live sm_120 sweep verification; baseline stays exact.
PRESETS: Dict[str, Sm120Preset] = {
    "baseline": Sm120Preset(
        name="baseline",
        cudnn_benchmark=False,
        channels_last_3d=False,
        compile_mode=None,
        nb5=16,
        nb3=32,
        ns=2,
        ahead=4,
        ten_cfg={},
        description="Unmodified sm_120 fallback defaults (cudnn.benchmark=False, nb5=16, nb3=32, ns=2)",
    ),
    "cudnn_bench": Sm120Preset(
        name="cudnn_bench",
        cudnn_benchmark=True,
        channels_last_3d=False,
        compile_mode=None,
        nb5=16,
        nb3=32,
        ns=2,
        ahead=4,
        ten_cfg={},
        description="cudnn.benchmark=True with default batching",
    ),
    "channels_last_3d": Sm120Preset(
        name="channels_last_3d",
        cudnn_benchmark=True,
        channels_last_3d=True,
        compile_mode=None,
        nb5=16,
        nb3=32,
        ns=2,
        ahead=4,
        ten_cfg={},
        description="cudnn.benchmark=True + explicit channels_last_3d/channels_last input & conv guard",
    ),
    "compile": Sm120Preset(
        name="compile",
        cudnn_benchmark=True,
        channels_last_3d=True,
        compile_mode="max-autotune-no-cudagraphs",
        compile_scope="full",
        nb5=16,
        nb3=32,
        ns=2,
        ahead=4,
        ten_cfg={},
        description="torch.compile(mode='max-autotune-no-cudagraphs') full-callable probe",
    ),
    "compile_conv": Sm120Preset(
        name="compile_conv",
        cudnn_benchmark=True,
        channels_last_3d=True,
        compile_mode="max-autotune-no-cudagraphs",
        compile_scope="wide_only",
        nb5=16,
        nb3=32,
        ns=2,
        ahead=4,
        ten_cfg={},
        description="torch.compile on PyTorch-only Ten.wide blocks (no ctypes inside compiled region)",
    ),
    "sm120_exact": Sm120Preset(
        name="sm120_exact",
        cudnn_benchmark=True,
        channels_last_3d=True,
        compile_mode=None,
        nb5=16,
        nb3=32,
        ns=2,
        ahead=4,
        ten_cfg={},
        description="Live-verified bit-exact sm_120 preset (diff=0.0 vs baseline; V5 119.35 t/s 1.009x, V3 784.32 t/s 1.002x)",
    ),
    "sm120_tuned": Sm120Preset(
        name="sm120_tuned",
        cudnn_benchmark=True,
        channels_last_3d=True,
        compile_mode=None,
        nb5=4,
        nb3=8,
        ns=2,
        ahead=4,
        ten_cfg={"f1": "3d", "f2": "3d", "f3": "3d"},
        description="Live-verified fastest sm_120 preset (V5 122.48 t/s 1.025x 5.67GB, V3 830.91 t/s 1.044x 6.69GB, comb 106.75 t/s 1.028x, over_diff=0, max<=2.5e-3)",
    ),
}


def query_gpu_info() -> Dict[str, Any]:
    """Query GPU properties via nvidia-smi without allocating a CUDA context."""
    info: Dict[str, Any] = {
        "available": False,
        "name": None,
        "compute_cap": None,
        "memory_used_mib": 0,
        "memory_free_mib": 0,
        "memory_total_mib": 0,
        "utilization_pct": 0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        if out:
            line = out.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                cc_parts = parts[1].split(".")
                info.update(
                    {
                        "available": True,
                        "name": parts[0],
                        "compute_cap": [int(cc_parts[0]), int(cc_parts[1])],
                        "memory_used_mib": int(parts[2]),
                        "memory_free_mib": int(parts[3]),
                        "memory_total_mib": int(parts[4]),
                        "utilization_pct": int(parts[5]),
                    }
                )
    except Exception as exc:
        info["error"] = str(exc)
    return info


def is_sm120_cap(cc: Optional[Any]) -> bool:
    return bool(cc and tuple(cc[:2]) == (12, 0))


def is_tcgen05_cap(cc: Optional[Any]) -> bool:
    return bool(cc and tuple(cc[:2]) in ((10, 0), (10, 3)))


def resolve_preset(name: str, cc: Optional[Any] = None, overrides: Optional[Dict[str, Any]] = None) -> Optional[Sm120Preset]:
    if name == "auto":
        if is_tcgen05_cap(cc):
            return None  # Leave B200/B300 tcgen05 100a/103a completely untouched.
        if is_sm120_cap(cc):
            base = PRESETS["sm120_tuned"]
        else:
            base = PRESETS["baseline"]
    else:
        if name not in PRESETS:
            raise ValueError(f"Unknown preset {name!r}; expected one of: auto, {', '.join(sorted(PRESETS))}")
        base = PRESETS[name]

    if not overrides:
        return base
    d = asdict(base)
    for k, v in overrides.items():
        if v is not None and k in d:
            d[k] = v
    return Sm120Preset(**d)


def _setup_imports(kit_dir: str, w3: str, norms_dir: str) -> None:
    os.environ.setdefault("READER3", w3)
    os.environ.setdefault("NORMS_DIR", norms_dir)
    os.makedirs(norms_dir, exist_ok=True)
    paths = [kit_dir] + [p for p in DEFAULT_KIT_PATHS if p != kit_dir]
    for p in reversed(paths):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


@contextlib.contextmanager
def apply_runtime_preset(
    preset: Optional[Sm120Preset],
    torch_mod=None,
    ten_mod=None,
    both10_mod=None,
):
    """Apply an Sm120Preset non-mutatingly in-process and restore on exit."""
    if preset is None:
        yield None
        return

    if torch_mod is None:
        import torch as torch_mod  # type: ignore

    F = torch_mod.nn.functional
    saved_bench = torch_mod.backends.cudnn.benchmark
    saved_cudnn_tf32 = torch_mod.backends.cudnn.allow_tf32
    saved_matmul_tf32 = torch_mod.backends.cuda.matmul.allow_tf32
    saved_conv3d = F.conv3d
    saved_conv2d = F.conv2d
    saved_ten_cfg = dict(ten_mod.Ten.CFG) if (ten_mod is not None and hasattr(ten_mod, "Ten")) else None
    saved_ten_wide = ten_mod.Ten.wide if (ten_mod is not None and hasattr(ten_mod, "Ten")) else None
    saved_both_sizes = both10_mod.sizes if (both10_mod is not None and hasattr(both10_mod, "sizes")) else None
    saved_ten_cl = ten_mod.Steps.cl if (ten_mod is not None and hasattr(ten_mod, "Steps")) else None

    try:
        torch_mod.backends.cudnn.benchmark = bool(preset.cudnn_benchmark)
        if preset.cudnn_allow_tf32 is not None:
            torch_mod.backends.cudnn.allow_tf32 = bool(preset.cudnn_allow_tf32)
        if preset.matmul_allow_tf32 is not None:
            torch_mod.backends.cuda.matmul.allow_tf32 = bool(preset.matmul_allow_tf32)

        if preset.channels_last_3d:
            cl3d = torch_mod.channels_last_3d
            cl2d = torch_mod.channels_last

            def _conv3d_cl(inp, weight, *args, **kwargs):
                if inp.is_cuda and inp.ndim == 5 and not inp.is_contiguous(memory_format=cl3d):
                    inp = inp.contiguous(memory_format=cl3d)
                if weight.is_cuda and weight.ndim == 5 and not weight.is_contiguous(memory_format=cl3d):
                    weight = weight.contiguous(memory_format=cl3d)
                return saved_conv3d(inp, weight, *args, **kwargs)

            def _conv2d_cl(inp, weight, *args, **kwargs):
                if inp.is_cuda and inp.ndim == 4 and not inp.is_contiguous(memory_format=cl2d):
                    inp = inp.contiguous(memory_format=cl2d)
                if weight.is_cuda and weight.ndim == 4 and not weight.is_contiguous(memory_format=cl2d):
                    weight = weight.contiguous(memory_format=cl2d)
                return saved_conv2d(inp, weight, *args, **kwargs)

            F.conv3d = _conv3d_cl
            F.conv2d = _conv2d_cl

            if ten_mod is not None and hasattr(ten_mod, "Steps"):
                def _cl_preserve(self, x):
                    mf = cl3d if x.ndim == 5 else cl2d if x.ndim == 4 else torch_mod.contiguous_format
                    return x.to(self.dt).contiguous(memory_format=mf)
                ten_mod.Steps.cl = _cl_preserve

        if ten_mod is not None and preset.ten_cfg:
            merged = dict(saved_ten_cfg or {})
            merged.update(preset.ten_cfg)
            ten_mod.Ten.CFG = merged

        if ten_mod is not None and preset.compile_mode and preset.compile_scope == "wide_only":
            def _wide_compiled_factory():
                def _wide_body(x, dw, db, p1, b1, p2, b2, g, mean_var_fn):
                    y = saved_conv2d(x, dw, None, padding=3, groups=len(dw))
                    y = mean_var_fn(y, db)
                    y = F.gelu(saved_conv2d(y, p1, b1))
                    return x.float() + g * saved_conv2d(y, p2, b2).float()
                return torch_mod.compile(_wide_body, mode=preset.compile_mode)

            compiled_wide = _wide_compiled_factory()

            def _ten_wide(self, x, blocks):
                for dw, db, n, p1, b1, p2, b2, g in blocks:
                    x_cl = self.cl(x)
                    y = compiled_wide(
                        x_cl, dw, db, p1, b1, p2, b2, g,
                        lambda yt, db_: self.bend(yt, n, 0, bias=db_),
                    )
                    x = self.cl(y)
                return x

            ten_mod.Ten.wide = _ten_wide

        if both10_mod is not None:
            nb5, nb3, ns, ahead = int(preset.nb5), int(preset.nb3), int(preset.ns), int(preset.ahead)
            both10_mod.sizes = lambda: (nb5, nb3, ns, ahead)

        yield preset
    finally:
        torch_mod.backends.cudnn.benchmark = saved_bench
        torch_mod.backends.cudnn.allow_tf32 = saved_cudnn_tf32
        torch_mod.backends.cuda.matmul.allow_tf32 = saved_matmul_tf32
        F.conv3d = saved_conv3d
        F.conv2d = saved_conv2d
        if saved_ten_cfg is not None:
            ten_mod.Ten.CFG = saved_ten_cfg
        if saved_ten_wide is not None:
            ten_mod.Ten.wide = saved_ten_wide
        if saved_ten_cl is not None:
            ten_mod.Steps.cl = saved_ten_cl
        if saved_both_sizes is not None:
            both10_mod.sizes = saved_both_sizes


def _diff_stats(ref: "torch.Tensor", cand: "torch.Tensor") -> Dict[str, Any]:
    import torch
    r = ref.detach().float()
    c = cand.detach().float()
    finite_r = torch.isfinite(r)
    finite_c = torch.isfinite(c)
    nonfinite = int((finite_r != finite_c).sum().item())
    both_fin = finite_r & finite_c
    if int(both_fin.sum().item()) == 0:
        return {"max_abs_diff": float("inf"), "mean_abs_diff": float("inf"), "nonfinite_mismatch": nonfinite, "exact": False}
    d = (r[both_fin] - c[both_fin]).abs()
    mx = float(d.max().item())
    mn = float(d.mean().item())
    p99 = float(torch.quantile(d.flatten()[: min(d.numel(), 1_000_000)], 0.99).item()) if d.numel() > 0 else 0.0
    exact = (mx == 0.0 and nonfinite == 0)
    return {
        "max_abs_diff": mx,
        "mean_abs_diff": mn,
        "p99_abs_diff": p99,
        "nonfinite_mismatch": nonfinite,
        "exact": exact,
    }


def _make_inputs(nb: int, depth: int, seed: int = 20261226) -> "torch.Tensor":
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Realistic normalized papyrus/CT tile distribution matching both10 inputs.
    x = torch.randn((nb, 1, depth, TILE, TILE), generator=g, dtype=torch.float32) * 0.85
    # Add low-frequency sheet-like structure so crest/focus nets see realistic variance.
    z = torch.linspace(-1.0, 1.0, depth).view(1, 1, depth, 1, 1)
    x = x + 0.6 * torch.exp(-0.5 * (z / 0.25) ** 2)
    return x.cuda().contiguous()


def _bench_fn(
    fn: Callable,
    x: "torch.Tensor",
    ns: int = 1,
    warmup: int = 2,
    iters: int = 5,
    use_cudagraph: bool = True,
) -> Dict[str, Any]:
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    out_sample = None
    graph_ok = False
    graph_err = None
    try:
        if use_cudagraph:
            lanes = []
            for _ in range(ns):
                q = torch.cuda.Stream()
                xb = x.clone()
                with torch.cuda.stream(q):
                    for _ in range(warmup):
                        out_sample = fn(xb)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=q, capture_error_mode="thread_local"):
                    yb = fn(xb)
                lanes.append((q, xb, g, yb))
            torch.cuda.synchronize()
            graph_ok = True

            # Synchronize all streams before timing wall + events.
            t0 = time.perf_counter()
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for q, _, _, _ in lanes:
                q.wait_event(ev_s)
            for it in range(iters):
                q, _, g, _ = lanes[it % ns]
                with torch.cuda.stream(q):
                    g.replay()
            for q, _, _, _ in lanes:
                e_done = q.record_event()
                torch.cuda.current_stream().wait_event(e_done)
            ev_e.record()
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            gpu_ms = float(ev_s.elapsed_time(ev_e))
            out_sample = lanes[0][3]
            del lanes
        else:
            for _ in range(warmup):
                out_sample = fn(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(iters):
                out_sample = fn(x)
            ev_e.record()
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            gpu_ms = float(ev_s.elapsed_time(ev_e))

        nb = int(x.shape[0])
        ms_per_batch = gpu_ms / iters
        tiles_per_s = (nb * iters) / (gpu_ms / 1000.0)
        peak_gb = float(torch.cuda.max_memory_allocated() / 1e9)
        peak_res_gb = float(torch.cuda.max_memory_reserved() / 1e9)
        return {
            "ok": True,
            "graph_ok": graph_ok,
            "graph_err": graph_err,
            "nb": nb,
            "ns": ns,
            "iters": iters,
            "gpu_ms_total": round(gpu_ms, 3),
            "wall_ms_total": round(wall_ms, 3),
            "ms_per_batch": round(ms_per_batch, 3),
            "tiles_per_s": round(tiles_per_s, 3),
            "peak_alloc_gb": round(peak_gb, 3),
            "peak_reserved_gb": round(peak_res_gb, 3),
            "output": out_sample,
        }
    except Exception as exc:
        return {
            "ok": False,
            "graph_ok": graph_ok,
            "error": f"{type(exc).__name__}: {exc}",
            "nb": int(x.shape[0]),
            "ns": ns,
        }


def _clone_out(out):
    if isinstance(out, tuple):
        return tuple(t.detach().clone() if hasattr(t, "detach") else t for t in out)
    return out.detach().clone()


def run_sweep(args) -> Dict[str, Any]:
    try:
        os.nice(10)
    except OSError:
        pass

    gpu = query_gpu_info()
    if not gpu.get("available"):
        raise RuntimeError(f"No GPU available: {gpu}")
    if gpu["memory_free_mib"] < args.min_free_vram_mb:
        raise RuntimeError(
            f"Insufficient free VRAM: {gpu['memory_free_mib']} MiB < {args.min_free_vram_mb} MiB"
        )

    _setup_imports(args.kit_dir, args.w3, args.norms_dir)
    import torch
    import both10
    import ten
    from reader_v5.network import load_reader

    cc = tuple(torch.cuda.get_device_capability())
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False

    report: Dict[str, Any] = {
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "compute_cap": list(cc),
        "ten_tcgen05_active": False,
        "v5_results": [],
        "v3_results": [],
        "cfg_sweep": [],
        "compile_probe": {},
        "batch_sweep": [],
        "best_preset": None,
    }

    with torch.inference_mode():
        t_load = time.perf_counter()
        m5 = load_reader(args.w5)
        m3 = both10.planar(args.w3)
        n5_base = ten.Ten(m5, half=True)
        n3_base = ten.Planar(m3, half=True)
        report["ten_tcgen05_active"] = bool(ten.L2 is not None)
        report["load_s"] = round(time.perf_counter() - t_load, 2)

        def make_f5(n5):
            def f5(x):
                a, b, o = n5(x)
                return a, b, o
            return f5

        def make_f3(n3):
            def f3(x):
                a, o = n3(x)
                return a, o
            return f3

        # Fixed parity input (16 tiles for V5, 32 tiles for V3 -> compare slice-by-slice for other batch sizes)
        max_b5 = max([b for b, _, _ in _parse_combos(args.combos)] + [16])
        max_b3 = max([b for _, b, _ in _parse_combos(args.combos)] + [32])
        x5_full = _make_inputs(max_b5, 21, seed=101)
        x3_full = _make_inputs(max_b3, 17, seed=202)
        x5_16 = x5_full[:16].contiguous()
        x3_32 = x3_full[:32].contiguous()

        # 1) Baseline (cudnn.benchmark=False, default Ten.CFG, nb5=16, nb3=32, ns=2)
        print("[1/5] Running sm_120 baseline (cudnn.benchmark=False, nb5=16, nb3=32, ns=2)...", flush=True)
        r5_base = _bench_fn(make_f5(n5_base), x5_16, ns=2, warmup=args.warmup, iters=args.iters, use_cudagraph=True)
        assert r5_base["ok"], r5_base
        ref5 = _clone_out(r5_base.pop("output"))
        r5_base["label"] = "baseline"
        r5_base["diff_vs_base"] = {"exact": True, "ink_max": 0.0, "dz_max": 0.0, "over_diff": 0}
        report["v5_results"].append(r5_base)
        print(f"  V5 baseline: {r5_base['ms_per_batch']:.2f} ms/b  {r5_base['tiles_per_s']:.2f} t/s  VRAM={r5_base['peak_reserved_gb']:.2f} GB", flush=True)

        r3_base = _bench_fn(make_f3(n3_base), x3_32, ns=2, warmup=args.warmup, iters=args.iters, use_cudagraph=True)
        assert r3_base["ok"], r3_base
        ref3 = _clone_out(r3_base.pop("output"))
        r3_base["label"] = "baseline"
        r3_base["diff_vs_base"] = {"exact": True, "ink_max": 0.0, "over_diff": 0}
        report["v3_results"].append(r3_base)
        print(f"  V3 baseline: {r3_base['ms_per_batch']:.2f} ms/b  {r3_base['tiles_per_s']:.2f} t/s  VRAM={r3_base['peak_reserved_gb']:.2f} GB", flush=True)

        def eval_v5(label, n5, x, ns=2, use_cg=True, preset=None, compare_n=16):
            with apply_runtime_preset(preset, torch_mod=torch, ten_mod=ten, both10_mod=both10):
                res = _bench_fn(make_f5(n5), x, ns=ns, warmup=args.warmup, iters=args.iters, use_cudagraph=use_cg)
            if res["ok"]:
                out = res.pop("output")
                k = min(compare_n, out[0].shape[0], ref5[0].shape[0])
                d_ink = _diff_stats(ref5[0][:k], out[0][:k])
                d_dz = _diff_stats(ref5[1][:k], out[1][:k])
                ov = int((ref5[2][:k] != out[2][:k]).sum().item())
                res["diff_vs_base"] = {
                    "ink_max": d_ink["max_abs_diff"],
                    "ink_mean": d_ink["mean_abs_diff"],
                    "dz_max": d_dz["max_abs_diff"],
                    "dz_mean": d_dz["mean_abs_diff"],
                    "over_diff": ov,
                    "exact": bool(d_ink["exact"] and d_dz["exact"] and ov == 0),
                }
                res["speedup_vs_base"] = round(res["tiles_per_s"] / r5_base["tiles_per_s"], 4)
            res["label"] = label
            return res

        def eval_v3(label, n3, x, ns=2, use_cg=True, preset=None, compare_n=32):
            with apply_runtime_preset(preset, torch_mod=torch, ten_mod=ten, both10_mod=both10):
                res = _bench_fn(make_f3(n3), x, ns=ns, warmup=args.warmup, iters=args.iters, use_cudagraph=use_cg)
            if res["ok"]:
                out = res.pop("output")
                k = min(compare_n, out[0].shape[0], ref3[0].shape[0])
                d_ink = _diff_stats(ref3[0][:k], out[0][:k])
                ov = int((ref3[1][:k] != out[1][:k]).sum().item())
                res["diff_vs_base"] = {
                    "ink_max": d_ink["max_abs_diff"],
                    "ink_mean": d_ink["mean_abs_diff"],
                    "over_diff": ov,
                    "exact": bool(d_ink["exact"] and ov == 0),
                }
                res["speedup_vs_base"] = round(res["tiles_per_s"] / r3_base["tiles_per_s"], 4)
            res["label"] = label
            return res

        # 2) cudnn.benchmark=True & channels_last_3d
        print("[2/5] Testing cudnn.benchmark=True and channels_last_3d...", flush=True)
        for pname in ("cudnn_bench", "channels_last_3d"):
            pr = PRESETS[pname]
            # Check layout before/after for V5
            x5_in = x5_16.contiguous(memory_format=torch.channels_last_3d) if pr.channels_last_3d else x5_16
            x3_in = x3_32.contiguous(memory_format=torch.channels_last_3d) if pr.channels_last_3d else x3_32
            r5 = eval_v5(pname, n5_base, x5_in, ns=2, preset=pr)
            r3 = eval_v3(pname, n3_base, x3_in, ns=2, preset=pr)
            report["v5_results"].append(r5)
            report["v3_results"].append(r3)
            print(f"  V5 {pname:18s}: {r5.get('tiles_per_s')} t/s ({r5.get('speedup_vs_base')}x) diff={r5.get('diff_vs_base')}", flush=True)
            print(f"  V3 {pname:18s}: {r3.get('tiles_per_s')} t/s ({r3.get('speedup_vs_base')}x) diff={r3.get('diff_vs_base')}", flush=True)

        # Also test TF32 explicitly ONLY as a diagnostic (clearly labeled, not default if diff > 0)
        if args.test_tf32:
            tf32_pr = Sm120Preset(name="tf32_diag", cudnn_benchmark=True, cudnn_allow_tf32=True, matmul_allow_tf32=True)
            r5_tf = eval_v5("tf32_diag", n5_base, x5_16, ns=2, preset=tf32_pr)
            r3_tf = eval_v3("tf32_diag", n3_base, x3_32, ns=2, preset=tf32_pr)
            report["v5_results"].append(r5_tf)
            report["v3_results"].append(r3_tf)
            print(f"  V5 tf32_diag         : {r5_tf.get('tiles_per_s')} t/s ({r5_tf.get('speedup_vs_base')}x) diff={r5_tf.get('diff_vs_base')}", flush=True)
            print(f"  V3 tf32_diag         : {r3_tf.get('tiles_per_s')} t/s ({r3_tf.get('speedup_vs_base')}x) diff={r3_tf.get('diff_vs_base')}", flush=True)

        # 3) torch.compile(mode='max-autotune-no-cudagraphs') probe (honest graph-break reporting)
        if not args.skip_compile:
            print("[3/5] Probing torch.compile(mode='max-autotune-no-cudagraphs')...", flush=True)
            probe: Dict[str, Any] = {}
            for tag, mod, x_in, eval_fn, is_v5 in (
                ("v5_full_eager", n5_base, x5_16, eval_v5, True),
                ("v3_full_eager", n3_base, x3_32, eval_v3, False),
            ):
                try:
                    cfn = torch.compile(mod, mode="max-autotune-no-cudagraphs")
                    with apply_runtime_preset(PRESETS["cudnn_bench"], torch_mod=torch, ten_mod=ten, both10_mod=both10):
                        res_e = _bench_fn(cfn, x_in, ns=1, warmup=1, iters=max(2, args.iters // 2), use_cudagraph=False)
                    if res_e["ok"]:
                        out = res_e.pop("output")
                        if is_v5:
                            res_e["diff_vs_base"] = {
                                "ink_max": _diff_stats(ref5[0], out[0])["max_abs_diff"],
                                "dz_max": _diff_stats(ref5[1], out[1])["max_abs_diff"],
                            }
                            res_e["speedup_vs_base"] = round(res_e["tiles_per_s"] / r5_base["tiles_per_s"], 4)
                        else:
                            res_e["diff_vs_base"] = {
                                "ink_max": _diff_stats(ref3[0], out[0])["max_abs_diff"],
                            }
                            res_e["speedup_vs_base"] = round(res_e["tiles_per_s"] / r3_base["tiles_per_s"], 4)
                    probe[tag] = res_e
                    print(f"  {tag:20s}: ok={res_e['ok']} t/s={res_e.get('tiles_per_s')} sp={res_e.get('speedup_vs_base')} err={res_e.get('error')}", flush=True)
                except Exception as exc:
                    probe[tag] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    print(f"  {tag:20s}: FAILED {type(exc).__name__}: {exc}", flush=True)

            # Check CUDAGraph capture with torch.compile
            try:
                cfn5 = torch.compile(n5_base, mode="max-autotune-no-cudagraphs")
                with apply_runtime_preset(PRESETS["cudnn_bench"], torch_mod=torch, ten_mod=ten, both10_mod=both10):
                    res_cg = _bench_fn(cfn5, x5_16, ns=2, warmup=1, iters=2, use_cudagraph=True)
                res_cg.pop("output", None)
                if res_cg.get("ok"):
                    res_cg["speedup_vs_base"] = round(res_cg["tiles_per_s"] / r5_base["tiles_per_s"], 4)
                probe["v5_full_cudagraph"] = res_cg
                print(f"  v5_full_cudagraph   : ok={res_cg['ok']} graph_ok={res_cg.get('graph_ok')} t/s={res_cg.get('tiles_per_s')} err={res_cg.get('error')}", flush=True)
            except Exception as exc:
                probe["v5_full_cudagraph"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            # Also probe selective compile on PyTorch-only Ten.wide blocks
            try:
                pr_w = PRESETS["compile_conv"]
                with apply_runtime_preset(pr_w, torch_mod=torch, ten_mod=ten, both10_mod=both10):
                    res_w = _bench_fn(make_f5(n5_base), x5_16, ns=2, warmup=1, iters=max(2, args.iters // 2), use_cudagraph=True)
                if res_w["ok"]:
                    out = res_w.pop("output")
                    res_w["diff_vs_base"] = {
                        "ink_max": _diff_stats(ref5[0], out[0])["max_abs_diff"],
                        "dz_max": _diff_stats(ref5[1], out[1])["max_abs_diff"],
                    }
                    res_w["speedup_vs_base"] = round(res_w["tiles_per_s"] / r5_base["tiles_per_s"], 4)
                probe["v5_wide_only_cg"] = res_w
                print(f"  v5_wide_only_cg     : ok={res_w['ok']} graph_ok={res_w.get('graph_ok')} t/s={res_w.get('tiles_per_s')} sp={res_w.get('speedup_vs_base')} err={res_w.get('error')}", flush=True)
            except Exception as exc:
                probe["v5_wide_only_cg"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                print(f"  v5_wide_only_cg     : FAILED {type(exc).__name__}: {exc}", flush=True)

            report["compile_probe"] = probe

        # 4) Ten.CFG layout sweep (non-mutating runtime override) — key sm_120 lever!
        print("[4/5] Sweeping Ten.CFG conv flattening layouts on sm_120...", flush=True)
        cfg_candidates = [
            ("default", {}),
            ("all_2d_g0", dict(e2=0, d3=0, e3=0, d4=0, e4=0, d5=0)),
            ("all_3d", dict(e2="3d", d3="3d", e3="3d", d4="3d", e4="3d", d5="3d")),
            ("e2_4_e3_4", dict(e2=4, e3=4, d3=4, d4=4, e4=2, d5=2)),
            ("e2_8_e3_0", dict(e2=8, e3=0, d3=0, d4=0, e4=0, d5=0)),
            ("e2_0_e3_2", dict(e2=0, e3=2, d3=2, d4=0, e4=0, d5=0)),
            ("e2_3d_e3_3d", dict(e2="3d", d3=1, e3="3d", d4=0, e4=0, d5=0)),
            ("e2_2_e3_0", dict(e2=2, d3=1, e3=0, d4=0, e4=0, d5=0)),
            ("e2_2_e3_2_d3_2", dict(e2=2, d3=2, e3=2, d4=2, e4=2, d5=0)),
            ("f123_1", dict(f1=1, f2=1, f3=1)),
            ("f123_7", dict(f1=7, f2=7, f3=7)),
            ("f123_0", dict(f1=0, f2=0, f3=0)),
            ("f123_3d", dict(f1="3d", f2="3d", f3="3d")),
            ("k_0", dict(k=0)),
            ("k_1", dict(k=1)),
            ("k_17", dict(k=17)),
        ]
        best_cfg = {}
        best_cfg_tps = r5_base["tiles_per_s"]
        for cname, cdict in cfg_candidates:
            try:
                pr_c = Sm120Preset(name=f"cfg_{cname}", cudnn_benchmark=True, ten_cfg=cdict)
                with apply_runtime_preset(pr_c, torch_mod=torch, ten_mod=ten, both10_mod=both10):
                    n5_c = ten.Ten(m5, half=True)
                    res_c = _bench_fn(make_f5(n5_c), x5_16, ns=2, warmup=args.warmup, iters=args.iters, use_cudagraph=True)
                if res_c["ok"]:
                    out = res_c.pop("output")
                    d_ink = _diff_stats(ref5[0], out[0])
                    d_dz = _diff_stats(ref5[1], out[1])
                    res_c["diff_vs_base"] = {
                        "ink_max": d_ink["max_abs_diff"],
                        "dz_max": d_dz["max_abs_diff"],
                        "over_diff": int((ref5[2] != out[2]).sum().item()),
                        "exact": bool(d_ink["exact"] and d_dz["exact"]),
                    }
                    res_c["speedup_vs_base"] = round(res_c["tiles_per_s"] / r5_base["tiles_per_s"], 4)
                    if res_c["tiles_per_s"] > best_cfg_tps and d_ink["max_abs_diff"] < 1e-2:
                        best_cfg_tps = res_c["tiles_per_s"]
                        best_cfg = dict(cdict)
                res_c["cfg_name"] = cname
                res_c["cfg"] = cdict
                report["cfg_sweep"].append(res_c)
                print(f"  CFG {cname:16s}: {res_c.get('tiles_per_s')} t/s ({res_c.get('speedup_vs_base')}x) diff={res_c.get('diff_vs_base', {}).get('ink_max')}", flush=True)
                del n5_c
            except Exception as exc:
                report["cfg_sweep"].append({"cfg_name": cname, "cfg": cdict, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
                print(f"  CFG {cname:16s}: FAILED {type(exc).__name__}: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

        # 5) (nb5, nb3, ns) batch/stream sweep within 96 GB VRAM using best_cfg + cudnn_bench
        print(f"[5/5] Sweeping (nb5, nb3, ns) with best Ten.CFG={best_cfg}...", flush=True)
        combos = _parse_combos(args.combos)
        pr_best_cfg = Sm120Preset(name="best_cfg", cudnn_benchmark=True, ten_cfg=best_cfg)
        with apply_runtime_preset(pr_best_cfg, torch_mod=torch, ten_mod=ten, both10_mod=both10):
            n5_best = ten.Ten(m5, half=True)
            n3_best = ten.Planar(m3, half=True) if "k" in best_cfg else n3_base

        best_v5_combo = None
        best_v3_combo = None
        for nb5, nb3, ns in combos:
            row: Dict[str, Any] = {"nb5": nb5, "nb3": nb3, "ns": ns}
            r5 = eval_v5(f"b{nb5}_s{ns}", n5_best, x5_full[:nb5].contiguous(), ns=ns, preset=pr_best_cfg, compare_n=min(16, nb5))
            r3 = eval_v3(f"b{nb3}_s{ns}", n3_best, x3_full[:nb3].contiguous(), ns=ns, preset=pr_best_cfg, compare_n=min(32, nb3))
            row["v5"] = r5
            row["v3"] = r3
            if r5.get("ok") and r3.get("ok"):
                # Combined steady-state ms per (1 V5 tile + 1 V3 tile)
                row["combined_tiles_per_s_eq"] = round(
                    1.0 / (1.0 / r5["tiles_per_s"] + 1.0 / r3["tiles_per_s"]), 3
                )
                row["est_vram_gb_both"] = round(r5["peak_reserved_gb"] + r3["peak_reserved_gb"], 2)
                if best_v5_combo is None or r5["tiles_per_s"] > best_v5_combo["tiles_per_s"]:
                    best_v5_combo = row | {"tiles_per_s": r5["tiles_per_s"]}
                if best_v3_combo is None or r3["tiles_per_s"] > best_v3_combo["tiles_per_s"]:
                    best_v3_combo = row | {"tiles_per_s": r3["tiles_per_s"]}
            report["batch_sweep"].append(row)
            print(
                f"  (nb5={nb5:2d}, nb3={nb3:2d}, ns={ns})  "
                f"V5={r5.get('tiles_per_s')} t/s ({r5.get('speedup_vs_base')}x, {r5.get('peak_reserved_gb')}GB)  "
                f"V3={r3.get('tiles_per_s')} t/s ({r3.get('speedup_vs_base')}x, {r3.get('peak_reserved_gb')}GB)  "
                f"comb={row.get('combined_tiles_per_s_eq')} t/s",
                flush=True,
            )

        best_comb = max(
            [r for r in report["batch_sweep"] if r.get("combined_tiles_per_s_eq")],
            key=lambda r: r["combined_tiles_per_s_eq"],
            default=None,
        )
        base_comb = 1.0 / (1.0 / r5_base["tiles_per_s"] + 1.0 / r3_base["tiles_per_s"])
        report["baseline_combined_tiles_per_s_eq"] = round(base_comb, 3)
        if best_comb:
            report["best_preset"] = {
                "cudnn_benchmark": True,
                "channels_last_3d": False,
                "compile_mode": None,
                "nb5": best_comb["nb5"],
                "nb3": best_comb["nb3"],
                "ns": best_comb["ns"],
                "ten_cfg": best_cfg,
                "v5_tiles_per_s": best_comb["v5"]["tiles_per_s"],
                "v3_tiles_per_s": best_comb["v3"]["tiles_per_s"],
                "v5_speedup": best_comb["v5"]["speedup_vs_base"],
                "v3_speedup": best_comb["v3"]["speedup_vs_base"],
                "combined_tiles_per_s_eq": best_comb["combined_tiles_per_s_eq"],
                "combined_speedup": round(best_comb["combined_tiles_per_s_eq"] / base_comb, 4),
                "v5_diff": best_comb["v5"]["diff_vs_base"],
                "v3_diff": best_comb["v3"]["diff_vs_base"],
            }

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
    return report


def _parse_combos(spec: str) -> List[Tuple[int, int, int]]:
    out = []
    for item in spec.split(";"):
        item = item.strip()
        if not item:
            continue
        a, b, c = item.split(",")
        out.append((int(a), int(b), int(c)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Non-mutating sm_120 runtime tuner/launcher for ten.py/both10.py")
    ap.add_argument("--preset", default="auto", help="auto | baseline | cudnn_bench | channels_last_3d | compile | compile_conv | sm120_tuned")
    ap.add_argument("--nb5", type=int, default=None)
    ap.add_argument("--nb3", type=int, default=None)
    ap.add_argument("--ns", type=int, default=None)
    ap.add_argument("--ahead", type=int, default=None)
    ap.add_argument("--ten-cfg-json", default=None, help="JSON dict override for Ten.CFG")
    ap.add_argument("--kit-dir", default=os.environ.get("FAST_INK_MAPS_KIT_DIR", ""))
    ap.add_argument("--w5", default=DEFAULT_W5)
    ap.add_argument("--w3", default=DEFAULT_W3)
    ap.add_argument("--norms-dir", default=DEFAULT_NORMS_DIR)
    ap.add_argument("--min-free-vram-mb", type=int, default=24576)
    ap.add_argument("--dry-run", action="store_true", help="Print resolved preset without allocating GPU memory")
    ap.add_argument("--sweep", action="store_true", help="Run full live sm_120 tuning sweep")
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--test-tf32", action="store_true", help="Also record diagnostic TF32 measurement")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument(
        "--combos",
        default="8,16,2;16,32,2;24,48,2;32,64,2;16,32,3;24,48,3;32,64,3",
        help="Semicolon-separated nb5,nb3,ns tuples",
    )
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    if args.dry_run:
        gpu = query_gpu_info()
        overrides = {
            "nb5": args.nb5,
            "nb3": args.nb3,
            "ns": args.ns,
            "ahead": args.ahead,
            "ten_cfg": json.loads(args.ten_cfg_json) if args.ten_cfg_json else None,
        }
        pr = resolve_preset(args.preset, cc=gpu.get("compute_cap"), overrides=overrides)
        out = {
            "mode": "dry_run",
            "gpu": gpu,
            "tcgen05_card": is_tcgen05_cap(gpu.get("compute_cap")),
            "sm120_card": is_sm120_cap(gpu.get("compute_cap")),
            "resolved_preset": None if pr is None else asdict(pr),
            "note": "No-op on B200/B300 (tcgen05 100a/103a preserved)" if pr is None else "Runtime non-mutating patch ready",
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.sweep:
        rep = run_sweep(args)
        print("\n=== BEST SM120 PRESET ===")
        print(json.dumps(rep.get("best_preset"), indent=2))
        return 0

    # Default: print resolved preset info
    gpu = query_gpu_info()
    pr = resolve_preset(args.preset, cc=gpu.get("compute_cap"))
    print(json.dumps({"gpu": gpu, "resolved_preset": None if pr is None else asdict(pr)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
