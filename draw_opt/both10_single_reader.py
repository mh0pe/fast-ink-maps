"""Exact single-reader sidecar wrapper around both10.py (READERS=v3|v5|both).

Never mutates both10.py on disk. Intercepts `both10.load`
in-memory for the duration of a call so single-reader runs:
  - Skip loading the unused model weights from disk,
  - Skip compiling/initializing the unused `ten.Ten` / `ten.Planar` runtime,
  - Skip CUDA graph capture & VRAM allocation for the unused reader,
  - Skip counting brightness histograms & normalizing tiles for the unused reader,
  - Skip writing outputs for the unused reader (e.g., no V5 PNGs or dz.npz in v3 mode).

Produces byte-for-byte identical outputs (diff == 0) to `both10.run(..., only=(5, 3))`
on every enabled channel.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import json
import os
import sys
import tempfile
import threading
import time
from typing import Optional, Tuple

_MODE_MAP = {
    "v3": (3,),
    "3": (3,),
    "v5": (5,),
    "5": (5,),
    "both": (5, 3),
    "v5+v3": (5, 3),
    "v3+v5": (5, 3),
    "5,3": (5, 3),
    "3,5": (5, 3),
}

_NORM_MAP = {
    (3,): "v3",
    (5,): "v5",
    (5, 3): "both",
}

_LOAD_LOCK = threading.RLock()
_LOAD_CACHE = {}


def normalize_readers(readers: Optional[str] = None) -> str:
    """Normalize reader mode string ('v3', 'v5', or 'both'), defaulting to READERS env or 'both'."""
    raw = os.environ.get("READERS", "both") if readers is None else str(readers)
    key = raw.strip().lower().replace(" ", "")
    if key not in _MODE_MAP:
        raise ValueError(
            f"Unsupported READERS={raw!r}; expected one of 'v3', 'v5', 'both'"
        )
    return _NORM_MAP[_MODE_MAP[key]]


def readers_to_only(readers: Optional[str] = None) -> Tuple[int, ...]:
    """Return both10.run `only=` tuple corresponding to readers mode."""
    norm = normalize_readers(readers)
    return {"v3": (3,), "v5": (5,), "both": (5, 3)}[norm]


def _import_both10(kit_dir: Optional[str] = None):
    if "both10" in sys.modules:
        return sys.modules["both10"]
    if kit_dir and kit_dir not in sys.path:
        sys.path.insert(0, kit_dir)
    import both10  # type: ignore

    return both10


def _clear_cache() -> None:
    with _LOAD_LOCK:
        _LOAD_CACHE.clear()


def load_for_readers(
    both10_mod,
    readers: str,
    w5: str = "/w/reader-v5.pt",
    use_cache: bool = True,
):
    """Load ONLY the network(s) required for `readers` ('v3', 'v5', or 'both').

    Returns a fresh 1-element list `[future]` whose result is `(m5, n5, n3, took)`,
    matching the exact contract expected by `both10.run`.
    """
    import torch  # local import so CLI help / dry validation works without CUDA

    norm = normalize_readers(readers)
    r3 = os.environ.get("READER3", "")
    if norm in ("v3", "both") and not r3:
        raise RuntimeError("READER3 environment variable must point to reader-v3.pth")

    cache_key = (id(both10_mod), norm, w5 if norm != "v3" else "", r3 if norm != "v5" else "")
    with _LOAD_LOCK:
        if use_cache and cache_key in _LOAD_CACHE:
            return [_LOAD_CACHE[cache_key]]

        quick10 = both10_mod.quick10
        ten = both10_mod.ten
        took = {}

        if norm == "v3":
            pool = ThreadPoolExecutor(1)
            quick10.fetch(r3)

            def _load_v3():
                quick10.wait()
                t = time.time()
                with torch.inference_mode():
                    m = both10_mod.planar(r3)
                    took["V3 loaded"] = round(time.time() - t, 2)
                    t = time.time()
                    k = ten.Planar(m, half=True)
                    took["V3 set up"] = round(time.time() - t, 2)
                return None, None, k, took

            fut = pool.submit(_load_v3)
            pool.shutdown(wait=False)
        elif norm == "v5":
            pool = ThreadPoolExecutor(1)
            quick10.fetch(w5)

            def _load_v5():
                quick10.wait()
                t = time.time()
                with torch.inference_mode():
                    m = both10_mod.load_reader(w5)
                    took["V5 loaded"] = round(time.time() - t, 2)
                    t = time.time()
                    n = ten.Ten(m)
                    took["V5 set up"] = round(time.time() - t, 2)
                return m, n, None, took

            fut = pool.submit(_load_v5)
            pool.shutdown(wait=False)
        else:
            # Delegate to native both10.load without sharing its mutable default list.
            pool = ThreadPoolExecutor(2)
            quick10.fetch(w5, r3)

            def _lap(k, t):
                took[k] = round(time.time() - t, 2)
                return time.time()

            def _flat():
                quick10.wait()
                t = time.time()
                m = both10_mod.planar(r3)
                _lap("V3 loaded", t)
                return m

            def _deep(q):
                quick10.wait()
                t = time.time()
                with torch.inference_mode():
                    m = both10_mod.load_reader(w5)
                    t = _lap("V5 loaded", t)
                    n = ten.Ten(m)
                    t = _lap("V5 set up", t)
                    k = q.result()
                    t = _lap("waited for V3", t)
                    k = ten.Planar(k, half=True)
                    _lap("V3 set up", t)
                return m, n, k, took

            fut = pool.submit(_deep, pool.submit(_flat))
            pool.shutdown(wait=False)

        if use_cache:
            _LOAD_CACHE[cache_key] = fut
        return [fut]


@contextlib.contextmanager
def single_reader_context(both10_mod, readers: str, use_cache: bool = True):
    """Temporarily replace `both10_mod.load` in-memory to load only `readers`."""
    norm = normalize_readers(readers)
    with _LOAD_LOCK:
        orig_load = both10_mod.load

        def _wrapped_load(w5="/w/reader-v5.pt", begun=None):
            return load_for_readers(both10_mod, norm, w5=w5, use_cache=use_cache)

        both10_mod.load = _wrapped_load
        try:
            yield norm, readers_to_only(norm)
        finally:
            both10_mod.load = orig_load


def run(
    files,
    inp,
    out5: Optional[str] = None,
    out3: Optional[str] = None,
    readers: Optional[str] = None,
    w5: str = "/w/reader-v5.pt",
    nb5: Optional[int] = None,
    nb3: Optional[int] = None,
    ns: Optional[int] = None,
    ahead: Optional[int] = None,
    threads: int = 4,
    look=None,
    change=None,
    sixteen: bool = False,
    wrap=None,
    layers=None,
    leave=None,
    twins=True,
    both10_mod=None,
    kit_dir: Optional[str] = None,
    use_cache: bool = True,
):
    """Wrapper around both10.run enforcing exact single-reader (v3/v5) or dual (both) mode.

    Args:
        readers: 'v3', 'v5', or 'both' (defaults to READERS env var, then 'both').
        out5: output dir for V5 (may be None when readers='v3').
        out3: output dir for V3 (may be None when readers='v5').
        leave: callable, None, or 'auto' (attaches both10_fast_hooks.skip_empty_tiles).
    """
    norm = normalize_readers(readers)
    only = readers_to_only(norm)
    B = both10_mod if both10_mod is not None else _import_both10(kit_dir)

    if leave == "auto":
        try:
            from both10_fast_hooks import skip_empty_tiles
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from both10_fast_hooks import skip_empty_tiles
        leave_fn = skip_empty_tiles
    else:
        leave_fn = leave

    if norm == "v3" and not out3:
        raise ValueError("out3 must be provided when readers='v3'")
    if norm == "v5" and not out5:
        raise ValueError("out5 must be provided when readers='v5'")
    if norm == "both" and (not out5 or not out3):
        raise ValueError("Both out5 and out3 must be provided when readers='both'")

    with contextlib.ExitStack() as stack:
        eff_out5 = out5
        eff_out3 = out3
        if eff_out5 is None:
            eff_out5 = stack.enter_context(tempfile.TemporaryDirectory(prefix="b10_skip5_"))
        if eff_out3 is None:
            eff_out3 = stack.enter_context(tempfile.TemporaryDirectory(prefix="b10_skip3_"))

        stack.enter_context(single_reader_context(B, norm, use_cache=use_cache))
        res = B.run(
            files,
            inp,
            eff_out5,
            eff_out3,
            w5=w5,
            nb5=nb5,
            nb3=nb3,
            ns=ns,
            ahead=ahead,
            threads=threads,
            look=look,
            change=change,
            only=only,
            sixteen=sixteen,
            wrap=wrap,
            layers=layers,
            leave=leave_fn,
            twins=twins,
        )
        res["readers_mode"] = norm
        res["only"] = list(only)
        return res


def main() -> int:
    p = argparse.ArgumentParser(
        description="Exact single-reader sidecar wrapper for both10.py (v3 / v5 / both)."
    )
    p.add_argument("--readers", default=None, help="v3, v5, or both (default: $READERS or both)")
    p.add_argument("--files", nargs="*", default=[], help="Piece paths relative to --inp")
    p.add_argument("--inp", default="", help="Input root prefix")
    p.add_argument("--out5", default=None, help="V5 output directory")
    p.add_argument("--out3", default=None, help="V3 output directory")
    p.add_argument("--w5", default="/w/reader-v5.pt", help="Reader V5 weights path")
    p.add_argument("--kit-dir", default=os.environ.get("FAST_INK_MAPS_KIT_DIR", ""), help="Directory containing both10.py")
    p.add_argument("--skip-empty", action="store_true", help="Enable both10_fast_hooks.skip_empty_tiles")
    p.add_argument("--sixteen", action="store_true", help="Also write 16-bit PNGs")
    p.add_argument("--no-twins", action="store_true", help="Disable twins deduplication")
    p.add_argument("--dry-run", action="store_true", help="Validate args and print plan without running")
    args = p.parse_args()

    norm = normalize_readers(args.readers)
    only = readers_to_only(norm)
    plan = {
        "readers": norm,
        "only": list(only),
        "kit_dir": args.kit_dir,
        "files": len(args.files),
        "out5": args.out5,
        "out3": args.out3,
        "skip_empty": args.skip_empty,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if not args.files:
        p.error("--files is required unless --dry-run is set")

    res = run(
        args.files,
        args.inp,
        out5=args.out5,
        out3=args.out3,
        readers=norm,
        w5=args.w5,
        sixteen=args.sixteen,
        leave="auto" if args.skip_empty else None,
        twins=not args.no_twins,
        kit_dir=args.kit_dir,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
