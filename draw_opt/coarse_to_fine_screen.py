#!/usr/bin/env python3
"""Coarse-to-Fine Discovery Screener for Vesuvius Challenge 5-depth drawing.

Never mutates `both10.py`, `ten.py`, `kit15b200_opt.tgz`, or any sealed scroll data.
Wraps `both10.run()` / `both10_single_reader.run()` strictly via the native `only=`
and `leave(f, name, z)` hooks to execute a scientifically honest 2-stage screen:

  Stage 1 (100% full-coverage screen — zero unscreened papyrus):
    - Reader V3 across ALL 5 depths (-8, -4, 0, +4, +8) via `only=(3,)`
    - Reader V5 at depth = 0 via `only=(5,)` (also emits `dz.npz` depth offset)

  Stage 2 (targeted heavy V5 at (-4, +4, -8, +8) ONLY on active tiles + halo):
    - On the native 384x384 (stride 192, matching `both10.grid()`) tile grid, mark
      tile `i` core-triggered if ANY pixel inside tile `i` satisfies:
        * max(V3_fwd(d), V3_rev(d)) >= thr_v3        [v3_scope='depth']
          OR max_{d' in all5}(V3_fwd(d'), V3_rev(d')) >= thr_v3 [v3_scope='all5']
        * OR max(V5_fwd(d=0), V5_rev(d=0)) >= thr_v5_d0
        * OR (optional --dz-trigger) V5_max(d=0) >= thr_v5_d0/2 AND |dz(d=0)| >= dz_min_abs
    - One halo step includes every tile whose output footprint overlaps a
      triggered tile, including the final edge-aligned row and column.
      With halo_tiles >= 1, no skipped tile contributes to a core output
      pixel. Equality to dense rendering assumes identical tile predictions.
    - Skip every inactive tile via `{idx: None}` in `make_c2f_leave_hook(...)`, and
      filter remote-CT 64^3 block requests via `filter_ct_blocks_for_active_tiles(...)`.
    - Emit `SCREEN_MANIFEST.json` atomically (`mode: "coarse_to_fine_discovery_v1"`)
      explicitly stating that skipped blank tiles are SCREENED-NEGATIVE (not dense
      V5-evaluated), per repository negative-evidence rules.

Empirically calibrated on 289 real complete 5-depth public sheets (1,445 piece-depth
maps; 97,577,622 faint-ink px >= 0.35; 37,924,303 strong-ink px >= 0.50) across 7
non-sealed scrolls (PHerc0172, PHerc0175B, PHerc0813, PHerc0814, PHerc0846A,
PHerc1585p, PHercParis4). PHerc1447 and the 12 reserved holdout cubes are strictly
excluded and refused unconditionally by `assert_not_sealed()`.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

MODE_ID = "coarse_to_fine_discovery_v1"
TILE_SIZE = 384
TILE_STRIDE = 192
Q_SCALE = 4
DEFAULT_DEPTHS: Tuple[int, ...] = (-8, -4, 0, 4, 8)
DEFAULT_OFF_DEPTHS: Tuple[int, ...] = (-4, 4, -8, 8)

# Empirically calibrated safest default (289 real 5-depth sheets, 7 public scrolls):
#   v3_scope="all5", thr_v3=0.30, thr_v5_d0=0.30, halo_tiles=1, min_px=1, dz_trigger=False
#   -> recall@0.35 = 100.0000% (0 / 97,577,622 missed),
#      recall@0.50 = 100.0000% (0 / 37,924,303 missed),
#      max_missed_v5_prob = 0.0000.
# Note: On ink-dense crops, V3/V5 papyrus baseline sits around 0.25-0.32 max/tile so
# skip_nonempty% is ~0% (zero-overhead fallback to full coverage). On genuinely sparse
# whole-scroll sheets, Stage 2 skips blank papyrus tiles and 64^3 CT blocks while
# preserving full V3 5-depth + V5 d=0 screening everywhere.
DEFAULT_THR_V3 = 0.30
DEFAULT_THR_V5_D0 = 0.30
DEFAULT_HALO_TILES = 1
DEFAULT_V3_SCOPE = "all5"
DEFAULT_DZ_MIN_ABS = 2.0
DEFAULT_MIN_PX = 1

PRESETS: Dict[str, dict] = {
    "safe": {
        "thr_v3": 0.30,
        "thr_v5_d0": 0.30,
        "halo_tiles": 1,
        "v3_scope": "all5",
        "min_px": 1,
        "dz_trigger": False,
        "dz_min_abs": 2.0,
        "note": "100.0000% rec@0.35 & 100.0000% rec@0.50 (0/97.6M missed) on 289 public 5-depth sheets.",
    },
    "strict_low": {
        "thr_v3": 0.05,
        "thr_v5_d0": 0.05,
        "halo_tiles": 1,
        "v3_scope": "all5",
        "min_px": 1,
        "dz_trigger": False,
        "dz_min_abs": 2.0,
        "note": "Ultra-conservative low threshold (100.0000% rec@0.35 & @0.50; skips only near-zero background).",
    },
    "balanced": {
        "thr_v3": 0.35,
        "thr_v5_d0": 0.35,
        "halo_tiles": 1,
        "v3_scope": "all5",
        "min_px": 1,
        "dz_trigger": False,
        "dz_min_abs": 2.0,
        "note": "100.0000% rec@0.35 & 100.0000% rec@0.50 (0/97.6M missed) on 289 public 5-depth sheets.",
    },
    "aggressive": {
        "thr_v3": 0.35,
        "thr_v5_d0": 0.35,
        "halo_tiles": 1,
        "v3_scope": "depth",
        "min_px": 1,
        "dz_trigger": False,
        "dz_min_abs": 2.0,
        "note": "99.9999% rec@0.35 (104/97.6M missed, maxMiss=0.3976) & 100.0000% rec@0.50.",
    },
}

SEALED_SCROLL_SUBSTRINGS: Tuple[str, ...] = ("pherc1447", "1447")
RESERVED_HOLDOUT_CUBES: Tuple[str, ...] = (
    "01744_02000_04560",
    "01744_02256_03792",
    "01744_02512_03024",
    "01744_02512_04560",
    "02000_02512_02256",
    "02256_02000_02000",
    "10192_02768_02768",
    "10192_03024_02256",
    "10192_03024_03280",
    "10192_03280_03792",
    "10192_04048_02512",
    "10192_04560_03792",
)

NEGATIVE_EVIDENCE_NOTE = (
    "SCIENTIFIC PROVENANCE NOTICE: mode='coarse_to_fine_discovery_v1'. "
    "Tiles listed in skipped_nonempty_tiles were NOT evaluated by Reader V5 at "
    "off-depths (-4, +4, -8, +8); they are SCREENED-NEGATIVE based solely on "
    "Stage 1 full-coverage Reader V3 (all 5 depths) and Reader V5 (depth=0) "
    "falling below the recorded trigger thresholds. Do NOT cite skipped tiles "
    "as dense V5-evaluated negative evidence. Empty means empty in the Stage 1 "
    "mask. Halo requests include mask-empty neighbors because Stage 2 can see "
    "different support. The diff_zero_guaranteed_tiles field certifies geometric "
    "coverage, conditional on the given full image size, unchanged tile predictions "
    "and identical blending. It does not certify an entire file or model recall."
)

CALIBRATION_SUMMARY = {
    "scope": "Historical calibration before the edge-overlap fix. Not remeasured.",
    "cohort": "289 complete 5-depth sheets (1,445 piece-depth maps) across 7 public non-sealed scrolls",
    "scrolls": {
        "PHerc0172": 25,
        "PHerc0175B": 50,
        "PHerc0813": 5,
        "PHerc0814": 3,
        "PHerc0846A": 161,
        "PHerc1585p": 15,
        "PHercParis4": 30,
    },
    "offdepth_faint_px_ge_035": 97577622,
    "offdepth_strong_px_ge_050": 37924303,
    "offdepth_nonempty_tiles": 214900,
    "offdepth_total_tiles": 272564,
    "dz_abs_d0_papyrus_percentiles": {"p50": 2.52, "p90": 4.03, "p99": 4.59, "max": 4.90},
    "default_config": {
        "v3_scope": DEFAULT_V3_SCOPE,
        "thr_v3": DEFAULT_THR_V3,
        "thr_v5_d0": DEFAULT_THR_V5_D0,
        "halo_tiles": DEFAULT_HALO_TILES,
        "min_px": DEFAULT_MIN_PX,
        "dz_trigger": False,
        "recall_at_035_pct": 100.0,
        "missed_at_035_px": 0,
        "recall_at_050_pct": 100.0,
        "missed_at_050_px": 0,
        "max_missed_v5_prob": 0.0,
    },
}


class SealViolationError(ValueError):
    """Raised if sealed or reserved data (PHerc1447 or 12 holdout cubes) is referenced."""


def assert_not_sealed(identifier: str) -> None:
    """Reject PHerc1447 and the 12 reserved holdout cubes unconditionally."""
    low = str(identifier).lower()
    if "pherc1447" in low or re.search(r"(^|[^0-9])1447([^0-9]|$)", low):
        raise SealViolationError(f"SEAL-1 violation: PHerc1447 is strictly excluded ({identifier!r})")
    for cube in RESERVED_HOLDOUT_CUBES:
        if cube in identifier:
            raise SealViolationError(
                f"Holdout violation: reserved cube {cube} is strictly excluded ({identifier!r})"
            )


def sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def both10_grid(n: int, tile: int = TILE_SIZE, stride: int = TILE_STRIDE) -> List[int]:
    """Exact match to `both10.grid(n)` for n >= tile; `[0]` for small windows."""
    if n < tile:
        return [0]
    return sorted({*range(0, n - tile + 1, stride), n - tile})


def full_tile_coords(
    h_full: int, w_full: int, tile: int = TILE_SIZE, stride: int = TILE_STRIDE
) -> Tuple[np.ndarray, List[int], List[int]]:
    """Return `(yx[N,2], ys, xs)` matching `both10.squares()` row-major ordering."""
    ys = both10_grid(h_full, tile=tile, stride=stride)
    xs = both10_grid(w_full, tile=tile, stride=stride)
    yx = np.array([(y, x) for y in ys for x in xs], dtype=np.int32)
    return yx, ys, xs


def tile_boxes_quarter_res(
    h_q: int,
    w_q: int,
    h_full: Optional[int] = None,
    w_full: Optional[int] = None,
    tile: int = TILE_SIZE,
    stride: int = TILE_STRIDE,
    scale: int = Q_SCALE,
) -> Tuple[List[Tuple[int, int, int, int, int, int]], List[int], List[int]]:
    """Conservatively map full-res `both10.grid()` tiles to quarter-res slices.

    Returns `(boxes, ys_full, xs_full)` where each box is `(ry, rx, y0_q, y1_q, x0_q, x1_q)`
    covering EVERY quarter-res pixel that receives any weight from tile `[y:y+tile, x:x+tile]`.
    """
    hf = int(h_full) if h_full is not None else int(h_q) * scale
    wf = int(w_full) if w_full is not None else int(w_q) * scale
    if min(tile, stride, scale, h_q, w_q, hf, wf) <= 0 or (hf // scale, wf // scale) != (h_q, w_q):
        raise ValueError("Expected positive tile dimensions and the reader's floor-sized output")
    ys = both10_grid(hf, tile=tile, stride=stride)
    xs = both10_grid(wf, tile=tile, stride=stride)
    boxes: List[Tuple[int, int, int, int, int, int]] = []
    for ry, y in enumerate(ys):
        # Match both10.pictures: for unaligned dimensions INTER_AREA uses
        # the actual full-to-output ratio, not a fixed four-pixel interval.
        y0 = y * h_q // hf
        y1 = min(h_q, ((y + tile) * h_q + hf - 1) // hf)
        for rx, x in enumerate(xs):
            x0 = x * w_q // wf
            x1 = min(w_q, ((x + tile) * w_q + wf - 1) // wf)
            boxes.append((ry, rx, y0, y1, x0, x1))
    return boxes, ys, xs


def decode_both10_png(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Decode a `both10.pictures()` uint8 PNG to `(prob_float32, papyrus_mask_bool)`.

    In `both10.pictures()`: `pixel = clip(a * 254 + m, 0, 255)`, so `0` is masked-out
    and `1..255` maps to `prob = (pixel - 1) / 254.0`. Also handles 16-bit PNGs safely.
    """
    import cv2

    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"Could not read PNG: {path}")
    if im.dtype == np.uint16:
        mask = im > 0
        prob = im.astype(np.float32) / 65535.0
        return prob, mask
    mask = im > 0
    prob = np.where(mask, (im.astype(np.float32) - 1.0) / 254.0, 0.0).astype(np.float32)
    return prob, mask


def load_dz_abs_max(dz_path: str, target_hw: Tuple[int, int]) -> np.ndarray:
    """Load `max(|dz_fwd|, |dz_rev|)` from `dz.npz`, sliced safely to `target_hw`."""
    hq, wq = target_hw
    with np.load(dz_path) as z:
        fwd = np.asarray(z["fwd"][:hq, :wq], dtype=np.float32)
        rev = np.asarray(z["rev"][:hq, :wq], dtype=np.float32)
    out = np.maximum(
        np.abs(np.nan_to_num(fwd, nan=0.0, posinf=0.0, neginf=0.0)),
        np.abs(np.nan_to_num(rev, nan=0.0, posinf=0.0, neginf=0.0)),
    )
    if out.shape != (hq, wq):
        padded = np.zeros((hq, wq), dtype=np.float32)
        mh = min(hq, out.shape[0])
        mw = min(wq, out.shape[1])
        padded[:mh, :mw] = out[:mh, :mw]
        return padded
    return out


def _overlaps(shape, boxes):
    """Two small adjacency matrices for half-open projected tile intervals."""
    ny, nx = shape
    if len(boxes) != ny * nx:
        raise ValueError("Box count does not match tile grid")
    bounds = np.asarray(boxes, dtype=np.int64).reshape(ny, nx, 6)

    def adjacent(intervals):
        start, end = intervals.T
        return (start[:, None] < end) & (end[:, None] > start)

    return adjacent(bounds[:, 0, 2:4]), adjacent(bounds[0, :, 4:6])


def dilate_grid(mask_2d: np.ndarray, halo: int, *, overlaps=None) -> np.ndarray:
    """Expand by overlap hops. Omitting geometry requests a regular index grid."""
    out = np.asarray(mask_2d, dtype=bool).copy()
    if out.ndim != 2 or halo < 0:
        raise ValueError("Expected a 2-D grid and nonnegative halo")
    if overlaps is None:
        def adjacent(n):
            i = np.arange(n)
            return np.abs(i[:, None] - i) <= 1
        overlaps = tuple(adjacent(n) for n in out.shape)
    rows, cols = overlaps
    for _ in range(halo):
        # Boolean matmul takes the union across all intersecting rows/columns.
        expanded = rows @ out @ cols.T
        if np.array_equal(expanded, out):
            break
        out = expanded
    return out


def diff_zero_guaranteed_mask(active_2d: np.ndarray, nonempty_2d: np.ndarray,
                              tile: int = TILE_SIZE, stride: int = TILE_STRIDE,
                              *, overlaps=None) -> np.ndarray:
    """Certify an active tile only if its entire output footprint is covered.

    A grid shape alone cannot distinguish aligned from shortened edge steps.
    With no footprint information, only a fully active grid can be certified.
    """
    active = np.asarray(active_2d, dtype=bool)
    ne = np.asarray(nonempty_2d, dtype=bool)
    if active.ndim != 2 or ne.shape != active.shape:
        raise ValueError("Mismatched tile grids")
    if overlaps is None:
        return active & ne & active.all()
    return active & ne & ~dilate_grid(~active, 1, overlaps=overlaps)


def compute_exact_diff_zero_pixel_mask(
    active_2d: np.ndarray,
    nonempty_2d: np.ndarray,
    h_full: int,
    w_full: int,
    tile: int = TILE_SIZE,
    stride: int = TILE_STRIDE,
    scale: int = Q_SCALE,
) -> np.ndarray:
    """Conservative coverage at output resolution, including partial edge cells.

    A Stage 1 mask-empty tile might be present in the off-depth V5 input.
    Only certify pixels touched by an active tile and no skipped tile.
    """
    if scale <= 0:
        raise ValueError("Scale must be positive")
    hq, wq = h_full // scale, w_full // scale
    boxes, ys, xs = tile_boxes_quarter_res(hq, wq, h_full=h_full, w_full=w_full, tile=tile, stride=stride, scale=scale)
    if active_2d.shape != (len(ys), len(xs)) or nonempty_2d.shape != active_2d.shape:
        raise ValueError("Tile grids do not match the full image dimensions")
    covered_by_active = np.zeros((hq, wq), dtype=bool)
    covered_by_skipped = np.zeros((hq, wq), dtype=bool)
    for ry, rx, y0, y1, x0, x1 in boxes:
        if active_2d[ry, rx]:
            covered_by_active[y0:y1, x0:x1] = True
        else:
            covered_by_skipped[y0:y1, x0:x1] = True
    return covered_by_active & (~covered_by_skipped)


def compute_tile_activation(
    v3_maps_by_depth: Dict[int, np.ndarray],
    v5_d0_max: np.ndarray,
    papyrus_mask_q: np.ndarray,
    *,
    target_depth: int,
    thr_v3: float = DEFAULT_THR_V3,
    thr_v5_d0: float = DEFAULT_THR_V5_D0,
    halo_tiles: int = DEFAULT_HALO_TILES,
    v3_scope: str = DEFAULT_V3_SCOPE,
    min_px: int = DEFAULT_MIN_PX,
    dz_abs_d0: Optional[np.ndarray] = None,
    dz_trigger: bool = False,
    dz_min_abs: float = DEFAULT_DZ_MIN_ABS,
    h_full: Optional[int] = None,
    w_full: Optional[int] = None,
) -> dict:
    """Compute exact 384x384 (stride 192) tile activation map for one sheet & depth.

    Inputs are quarter-res 2D float32 maps:
      - `v3_maps_by_depth[d]`: `max(V3_fwd(d), V3_rev(d))`
      - `v5_d0_max`: `max(V5_fwd(d=0), V5_rev(d=0))`
      - `papyrus_mask_q`: boolean papyrus mask at quarter resolution
      - `dz_abs_d0` (optional): `max(|dz_fwd(d=0)|, |dz_rev(d=0)|)`

    Returns a JSON-friendly dict containing tile grid shape, flat tile indices (matching
    `both10.squares()` row-major order for full-tile arrays), `core_grid`, `active_grid`,
    `nonempty_grid`, `diff_zero_guaranteed_grid`, and summary counts.
    """
    if v3_scope not in ("depth", "all5"):
        raise ValueError(f"v3_scope must be 'depth' or 'all5', got {v3_scope!r}")
    if min_px < 1:
        raise ValueError(f"min_px must be >= 1, got {min_px}")
    if halo_tiles < 0:
        raise ValueError(f"halo_tiles must be >= 0, got {halo_tiles}")

    hq, wq = papyrus_mask_q.shape
    hf = int(h_full) if h_full is not None else int(hq) * Q_SCALE
    wf = int(w_full) if w_full is not None else int(wq) * Q_SCALE

    if v3_scope == "all5":
        v3_sig = np.maximum.reduce([np.asarray(v, dtype=np.float32) for v in v3_maps_by_depth.values()])
    else:
        if target_depth not in v3_maps_by_depth:
            raise KeyError(f"target_depth={target_depth} missing from v3_maps_by_depth={list(v3_maps_by_depth)}")
        v3_sig = np.asarray(v3_maps_by_depth[target_depth], dtype=np.float32)

    v5_sig = np.asarray(v5_d0_max, dtype=np.float32)
    mask_b = np.asarray(papyrus_mask_q, dtype=bool)
    if v3_sig.shape != (hq, wq) or v5_sig.shape != (hq, wq):
        raise ValueError(
            f"Shape mismatch: mask={(hq, wq)} v3={v3_sig.shape} v5={v5_sig.shape}"
        )

    use_dz = bool(dz_trigger and dz_abs_d0 is not None)
    if use_dz:
        if np.shape(dz_abs_d0) != (hq, wq):
            raise ValueError("dz map must have the same dimensions as the mask")
        dz_cond = (np.asarray(dz_abs_d0, dtype=np.float32) >= dz_min_abs) & (v5_sig >= (thr_v5_d0 * 0.5))
    else:
        dz_cond = None

    boxes, ys_full, xs_full = tile_boxes_quarter_res(hq, wq, h_full=hf, w_full=wf)
    ny, nx = len(ys_full), len(xs_full)
    nonempty = np.zeros((ny, nx), dtype=bool)
    core = np.zeros((ny, nx), dtype=bool)
    trig_v3 = np.zeros((ny, nx), dtype=bool)
    trig_v5 = np.zeros((ny, nx), dtype=bool)
    trig_dz = np.zeros((ny, nx), dtype=bool)

    for ry, rx, y0, y1, x0, x1 in boxes:
        ms = mask_b[y0:y1, x0:x1]
        if not ms.any():
            continue
        nonempty[ry, rx] = True
        hit3 = int((v3_sig[y0:y1, x0:x1] >= thr_v3).sum()) >= min_px
        hit5 = int((v5_sig[y0:y1, x0:x1] >= thr_v5_d0).sum()) >= min_px
        hitd = (int(dz_cond[y0:y1, x0:x1].sum()) >= min_px) if dz_cond is not None else False
        if hit3:
            trig_v3[ry, rx] = True
        if hit5:
            trig_v5[ry, rx] = True
        if hitd:
            trig_dz[ry, rx] = True
        if hit3 or hit5 or hitd:
            core[ry, rx] = True

    overlaps = _overlaps(core.shape, boxes)
    # Keep halo coordinates even where the Stage 1 mask is blank. The V5
    # runner alone knows which off-depth input tiles are genuinely empty.
    active = dilate_grid(core, halo_tiles, overlaps=overlaps)
    dz_exact = diff_zero_guaranteed_mask(active, nonempty, overlaps=overlaps)

    # Full-grid row-major coords (matches both10.squares() ordering when all tiles pass n[0]>0)
    yx_all = [(ys_full[ry], xs_full[rx]) for ry in range(ny) for rx in range(nx)]
    active_yx = [(ys_full[ry], xs_full[rx]) for ry in range(ny) for rx in range(nx) if active[ry, rx]]
    core_yx = [(ys_full[ry], xs_full[rx]) for ry in range(ny) for rx in range(nx) if core[ry, rx]]
    halo_only_yx = [
        (ys_full[ry], xs_full[rx])
        for ry in range(ny)
        for rx in range(nx)
        if active[ry, rx] and not core[ry, rx]
    ]
    skipped_ne_yx = [
        (ys_full[ry], xs_full[rx])
        for ry in range(ny)
        for rx in range(nx)
        if nonempty[ry, rx] and not active[ry, rx]
    ]
    skipped_empty_yx = [
        (ys_full[ry], xs_full[rx])
        for ry in range(ny)
        for rx in range(nx)
        if not nonempty[ry, rx] and not active[ry, rx]
    ]
    dz_exact_yx = [
        (ys_full[ry], xs_full[rx])
        for ry in range(ny)
        for rx in range(nx)
        if dz_exact[ry, rx]
    ]

    n_total = ny * nx
    n_ne = int(nonempty.sum())
    n_act = int(active.sum())
    n_core = int(core.sum())
    n_halo = len(halo_only_yx)
    n_sk_ne = len(skipped_ne_yx)
    n_sk_em = len(skipped_empty_yx)
    n_dz_ex = len(dz_exact_yx)

    return {
        "depth": int(target_depth),
        "shape_q": [int(hq), int(wq)],
        "shape_full": [int(hf), int(wf)],
        "grid_shape": [int(ny), int(nx)],
        "ys_full": ys_full,
        "xs_full": xs_full,
        "total_tiles": n_total,
        "nonempty_tiles": n_ne,
        "active_tiles": n_act,
        "core_triggered_tiles": n_core,
        "halo_only_tiles": n_halo,
        "mask_empty_halo_tiles": int((active & ~nonempty).sum()),
        "skipped_nonempty_tiles": n_sk_ne,
        "skipped_empty_tiles": n_sk_em,
        "diff_zero_guaranteed_tiles": n_dz_ex,
        "triggered_by_v3": int(trig_v3.sum()),
        "triggered_by_v5_d0": int(trig_v5.sum()),
        "triggered_by_dz": int(trig_dz.sum()),
        "skip_nonempty_pct": round(100.0 * n_sk_ne / n_ne, 3) if n_ne else 0.0,
        "skip_total_pct": round(100.0 * (n_total - n_act) / n_total, 3) if n_total else 0.0,
        "active_yx": active_yx,
        "core_yx": core_yx,
        "halo_only_yx": halo_only_yx,
        "skipped_nonempty_yx": skipped_ne_yx,
        "skipped_empty_yx": skipped_empty_yx,
        "diff_zero_guaranteed_yx": dz_exact_yx,
        "active_grid_rle": _pack_bool_grid(active),
        "core_grid_rle": _pack_bool_grid(core),
        "nonempty_grid_rle": _pack_bool_grid(nonempty),
        "_active_grid": active,
        "_core_grid": core,
        "_nonempty_grid": nonempty,
        "_yx_all": yx_all,
    }


def _pack_bool_grid(g: np.ndarray) -> List[str]:
    """Compact human-auditable bitmap encoding ('1'=True, '0'=False) per row."""
    return ["".join("1" if v else "0" for v in row) for row in np.asarray(g, dtype=bool)]


def _unpack_bool_grid(rows: Sequence[str]) -> np.ndarray:
    return np.array([[c == "1" for c in r] for r in rows], dtype=bool)


def filter_ct_blocks_for_active_tiles(
    active_yx: Sequence[Tuple[int, int]],
    shape_hw: Tuple[int, int],
    *,
    block_size: int = 64,
    tile_size: int = TILE_SIZE,
    pad_xy: int = 0,
    surface_z_minmax: Optional[np.ndarray] = None,
    pad_z: int = 24,
) -> dict:
    """Compute exact 64^3 CT block coordinates required for active 384x384 tiles.

    - Always computes minimal 2D `(by, bx)` chunk blocks covering the active tiles
      (plus `pad_xy` border pixels for interpolation/normal stencil margin).
    - If `surface_z_minmax` is supplied with shape `(H, W, 2)` (giving `[z_min, z_max]`
      per pixel or per grid cell), also emits exact 3D `(bz, by, bx)` chunk indices!
    """
    H, W = int(shape_hw[0]), int(shape_hw[1])
    bs = int(block_size)
    nby = (H + bs - 1) // bs
    nbx = (W + bs - 1) // bs
    total_2d = nby * nbx

    blocks_2d: Set[Tuple[int, int]] = set()
    blocks_3d: Set[Tuple[int, int, int]] = set()

    for y, x in active_yx:
        y0 = max(0, int(y) - pad_xy)
        y1 = min(H, int(y) + tile_size + pad_xy)
        x0 = max(0, int(x) - pad_xy)
        x1 = min(W, int(x) + tile_size + pad_xy)
        if y1 <= y0 or x1 <= x0:
            continue
        by0, by1 = y0 // bs, (y1 - 1) // bs
        bx0, bx1 = x0 // bs, (x1 - 1) // bs
        for by in range(by0, by1 + 1):
            for bx in range(bx0, bx1 + 1):
                blocks_2d.add((by, bx))
                if surface_z_minmax is not None:
                    sh_z, sw_z = surface_z_minmax.shape[:2]
                    sy0 = max(0, int(by * bs * sh_z / H))
                    sy1 = min(sh_z, max(sy0 + 1, int(((by + 1) * bs * sh_z + H - 1) // H)))
                    sx0 = max(0, int(bx * bs * sw_z / W))
                    sx1 = min(sw_z, max(sx0 + 1, int(((bx + 1) * bs * sw_z + W - 1) // W)))
                    patch = surface_z_minmax[sy0:sy1, sx0:sx1]
                    fin = np.isfinite(patch).all(axis=-1)
                    if fin.any():
                        zlo = max(0, int(np.floor(patch[..., 0][fin].min())) - pad_z)
                        zhi = max(zlo, int(np.ceil(patch[..., 1][fin].max())) + pad_z)
                        for bz in range(zlo // bs, zhi // bs + 1):
                            blocks_3d.add((bz, by, bx))

    kept_2d = sorted(blocks_2d)
    skip_2d_pct = round(100.0 * (total_2d - len(kept_2d)) / total_2d, 3) if total_2d else 0.0
    out = {
        "block_size": bs,
        "pad_xy": pad_xy,
        "grid_2d": [nby, nbx],
        "total_blocks_2d": total_2d,
        "active_blocks_2d_count": len(kept_2d),
        "skipped_blocks_2d_count": total_2d - len(kept_2d),
        "skipped_blocks_2d_pct": skip_2d_pct,
        "active_blocks_2d": kept_2d,
    }
    if surface_z_minmax is not None:
        kept_3d = sorted(blocks_3d)
        out["pad_z"] = pad_z
        out["active_blocks_3d_count"] = len(kept_3d)
        out["active_blocks_3d"] = kept_3d
    return out


class C2FLeaveStats:
    """Thread-safe telemetry for `make_c2f_leave_hook()`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.total_tiles = 0
        self.kept_tiles = 0
        self.skipped_tiles = 0
        self.elapsed_ms = 0.0
        self.by_key: Dict[str, Dict[str, int]] = collections.defaultdict(
            lambda: {"total": 0, "kept": 0, "skipped": 0}
        )

    def record(self, key: str, total: int, kept: int, skipped: int, dt_ms: float) -> None:
        with self._lock:
            self.calls += 1
            self.total_tiles += total
            self.kept_tiles += kept
            self.skipped_tiles += skipped
            self.elapsed_ms += dt_ms
            b = self.by_key[key]
            b["total"] += total
            b["kept"] += kept
            b["skipped"] += skipped

    def summary(self) -> dict:
        with self._lock:
            sk_pct = 100.0 * self.skipped_tiles / self.total_tiles if self.total_tiles else 0.0
            return {
                "calls": self.calls,
                "total_tiles": self.total_tiles,
                "kept_tiles": self.kept_tiles,
                "skipped_tiles": self.skipped_tiles,
                "skipped_pct": round(sk_pct, 3),
                "total_hook_ms": round(self.elapsed_ms, 3),
                "by_piece_side": {k: dict(v) for k, v in sorted(self.by_key.items())},
            }


def make_c2f_leave_hook(
    active_tiles: Union[Set[Tuple[int, int]], Set[int], Dict[str, object]],
    *,
    by_coord: bool = True,
    stats: Optional[C2FLeaveStats] = None,
    allowed_sides: Optional[Sequence[str]] = ("V5 front", "V5 back"),
    strict_unknown_piece: bool = True,
) -> Callable:
    """Create a `both10.run(..., leave=...)` hook that skips every inactive tile.

    `active_tiles` may be:
      - A `dict[piece_file, set[(y, x)]]` (recommended! immune to empty-tile re-indexing
        differences between `both10` V5 and V3 `squares()`),
      - A `dict[piece_file, set[int]]` when `by_coord=False`,
      - A `dict[piece_file, dict]` containing key `'active_yx'` (e.g. output of
        `compute_tile_activation()`), or
      - A single `set[(y, x)]` / `set[int]` applied to every piece.

    Returns `{idx: None}` for every tile index NOT in the active set. Never mutates
    `both10.py`. Safely returns `{}` for `both10.Small` windows (`len(z.yx) == 0`).
    """
    side_set = set(allowed_sides) if allowed_sides is not None else None

    def _resolve_set(f: str, z) -> Optional[Set]:
        if isinstance(active_tiles, dict):
            if f in active_tiles:
                val = active_tiles[f]
            else:
                bn = os.path.basename(f)
                matches = [v for k, v in active_tiles.items() if os.path.basename(str(k)) == bn]
                if len(matches) == 1:
                    val = matches[0]
                elif strict_unknown_piece:
                    raise KeyError(f"Piece {f!r} missing from active_tiles map ({len(active_tiles)} entries)")
                else:
                    return None
        else:
            val = active_tiles

        if isinstance(val, dict) and "active_yx" in val:
            # A PNG gives floor(H/4), floor(W/4). Inference from it can put
            # the last tile up to three pixels away from its actual origin.
            if "shape_full" in val and hasattr(z, "H") and hasattr(z, "W"):
                actual = (int(z.H), int(z.W))
                if tuple(val["shape_full"]) != actual:
                    raise ValueError(f"Wrong tile geometry for {f}: expected {val['shape_full']}, "
                                     f"got {actual}. Supply the true shape_hw.")
            return {(int(y), int(x)) for y, x in val["active_yx"]}
        if by_coord:
            return {(int(p[0]), int(p[1])) for p in val}
        return {int(i) for i in val}

    def _leave(f: str, name: str, z) -> dict:
        t0 = time.perf_counter()
        if side_set is not None and name not in side_set:
            return {}
        yx_raw = getattr(z, "yx", None)
        if yx_raw is None:
            return {}
        yx = np.asarray(yx_raw, dtype=np.int32)
        if yx.ndim != 2 or yx.shape[0] == 0:
            # Small window (min(H, W) < 384): both10.Small.leave asserts `not A`
            return {}
        keep = _resolve_set(f, z)
        if keep is None:
            return {}
        skip: Dict[int, None] = {}
        n = int(yx.shape[0])
        if by_coord:
            for i in range(n):
                if (int(yx[i, 0]), int(yx[i, 1])) not in keep:
                    skip[i] = None
        else:
            for i in range(n):
                if i not in keep:
                    skip[i] = None
        if stats is not None:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            stats.record(f"{f}|{name}", n, n - len(skip), len(skip), dt_ms)
        return skip

    return _leave


def write_screen_manifest(path: str, manifest: dict) -> str:
    """Atomically write `SCREEN_MANIFEST.json` (`tmp` + `fsync` + `os.replace`)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".screen_manifest_", suffix=".tmp", dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return path


def build_screen_manifest(
    sheets_entries: List[dict],
    *,
    thr_v3: float,
    thr_v5_d0: float,
    halo_tiles: int,
    v3_scope: str = DEFAULT_V3_SCOPE,
    min_px: int = DEFAULT_MIN_PX,
    dz_trigger: bool = False,
    dz_min_abs: float = DEFAULT_DZ_MIN_ABS,
    depths_stage1_v3: Sequence[int] = DEFAULT_DEPTHS,
    depths_stage1_v5: Sequence[int] = (0,),
    depths_stage2_v5: Sequence[int] = DEFAULT_OFF_DEPTHS,
    wall_times: Optional[dict] = None,
    kit_dir: Optional[str] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Build canonical `SCREEN_MANIFEST.json` dict with full negative-evidence provenance."""
    agg = collections.Counter()
    for s in sheets_entries:
        for d_info in s.get("depths", {}).values():
            for k in (
                "total_tiles",
                "nonempty_tiles",
                "active_tiles",
                "core_triggered_tiles",
                "halo_only_tiles",
                "skipped_nonempty_tiles",
                "skipped_empty_tiles",
                "diff_zero_guaranteed_tiles",
                "triggered_by_v3",
                "triggered_by_v5_d0",
                "triggered_by_dz",
            ):
                agg[k] += int(d_info.get(k, 0))

    n_tot = agg["total_tiles"]
    n_ne = agg["nonempty_tiles"]
    n_act = agg["active_tiles"]
    n_sk_ne = agg["skipped_nonempty_tiles"]

    manifest = {
        "schema_version": 1,
        "mode": MODE_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "negative_evidence_note": NEGATIVE_EVIDENCE_NOTE,
        "seal_policy": {
            "sealed_scrolls_excluded": ["PHerc1447"],
            "reserved_holdout_cubes_excluded": len(RESERVED_HOLDOUT_CUBES),
            "enforcement": "assert_not_sealed() called on every input identifier",
        },
        "thresholds": {
            "thr_v3": float(thr_v3),
            "thr_v5_d0": float(thr_v5_d0),
            "halo_tiles": int(halo_tiles),
            "v3_scope": str(v3_scope),
            "min_px": int(min_px),
            "dz_trigger": bool(dz_trigger),
            "dz_min_abs": float(dz_min_abs),
            "tile_size_full": TILE_SIZE,
            "tile_stride_full": TILE_STRIDE,
            "halo_geometry": "projected_output_overlap_v2",
        },
        "depths": {
            "stage1_v3_full_coverage": [int(d) for d in depths_stage1_v3],
            "stage1_v5_anchor": [int(d) for d in depths_stage1_v5],
            "stage2_v5_targeted": [int(d) for d in depths_stage2_v5],
        },
        "summary": {
            "sheets": len(sheets_entries),
            "offdepth_total_tiles": n_tot,
            "offdepth_nonempty_tiles": n_ne,
            "offdepth_active_tiles": n_act,
            "offdepth_core_triggered_tiles": agg["core_triggered_tiles"],
            "offdepth_halo_only_tiles": agg["halo_only_tiles"],
            "offdepth_skipped_nonempty_tiles": n_sk_ne,
            "offdepth_skipped_empty_tiles": agg["skipped_empty_tiles"],
            "offdepth_diff_zero_guaranteed_tiles": agg["diff_zero_guaranteed_tiles"],
            "offdepth_skip_nonempty_pct": round(100.0 * n_sk_ne / n_ne, 3) if n_ne else 0.0,
            "offdepth_skip_total_pct": round(100.0 * (n_tot - n_act) / n_tot, 3) if n_tot else 0.0,
            "triggered_by_v3": agg["triggered_by_v3"],
            "triggered_by_v5_d0": agg["triggered_by_v5_d0"],
            "triggered_by_dz": agg["triggered_by_dz"],
        },
        "provenance": {
            "screener_path": os.path.abspath(__file__),
            "screener_sha256": sha256_file(__file__),
            "both10_sha256": sha256_file(os.path.join(kit_dir, "both10.py")) if kit_dir else None,
            "calibration_summary": CALIBRATION_SUMMARY,
        },
        "sheets": sheets_entries,
    }
    if wall_times is not None:
        manifest["wall_times_s"] = wall_times
    if extra:
        manifest["extra"] = extra
    return manifest


def strip_private_keys(act: dict) -> dict:
    """Return JSON-serializable copy of `compute_tile_activation()` output."""
    return {k: v for k, v in act.items() if not k.startswith("_")}


def _import_single_reader(kit_dir: str, verda_dir: str = ""):
    for p in (verda_dir, kit_dir, "/work/w/speed2", "/work/opt5", "/work/w/v3kit/src"):
        if p and p not in sys.path and os.path.isdir(p):
            sys.path.insert(0, p)
    os.environ.setdefault("READER3", "/work/w/v3kit/reader-v3.pth")
    import both10  # type: ignore
    import both10_single_reader as sr  # type: ignore
    return both10, sr


def run_c2f_pipeline(
    sheets: Sequence[dict],
    *,
    out5_dir: str,
    out3_dir: str,
    inp_root: str = "",
    manifest_path: Optional[str] = None,
    w5: str = "/w/reader-v5.pt",
    kit_dir: str = "",
    verda_dir: str = "",
    thr_v3: float = DEFAULT_THR_V3,
    thr_v5_d0: float = DEFAULT_THR_V5_D0,
    halo_tiles: int = DEFAULT_HALO_TILES,
    v3_scope: str = DEFAULT_V3_SCOPE,
    min_px: int = DEFAULT_MIN_PX,
    dz_trigger: bool = False,
    dz_min_abs: float = DEFAULT_DZ_MIN_ABS,
    depths_off: Sequence[int] = DEFAULT_OFF_DEPTHS,
    layers_fn: Optional[Callable] = None,
    twins: bool = True,
    sixteen: bool = False,
    ct_block_size: int = 64,
    ct_pad_xy: int = 0,
    use_cache: bool = True,
    extra_manifest: Optional[dict] = None,
) -> dict:
    """Execute end-to-end 2-stage coarse-to-fine discovery screening on GPU.

    Each element of `sheets` is a dict:
      {
        "sheet_id": "PHerc0846A__piece0001",
        "files_by_depth": {-8: "/in/s/p_dm8.vol", -4: ..., 0: ..., 4: ..., 8: ...},
        # "shape_hw": [H_full, W_full]  (required when either dimension is not divisible by 4)
      }
    """
    all_depths = tuple(sorted({0, *depths_off}))
    for s in sheets:
        assert_not_sealed(s["sheet_id"])
        for d, f in s["files_by_depth"].items():
            assert_not_sealed(f)
            if int(d) not in all_depths:
                raise ValueError(f"Unexpected depth {d} in {s['sheet_id']}")
        for d in all_depths:
            if d not in s["files_by_depth"]:
                raise ValueError(f"Missing depth {d} in {s['sheet_id']}")

    os.makedirs(out5_dir, exist_ok=True)
    os.makedirs(out3_dir, exist_ok=True)

    B, SR = _import_single_reader(kit_dir=kit_dir, verda_dir=verda_dir)
    if not os.path.exists(w5) and os.path.exists("/work/w/reader-v5.pt"):
        w5 = "/work/w/reader-v5.pt"

    def _out_base(out_root: str, f: str, tag: str) -> str:
        return out_root + f[3:-4] + tag

    def _release_last():
        if hasattr(B.run, "last"):
            del B.run.last
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    t_total0 = time.perf_counter()

    # Stage 1a: Reader V3 across ALL 5 depths (100% coverage)
    files_v3_all = [s["files_by_depth"][d] for s in sheets for d in all_depths]
    t0 = time.perf_counter()
    res_v3 = SR.run(
        files_v3_all,
        inp_root,
        out5=None,
        out3=out3_dir,
        readers="v3",
        w5=w5,
        layers=layers_fn,
        twins=twins,
        sixteen=sixteen,
        both10_mod=B,
        kit_dir=kit_dir,
        use_cache=use_cache,
    )
    t_stage1_v3 = time.perf_counter() - t0
    _release_last()

    # Stage 1b: Reader V5 at depth = 0 (produces fwd/rev PNG + dz.npz)
    files_v5_d0 = [s["files_by_depth"][0] for s in sheets]
    t0 = time.perf_counter()
    res_v5_d0 = SR.run(
        files_v5_d0,
        inp_root,
        out5=out5_dir,
        out3=None,
        readers="v5",
        w5=w5,
        layers=layers_fn,
        twins=twins,
        sixteen=sixteen,
        both10_mod=B,
        kit_dir=kit_dir,
        use_cache=use_cache,
    )
    t_stage1_v5_d0 = time.perf_counter() - t0
    _release_last()

    # Stage 1 -> Stage 2 planning: build active tile sets & 64^3 CT block filters
    t0 = time.perf_counter()
    active_by_file: Dict[str, dict] = {}
    sheets_entries: List[dict] = []
    files_v5_off: List[str] = []

    for s in sheets:
        sid = s["sheet_id"]
        f_by_d = s["files_by_depth"]
        v3_maps: Dict[int, np.ndarray] = {}
        mask_q = None
        for d in all_depths:
            base3 = _out_base(out3_dir, f_by_d[d], B.TAG3)
            p3f, m3 = decode_both10_png(base3 + "fwd.png")
            p3r, _ = decode_both10_png(base3 + "rev.png")
            v3_maps[d] = np.maximum(p3f, p3r)
            if d == 0:
                mask_q = m3

        base5_0 = _out_base(out5_dir, f_by_d[0], B.TAG5)
        p5f0, m5_0 = decode_both10_png(base5_0 + "fwd.png")
        p5r0, _ = decode_both10_png(base5_0 + "rev.png")
        v5_d0_max = np.maximum(p5f0, p5r0)
        assert mask_q is not None
        mask_use = mask_q | m5_0
        hq, wq = mask_use.shape
        h_full, w_full = s.get("shape_hw", (hq * Q_SCALE, wq * Q_SCALE))
        dz_abs_d0 = load_dz_abs_max(base5_0 + "dz.npz", (hq, wq)) if dz_trigger else None

        depth_records: Dict[str, dict] = {}
        for d in depths_off:
            act = compute_tile_activation(
                v3_maps,
                v5_d0_max,
                mask_use,
                target_depth=int(d),
                thr_v3=thr_v3,
                thr_v5_d0=thr_v5_d0,
                halo_tiles=halo_tiles,
                v3_scope=v3_scope,
                min_px=min_px,
                dz_abs_d0=dz_abs_d0,
                dz_trigger=dz_trigger,
                dz_min_abs=dz_min_abs,
                h_full=h_full,
                w_full=w_full,
            )
            f_d = f_by_d[d]
            if f_d in active_by_file:
                raise ValueError(f"Duplicate off-depth input {f_d}")
            active_by_file[f_d] = {"active_yx": act["active_yx"], "shape_full": act["shape_full"]}
            files_v5_off.append(f_d)
            rec = strip_private_keys(act)
            rec["file"] = f_d
            rec["ct_blocks"] = filter_ct_blocks_for_active_tiles(
                act["active_yx"],
                (h_full, w_full),
                block_size=ct_block_size,
                pad_xy=ct_pad_xy,
            )
            depth_records[str(d)] = rec

        sheets_entries.append(
            {
                "sheet_id": sid,
                "shape_full": [int(h_full), int(w_full)],
                "shape_q": [int(hq), int(wq)],
                "files_by_depth": {str(k): v for k, v in sorted(f_by_d.items())},
                "depths": depth_records,
            }
        )
    t_plan = time.perf_counter() - t0

    # Stage 2: Targeted V5 ONLY at off-depths (-4, +4, -8, +8) on active tiles + halo
    leave_stats = C2FLeaveStats()
    leave_hook = make_c2f_leave_hook(
        active_by_file,
        by_coord=True,
        stats=leave_stats,
        allowed_sides=("V5 front", "V5 back"),
        strict_unknown_piece=True,
    )
    t0 = time.perf_counter()
    res_v5_off = SR.run(
        files_v5_off,
        inp_root,
        out5=out5_dir,
        out3=None,
        readers="v5",
        w5=w5,
        layers=layers_fn,
        leave=leave_hook,
        twins=twins,
        sixteen=sixteen,
        both10_mod=B,
        kit_dir=kit_dir,
        use_cache=use_cache,
    )
    t_stage2_v5_off = time.perf_counter() - t0
    _release_last()
    t_total = time.perf_counter() - t_total0

    wall_times = {
        "stage1_v3_all5_wall_s": round(t_stage1_v3, 4),
        "stage1_v3_all5_draw_s": res_v3.get("drawing"),
        "stage1_v5_d0_wall_s": round(t_stage1_v5_d0, 4),
        "stage1_v5_d0_draw_s": res_v5_d0.get("drawing"),
        "plan_cpu_s": round(t_plan, 4),
        "stage2_v5_off_wall_s": round(t_stage2_v5_off, 4),
        "stage2_v5_off_draw_s": res_v5_off.get("drawing"),
        "total_wall_s": round(t_total, 4),
        "total_draw_s": round(
            float(res_v3.get("drawing", 0))
            + float(res_v5_d0.get("drawing", 0))
            + float(res_v5_off.get("drawing", 0)),
            4,
        ),
    }

    manifest = build_screen_manifest(
        sheets_entries,
        thr_v3=thr_v3,
        thr_v5_d0=thr_v5_d0,
        halo_tiles=halo_tiles,
        v3_scope=v3_scope,
        min_px=min_px,
        dz_trigger=dz_trigger,
        dz_min_abs=dz_min_abs,
        depths_stage1_v3=all_depths,
        depths_stage1_v5=(0,),
        depths_stage2_v5=depths_off,
        wall_times=wall_times,
        kit_dir=kit_dir,
        extra={
            "leave_hook_stats": leave_stats.summary(),
            "stage1_v3_squares": res_v3.get("squares"),
            "stage1_v5_d0_squares": res_v5_d0.get("squares"),
            "stage2_v5_off_squares": res_v5_off.get("squares"),
            **(extra_manifest or {}),
        },
    )
    out_mpath = manifest_path or os.path.join(out5_dir, "SCREEN_MANIFEST.json")
    write_screen_manifest(out_mpath, manifest)
    return {"manifest_path": out_mpath, "manifest": manifest}


def _parse_sheet_depth(fname: str, ddir: str) -> Optional[Tuple[str, str, int]]:
    assert_not_sealed(fname)
    assert_not_sealed(ddir)
    base = fname.replace("__v5r1g__fwd.png", "")
    if "__" not in base:
        return None
    scroll, rest = base.split("__", 1)
    m = re.search(r"d([mp])(\d+)(?=_|$)", rest)
    if m:
        sgn = -1 if m.group(1) == "m" else 1
        return scroll, rest[: m.start()] + rest[m.end() :], sgn * int(m.group(2))
    m = re.search(r"d([+-])(\d+)(?=_|$)", rest)
    if m:
        sgn = -1 if m.group(1) == "-" else 1
        return scroll, rest[: m.start()] + rest[m.end() :], sgn * int(m.group(2))
    m = re.search(r"_s([+-])(\d+)(?=_|$)", rest)
    if m:
        sgn = -1 if m.group(1) == "-" else 1
        return scroll, rest[: m.start()] + "_s0" + rest[m.end() :], sgn * int(m.group(2))
    return scroll, rest, 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    groups: Dict[Tuple[str, str], Dict[int, tuple]] = collections.defaultdict(dict)
    for ddir in args.dirs:
        assert_not_sealed(ddir)
        p5_dir = os.path.join(args.maps_root, ddir)
        p3_dir = os.path.join(args.maps_root, "v3", ddir)
        if not os.path.isdir(p5_dir) or not os.path.isdir(p3_dir):
            continue
        for p5f in sorted(glob.glob(os.path.join(p5_dir, "*__v5r1g__fwd.png"))):
            bn = os.path.basename(p5f)
            if "1447" in bn.lower():
                continue
            pr = _parse_sheet_depth(bn, ddir)
            if pr is None or pr[2] not in DEFAULT_DEPTHS:
                continue
            p5r = p5f.replace("__fwd.png", "__rev.png")
            dzp = p5f.replace("__fwd.png", "__dz.npz")
            p3f = os.path.join(p3_dir, bn.replace("__v5r1g__fwd.png", "__v3g__fwd.png"))
            p3r = p3f.replace("__fwd.png", "__rev.png")
            if all(os.path.exists(x) for x in (p5f, p5r, dzp, p3f, p3r)):
                groups[(pr[0], pr[1])][pr[2]] = (ddir, p5f, p5r, dzp, p3f, p3r)

    complete = {k: v for k, v in groups.items() if all(d in v for d in DEFAULT_DEPTHS)}
    if not complete:
        raise RuntimeError(f"No complete 5-depth sheets found under {args.maps_root}")

    recs = []
    for (sc, sk), dmap in sorted(complete.items()):
        _, p5f0, p5r0, dzp0, p3f0, p3r0 = dmap[0]
        v5f0, m0 = decode_both10_png(p5f0)
        v5r0, _ = decode_both10_png(p5r0)
        v3f0, _ = decode_both10_png(p3f0)
        v3r0, _ = decode_both10_png(p3r0)
        hq, wq = v5f0.shape
        v5m0 = np.maximum(v5f0, v5r0)
        v3m = {0: np.maximum(v3f0, v3r0)}
        v5o = {}
        for d in DEFAULT_OFF_DEPTHS:
            _, p5f, p5r, _, p3f, p3r = dmap[d]
            a5f, _ = decode_both10_png(p5f)
            a5r, _ = decode_both10_png(p5r)
            a3f, _ = decode_both10_png(p3f)
            a3r, _ = decode_both10_png(p3r)
            v3m[d] = np.maximum(a3f, a3r)
            v5o[d] = np.maximum(a5f, a5r)
        dzabs = load_dz_abs_max(dzp0, (hq, wq))
        boxes, ys_f, xs_f = tile_boxes_quarter_res(hq, wq)
        ny, nx = len(ys_f), len(xs_f)
        ne = np.zeros((ny, nx), dtype=bool)
        tv5 = np.zeros((ny, nx), dtype=np.float32)
        tv3a = np.zeros((ny, nx), dtype=np.float32)
        tv3d = {d: np.zeros((ny, nx), dtype=np.float32) for d in DEFAULT_OFF_DEPTHS}
        tdz = np.zeros((ny, nx), dtype=np.float32)
        v3all = np.maximum.reduce([v3m[d] for d in DEFAULT_DEPTHS])
        dz_ge = dzabs >= args.dz_min_abs
        for ry, rx, y0, y1, x0, x1 in boxes:
            if not m0[y0:y1, x0:x1].any():
                continue
            ne[ry, rx] = True
            tv5[ry, rx] = v5m0[y0:y1, x0:x1].max()
            tv3a[ry, rx] = v3all[y0:y1, x0:x1].max()
            sub_dz = dz_ge[y0:y1, x0:x1]
            if sub_dz.any():
                tdz[ry, rx] = v5m0[y0:y1, x0:x1][sub_dz].max()
            for d in DEFAULT_OFF_DEPTHS:
                tv3d[d][ry, rx] = v3m[d][y0:y1, x0:x1].max()
        px_hi = {}
        for d in DEFAULT_OFF_DEPTHS:
            ys, xs = np.nonzero(v5o[d] >= 0.35)
            px_hi[d] = (ys, xs, v5o[d][ys, xs])
        recs.append((hq, wq, ny, nx, boxes, ne, tv5, tv3a, tv3d, tdz, px_hi, _overlaps(ne.shape, boxes)))

    rows = []
    c3_r = float(args.c3_c5_ratio)
    for scope in ("depth", "all5"):
        for halo in args.halos:
            for thr in args.thresholds:
                tot_ne = sk_ne = tot_all = sk_all = tf = hf = ts = hs = 0
                mm = 0.0
                for hq, wq, ny, nx, boxes, ne, tv5, tv3a, tv3d, tdz, px_hi, overlaps in recs:
                    for d in DEFAULT_OFF_DEPTHS:
                        t3 = tv3a if scope == "all5" else tv3d[d]
                        trig = (t3 >= thr) | (tv5 >= thr)
                        if args.dz_trigger:
                            trig |= tdz >= (thr * 0.5)
                        trig &= ne
                        act = dilate_grid(trig, halo, overlaps=overlaps)
                        tot_ne += int(ne.sum())
                        sk_ne += int((ne & ~act).sum())
                        tot_all += ny * nx
                        sk_all += ny * nx - int(act.sum())
                        ys, xs, vs = px_hi[d]
                        tf += len(vs)
                        ts += int((vs >= 0.50).sum())
                        if act.all():
                            hf += len(vs)
                            hs += int((vs >= 0.50).sum())
                            continue
                        if len(vs):
                            ap = np.zeros((hq, wq), dtype=bool)
                            for ry, rx, y0, y1, x0, x1 in boxes:
                                if act[ry, rx]:
                                    ap[y0:y1, x0:x1] = True
                            cov = ap[ys, xs]
                            hf += int(cov.sum())
                            hs += int(cov[vs >= 0.50].sum())
                            if (~cov).any():
                                mm = max(mm, float(vs[~cov].max()))
                keep = 1.0 - (sk_ne / tot_ne if tot_ne else 0.0)
                sp_both = (5.0 * (1.0 + c3_r)) / (5.0 * c3_r + 1.0 + 4.0 * keep)
                rows.append({
                    "v3_scope": scope,
                    "thr": thr,
                    "halo_tiles": halo,
                    "recall_035_pct": round(100.0 * hf / tf, 4) if tf else 100.0,
                    "missed_035_px": int(tf - hf),
                    "recall_050_pct": round(100.0 * hs / ts, 4) if ts else 100.0,
                    "missed_050_px": int(ts - hs),
                    "max_missed_v5_prob": round(mm, 4),
                    "skip_nonempty_pct": round(100.0 * sk_ne / tot_ne, 3) if tot_ne else 0.0,
                    "skip_total_pct": round(100.0 * sk_all / tot_all, 3) if tot_all else 0.0,
                    "projected_speedup_vs_both_x": round(sp_both, 3),
                })

    out = {"sheets": len(recs), "c3_c5_ratio": c3_r, "rows": rows}
    if args.out:
        write_screen_manifest(args.out, out)
    print(json.dumps(out, indent=2))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """CPU-only planning from Stage 1 V3-all5 + V5-d0 PNGs (and optional dz.npz)."""
    assert_not_sealed(args.sheet_id)
    v3_maps: Dict[int, np.ndarray] = {}
    mask_q = None
    for spec in args.v3_fwd:
        d_s, path = spec.split("=", 1)
        d = int(d_s)
        assert_not_sealed(path)
        pf, mf = decode_both10_png(path)
        pr_path = path.replace("__fwd.png", "__rev.png")
        pr, _ = decode_both10_png(pr_path) if os.path.exists(pr_path) else (np.zeros_like(pf), mf)
        v3_maps[d] = np.maximum(pf, pr)
        if d == 0 or mask_q is None:
            mask_q = mf
    assert_not_sealed(args.v5_d0_fwd)
    p5f, m5 = decode_both10_png(args.v5_d0_fwd)
    p5r_path = args.v5_d0_fwd.replace("__fwd.png", "__rev.png")
    p5r, _ = decode_both10_png(p5r_path) if os.path.exists(p5r_path) else (np.zeros_like(p5f), m5)
    v5_d0_max = np.maximum(p5f, p5r)
    mask_use = (mask_q | m5) if mask_q is not None else m5
    hq, wq = mask_use.shape
    if (args.height is None) != (args.width is None):
        raise ValueError("Provide both --height and --width, or omit both")
    h_full, w_full = (args.height, args.width) if args.height is not None else (hq * Q_SCALE, wq * Q_SCALE)
    dz_abs = None
    if args.dz_trigger and args.v5_d0_dz:
        dz_abs = load_dz_abs_max(args.v5_d0_dz, (hq, wq))

    preset = PRESETS[args.preset] if args.preset else {}
    thr_v3 = args.thr_v3 if args.thr_v3 is not None else preset.get("thr_v3", DEFAULT_THR_V3)
    thr_v5 = args.thr_v5_d0 if args.thr_v5_d0 is not None else preset.get("thr_v5_d0", DEFAULT_THR_V5_D0)
    halo = args.halo_tiles if args.halo_tiles is not None else preset.get("halo_tiles", DEFAULT_HALO_TILES)
    scope = args.v3_scope if args.v3_scope is not None else preset.get("v3_scope", DEFAULT_V3_SCOPE)
    min_px = args.min_px if args.min_px is not None else preset.get("min_px", DEFAULT_MIN_PX)
    dz_tr = args.dz_trigger or preset.get("dz_trigger", False)

    depth_recs = {}
    for d in args.off_depths:
        act = compute_tile_activation(
            v3_maps,
            v5_d0_max,
            mask_use,
            target_depth=int(d),
            thr_v3=thr_v3,
            thr_v5_d0=thr_v5,
            halo_tiles=halo,
            v3_scope=scope,
            min_px=min_px,
            dz_abs_d0=dz_abs,
            dz_trigger=dz_tr,
            dz_min_abs=args.dz_min_abs,
            h_full=h_full,
            w_full=w_full,
        )
        rec = strip_private_keys(act)
        rec["ct_blocks"] = filter_ct_blocks_for_active_tiles(
            act["active_yx"], (h_full, w_full), block_size=args.ct_block_size
        )
        depth_recs[str(d)] = rec

    manifest = build_screen_manifest(
        [{"sheet_id": args.sheet_id, "shape_full": [h_full, w_full], "shape_q": [hq, wq], "depths": depth_recs}],
        thr_v3=thr_v3,
        thr_v5_d0=thr_v5,
        halo_tiles=halo,
        v3_scope=scope,
        min_px=min_px,
        dz_trigger=dz_tr,
        dz_min_abs=args.dz_min_abs,
        depths_stage2_v5=args.off_depths,
    )
    write_screen_manifest(args.out, manifest)
    print(json.dumps(manifest["summary"], indent=2))
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    """Fast deterministic unit tests (CPU-only, zero external side effects)."""
    # 1. Seal guard checks
    for bad in ("PHerc1447_foo", "pherc1447", "sheet_1447_d0", "cube_01744_02000_04560"):
        try:
            assert_not_sealed(bad)
            raise AssertionError(f"Seal guard failed to reject {bad}")
        except SealViolationError:
            pass
    for good in ("PHerc0846A__j01", "PHerc1592p__s0", "PHerc0525__d0", "PHerc0332__j01"):
        assert_not_sealed(good)

    # 2. Grid math & halo diff==0 guarantee on synthetic sparse sheet (1536x1536 full -> 384x384 q)
    hq, wq = 384, 384
    mask = np.ones((hq, wq), dtype=bool)
    v5_d0 = np.zeros((hq, wq), dtype=np.float32)
    v3_maps = {d: np.zeros((hq, wq), dtype=np.float32) for d in DEFAULT_DEPTHS}
    # Place a single faint ink dot inside tile (2, 2)
    v3_maps[-4][120:124, 120:124] = 0.40
    act = compute_tile_activation(
        v3_maps, v5_d0, mask, target_depth=-4, thr_v3=0.30, thr_v5_d0=0.30, halo_tiles=1, v3_scope="depth"
    )
    assert act["core_triggered_tiles"] >= 1
    assert act["active_tiles"] > act["core_triggered_tiles"]
    # With halo=1, every core-triggered tile MUST be in diff_zero_guaranteed!
    core_set = {tuple(x) for x in act["core_yx"]}
    dz_set = {tuple(x) for x in act["diff_zero_guaranteed_yx"]}
    assert core_set.issubset(dz_set), f"Core tiles missing from diff_zero set: {core_set - dz_set}"

    # Verify exact quarter-res diff==0 pixel mask covers 100% of core tile pixels
    px_dz = compute_exact_diff_zero_pixel_mask(act["_active_grid"], act["_nonempty_grid"], hq * 4, wq * 4)
    for y, x in act["core_yx"]:
        assert px_dz[y // 4 : (y + 384) // 4, x // 4 : (x + 384) // 4].all()

    # 3. `make_c2f_leave_hook` contract check (including Small window safety)
    class _FakeSide:
        def __init__(self, yx):
            self.yx = np.array(yx, dtype=np.int32).reshape(-1, 2)

    stats = C2FLeaveStats()
    hook = make_c2f_leave_hook({"/in/a.vol": act}, stats=stats)
    skip = hook("/in/a.vol", "V5 front", _FakeSide(act["_yx_all"]))
    assert len(skip) == act["total_tiles"] - act["active_tiles"]
    assert all(v is None for v in skip.values())
    assert hook("/in/a.vol", "V3 front", _FakeSide(act["_yx_all"])) == {}
    assert hook("/in/a.vol", "V5 front", _FakeSide([])) == {}

    # 4. 64^3 CT block filtering check
    blk = filter_ct_blocks_for_active_tiles(act["active_yx"], (hq * 4, wq * 4), block_size=64)
    assert 0 < blk["active_blocks_2d_count"] < blk["total_blocks_2d"]

    # 5. Atomic SCREEN_MANIFEST.json write/read check
    with tempfile.TemporaryDirectory(prefix="c2f_selftest_") as td:
        mp = os.path.join(td, "SCREEN_MANIFEST.json")
        m = build_screen_manifest(
            [{"sheet_id": "PHerc0846A__selftest", "depths": {"-4": strip_private_keys(act)}}],
            thr_v3=0.30, thr_v5_d0=0.30, halo_tiles=1,
        )
        write_screen_manifest(mp, m)
        loaded = json.load(open(mp, encoding="utf-8"))
        assert loaded["mode"] == MODE_ID
        assert "SCREENED-NEGATIVE" in loaded["negative_evidence_note"]
        assert loaded["thresholds"]["halo_tiles"] == 1
        assert loaded["summary"]["offdepth_skipped_nonempty_tiles"] == act["skipped_nonempty_tiles"]

    print(json.dumps({"self_test": "PASS", "core": act["core_triggered_tiles"], "active": act["active_tiles"], "total": act["total_tiles"], "ct_skip_pct": blk["skipped_blocks_2d_pct"]}))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    preset = PRESETS[args.preset] if args.preset else {}
    thr_v3 = args.thr_v3 if args.thr_v3 is not None else preset.get("thr_v3", DEFAULT_THR_V3)
    thr_v5 = args.thr_v5_d0 if args.thr_v5_d0 is not None else preset.get("thr_v5_d0", DEFAULT_THR_V5_D0)
    halo = args.halo_tiles if args.halo_tiles is not None else preset.get("halo_tiles", DEFAULT_HALO_TILES)
    scope = args.v3_scope if args.v3_scope is not None else preset.get("v3_scope", DEFAULT_V3_SCOPE)
    min_px = args.min_px if args.min_px is not None else preset.get("min_px", DEFAULT_MIN_PX)
    dz_tr = args.dz_trigger or preset.get("dz_trigger", False)

    sheets = json.load(open(args.sheets_json, encoding="utf-8"))
    norm_sheets = []
    for s in sheets:
        norm_sheets.append({
            "sheet_id": s["sheet_id"],
            "files_by_depth": {int(k): v for k, v in s["files_by_depth"].items()},
            **({"shape_hw": s["shape_hw"]} if "shape_hw" in s else {}),
        })

    out = run_c2f_pipeline(
        norm_sheets,
        out5_dir=args.out5,
        out3_dir=args.out3,
        inp_root=args.inp,
        manifest_path=args.manifest,
        w5=args.w5,
        kit_dir=args.kit_dir,
        verda_dir=args.verda_dir,
        thr_v3=thr_v3,
        thr_v5_d0=thr_v5,
        halo_tiles=halo,
        v3_scope=scope,
        min_px=min_px,
        dz_trigger=dz_tr,
        dz_min_abs=args.dz_min_abs,
        depths_off=args.off_depths,
        twins=not args.no_twins,
        sixteen=args.sixteen,
        ct_block_size=args.ct_block_size,
        ct_pad_xy=args.ct_pad_xy,
    )
    print(json.dumps({"manifest_path": out["manifest_path"], "summary": out["manifest"]["summary"], "wall_times_s": out["manifest"].get("wall_times_s")}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Coarse-to-Fine 5-depth Discovery Screener (coarse_to_fine_discovery_v1)")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("self-test", help="Run fast CPU-only unit checks")
    ps.set_defaults(func=cmd_self_test)

    pc = sub.add_parser("calibrate", help="Sweep thresholds on real 5-depth public V3+V5+dz maps")
    pc.add_argument("--maps-root", default=os.environ.get("VESUVIUS_MAPS_ROOT", "/work/maps15"))
    pc.add_argument("--dirs", nargs="+", required=True)
    pc.add_argument("--thresholds", nargs="+", type=float, default=[0.01, 0.02, 0.03, 0.05, 0.08, 0.25, 0.30, 0.32, 0.35, 0.40])
    pc.add_argument("--halos", nargs="+", type=int, default=[0, 1])
    pc.add_argument("--dz-trigger", action="store_true")
    pc.add_argument("--dz-min-abs", type=float, default=DEFAULT_DZ_MIN_ABS)
    pc.add_argument("--c3-c5-ratio", type=float, default=0.25)
    pc.add_argument("--out", default=None)
    pc.set_defaults(func=cmd_calibrate)

    pp = sub.add_parser("plan", help="CPU-only tile & 64^3 CT block planning from Stage 1 PNGs")
    pp.add_argument("--sheet-id", required=True)
    pp.add_argument("--v3-fwd", nargs="+", required=True, help="depth=path entries (e.g. -8=/path.png 0=/path.png)")
    pp.add_argument("--v5-d0-fwd", required=True)
    pp.add_argument("--v5-d0-dz", default=None)
    pp.add_argument("--off-depths", nargs="+", type=int, default=list(DEFAULT_OFF_DEPTHS))
    pp.add_argument("--preset", choices=sorted(PRESETS), default=None)
    pp.add_argument("--thr-v3", type=float, default=None)
    pp.add_argument("--thr-v5-d0", type=float, default=None)
    pp.add_argument("--halo-tiles", type=int, default=None)
    pp.add_argument("--v3-scope", choices=("depth", "all5"), default=None)
    pp.add_argument("--min-px", type=int, default=None)
    pp.add_argument("--dz-trigger", action="store_true")
    pp.add_argument("--dz-min-abs", type=float, default=DEFAULT_DZ_MIN_ABS)
    pp.add_argument("--height", type=int, default=None)
    pp.add_argument("--width", type=int, default=None)
    pp.add_argument("--ct-block-size", type=int, default=64)
    pp.add_argument("--out", required=True)
    pp.set_defaults(func=cmd_plan)

    pr = sub.add_parser("run", help="Run full 2-stage coarse-to-fine pipeline on GPU")
    pr.add_argument("--sheets-json", required=True)
    pr.add_argument("--inp", default="")
    pr.add_argument("--out5", required=True)
    pr.add_argument("--out3", required=True)
    pr.add_argument("--manifest", default=None)
    pr.add_argument("--w5", default="/w/reader-v5.pt")
    pr.add_argument("--kit-dir", default=os.environ.get("FAST_INK_MAPS_KIT_DIR", ""))
    pr.add_argument("--verda-dir", default=os.environ.get("FAST_INK_MAPS_VERDA_DIR", ""))
    pr.add_argument("--off-depths", nargs="+", type=int, default=list(DEFAULT_OFF_DEPTHS))
    pr.add_argument("--preset", choices=sorted(PRESETS), default=None)
    pr.add_argument("--thr-v3", type=float, default=None)
    pr.add_argument("--thr-v5-d0", type=float, default=None)
    pr.add_argument("--halo-tiles", type=int, default=None)
    pr.add_argument("--v3-scope", choices=("depth", "all5"), default=None)
    pr.add_argument("--min-px", type=int, default=None)
    pr.add_argument("--dz-trigger", action="store_true")
    pr.add_argument("--dz-min-abs", type=float, default=DEFAULT_DZ_MIN_ABS)
    pr.add_argument("--ct-block-size", type=int, default=64)
    pr.add_argument("--ct-pad-xy", type=int, default=0)
    pr.add_argument("--no-twins", action="store_true")
    pr.add_argument("--sixteen", action="store_true")
    pr.set_defaults(func=cmd_run)
    return p


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
