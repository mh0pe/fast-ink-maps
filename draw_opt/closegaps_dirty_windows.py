#!/usr/bin/env python3
"""closegaps_dirty_windows.py: Zero-error incremental re-draw window filter for closegaps outputs.

Mirrors cardcut.py Sheet.windows(size=4224, step=3840, um=9.596), named_windows(),
Cutter.plan() grid slicing, and normals() 1-cell central-difference stencil exactly
(matching runner200.py without requiring torch or cardcut.so).

Usage:
  closegaps_dirty_windows.py <closed_dir> --mode list|filter
      [--out summary.json] [--requests in.json --out-requests dirty.json]
      [--size 4224] [--step 3840] [--um 9.596] [--min-dim 384] [--no-halo]
"""
import argparse
import collections
import glob
import json
import os
import sys
import numpy as np


def sheet_windows(ok: np.ndarray, size: int = 4224, step: int = 3840, um: float = 9.596):
    """Exact mirror of cardcut.py Sheet.windows(size=4224, step=3840, um=9.596)."""
    H, W = (int((k - 1) * 8.0) for k in ok.shape)
    J = []
    area_factor = (8.0 * um * 1e-4) ** 2
    for y in range(0, max(1, H - 384), step):
        for x in range(0, max(1, W - 384), step):
            h, w = min(size, H - y), min(size, W - x)
            q = ok[int(y / 8.0):int((y + h) / 8.0) + 1, int(x / 8.0):int((x + w) / 8.0) + 1]
            if q.sum() * area_factor < 0.1:
                continue
            yy, xx = np.nonzero(q)
            y0 = y + int(max(0, yy.min() - 2) * 8.0)
            x0 = x + int(max(0, xx.min() - 2) * 8.0)
            h1 = min(size, int((yy.max() + 3) * 8.0), H - y)
            w1 = min(size, int((xx.max() + 3) * 8.0), W - x)
            y0 -= y0 % 4
            x0 -= x0 % 4
            J.append((y0, x0, min(size, y + h1 - y0), min(size, x + w1 - x0)))
    return J


def named_windows(windows):
    """Exact mirror of cardcut.py named_windows(windows)."""
    groups = collections.defaultdict(list)
    for window in windows:
        groups[tuple(window[:2])].append(window)
    for origin, group in groups.items():
        largest = max(group, key=lambda w: w[2] * w[3])
        if any(h > largest[2] or w > largest[3] for _, _, h, w in group):
            raise ValueError(f"no single crop covers all windows at {origin}: {group}")
        yield largest, len(group)


def runner_once(windows):
    """Exact mirror of runner200.py once(W)."""
    d = {}
    for w in windows:
        k = w[:2]
        if k not in d or w[2] * w[3] > d[k][2] * d[k][3]:
            d[k] = w
    return list(d.values())


def window_grid_bounds(win, gh: int, gw: int, halo: int = 1):
    """Return (gy0, gy1, gx0, gx1) in 8-voxel grid coords matching Cutter.plan() + optional normal halo."""
    y0, x0, h, w = win
    gy0 = max(0, (y0 >> 3) - halo)
    gx0 = max(0, (x0 >> 3) - halo)
    gy1 = min(gh, ((y0 + h - 1) >> 3) + 2 + halo)
    gx1 = min(gw, ((x0 + w - 1) >> 3) + 2 + halo)
    return gy0, gy1, gx0, gx1


def classify_sheet(npz_path: str, size: int = 4224, step: int = 3840, um: float = 9.596,
                   min_dim: int = 384, halo: int = 1, explicit_box=None):
    """Classify all windows of a closed *_pos.npz file as dirty vs clean."""
    with np.load(npz_path) as z:
        if "filled" not in z.files:
            raise ValueError(f"{npz_path} is missing 'filled' mask")
        filled = np.asarray(z["filled"], dtype=bool)
        if "yx" in z.files:
            ok = (z["yx"] > 0).all(axis=-1)
        else:
            ok = filled.copy()

    gh, gw = filled.shape
    if explicit_box is not None:
        raw_wins = [tuple(int(v) for v in explicit_box)]
        wins = raw_wins
        skipped_small = 0
    else:
        raw_wins = [w for w, _ in named_windows(sheet_windows(ok, size=size, step=step, um=um))]
        wins = []
        skipped_small = 0
        for w in raw_wins:
            if min(w[2], w[3]) < min_dim:
                skipped_small += 1
                continue
            wins.append(w)

    dirty = []
    clean = []
    clean_filled_px = 0
    covered = np.zeros_like(filled, dtype=bool)
    direct_dirty_count = 0

    for w in wins:
        sy0, sy1, sx0, sx1 = window_grid_bounds(w, gh, gw, halo=0)
        hy0, hy1, hx0, hx1 = window_grid_bounds(w, gh, gw, halo=halo)
        sub_strict = filled[sy0:sy1, sx0:sx1]
        sub_halo = filled[hy0:hy1, hx0:hx1]
        n_strict = int(sub_strict.sum())
        n_halo = int(sub_halo.sum())
        if n_strict > 0:
            direct_dirty_count += 1
        rec = {
            "box": [int(w[0]), int(w[1]), int(w[2]), int(w[3])],
            "grid_strict": [int(sy0), int(sy1), int(sx0), int(sx1)],
            "grid_checked": [int(hy0), int(hy1), int(hx0), int(hx1)],
            "filled_px_strict": n_strict,
            "filled_px_checked": n_halo,
        }
        if n_halo > 0:
            dirty.append(rec)
            covered[hy0:hy1, hx0:hx1] |= True
        else:
            clean.append(rec)
            clean_filled_px += n_halo

    total_filled = int(filled.sum())
    covered_filled = int((filled & covered).sum())
    uncovered_filled = total_filled - covered_filled
    return {
        "file": os.path.basename(npz_path),
        "path": npz_path,
        "grid_shape": [int(gh), int(gw)],
        "total_windows": len(wins),
        "skipped_small_windows": skipped_small,
        "dirty_windows": len(dirty),
        "dirty_windows_strict_no_halo": direct_dirty_count,
        "clean_windows": len(clean),
        "total_filled_px": total_filled,
        "covered_filled_px": covered_filled,
        "uncovered_filled_px": uncovered_filled,
        "clean_window_filled_px": clean_filled_px,
        "dirty": dirty,
        "clean": clean,
    }


def scan_dir(closed_dir: str, size: int = 4224, step: int = 3840, um: float = 9.596,
             min_dim: int = 384, halo: int = 1):
    paths = sorted(glob.glob(os.path.join(closed_dir, "*_pos.npz")))
    sheets = []
    tot_w = tot_d = tot_c = tot_d_strict = tot_skip = 0
    tot_fp = tot_cov = tot_uncov = tot_fn = 0
    for p in paths:
        r = classify_sheet(p, size=size, step=step, um=um, min_dim=min_dim, halo=halo)
        sheets.append(r)
        tot_w += r["total_windows"]
        tot_d += r["dirty_windows"]
        tot_d_strict += r["dirty_windows_strict_no_halo"]
        tot_c += r["clean_windows"]
        tot_skip += r["skipped_small_windows"]
        tot_fp += r["total_filled_px"]
        tot_cov += r["covered_filled_px"]
        tot_uncov += r["uncovered_filled_px"]
        tot_fn += r["clean_window_filled_px"]
    reduction = (tot_w / tot_d) if tot_d > 0 else None
    return {
        "closed_dir": closed_dir,
        "params": {
            "size": size,
            "step": step,
            "um": um,
            "min_dim": min_dim,
            "halo_grid_cells": halo,
        },
        "num_sheets": len(sheets),
        "total_windows": tot_w,
        "skipped_small_windows": tot_skip,
        "dirty_windows": tot_d,
        "dirty_windows_strict_no_halo": tot_d_strict,
        "clean_windows": tot_c,
        "draw_reduction_x": round(reduction, 4) if reduction is not None else None,
        "all_clean": (tot_d == 0),
        "total_filled_px": tot_fp,
        "covered_filled_px": tot_cov,
        "uncovered_filled_px": tot_uncov,
        "false_negatives_clean_filled_px": tot_fn,
        "sheets": sheets,
    }


def filter_requests(req_path: str, closed_dir: str, size: int, step: int, um: float,
                    min_dim: int, halo: int, cache=None):
    with open(req_path, "r") as fh:
        data = json.load(fh)
    is_dict = isinstance(data, dict)
    items = data["items"] if is_dict else data

    by_base = {os.path.basename(p): p for p in glob.glob(os.path.join(closed_dir, "*_pos.npz"))}
    new_items = []
    tot_in_win = 0
    tot_out_win = 0
    unmatched = []

    for it in items:
        if it.get("kind", "sheet") != "sheet":
            new_items.append(it)
            continue
        src = it.get("src", "")
        base = os.path.basename(src)
        closed_path = by_base.get(base)
        if closed_path is None and os.path.exists(src):
            closed_path = src
        if closed_path is None:
            unmatched.append(src)
            new_items.append(it)
            continue
        explicit_box = it.get("box")
        if explicit_box is None and cache is not None and closed_path in cache:
            r = cache[closed_path]
        else:
            r = classify_sheet(closed_path, size=size, step=step, um=um, min_dim=min_dim,
                               halo=halo, explicit_box=explicit_box)
        tot_in_win += r["total_windows"]
        tot_out_win += r["dirty_windows"]
        for d in r["dirty"]:
            it_copy = dict(it)
            it_copy["src"] = closed_path
            it_copy["box"] = d["box"]
            new_items.append(it_copy)

    if is_dict:
        out_obj = dict(data)
        out_obj["items"] = new_items
        out_obj["dirty_filter"] = {
            "total_input_windows": tot_in_win,
            "dirty_output_windows": tot_out_win,
            "clean_skipped_windows": tot_in_win - tot_out_win,
            "unmatched_sources": unmatched,
            "halo_grid_cells": halo,
        }
    else:
        out_obj = new_items
    return out_obj, {
        "total_input_windows": tot_in_win,
        "dirty_output_windows": tot_out_win,
        "clean_skipped_windows": tot_in_win - tot_out_win,
        "unmatched_sources": unmatched,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Incremental re-draw dirty-window filter for closegaps outputs.")
    ap.add_argument("closed_dir", help="Directory containing closegaps *_pos.npz outputs")
    ap.add_argument("--mode", choices=["list", "filter"], default="list")
    ap.add_argument("--out", default=None, help="Output JSON path for summary")
    ap.add_argument("--requests", default=None, help="Input runner200.py request JSON")
    ap.add_argument("--out-requests", default=None, help="Output filtered dirty request JSON")
    ap.add_argument("--size", type=int, default=4224)
    ap.add_argument("--step", type=int, default=3840)
    ap.add_argument("--um", type=float, default=9.596)
    ap.add_argument("--min-dim", type=int, default=384)
    ap.add_argument("--no-halo", action="store_true", help="Disable 1-cell normal-stencil halo check")
    args = ap.parse_args(argv)

    halo = 0 if args.no_halo else 1
    summary = scan_dir(args.closed_dir, size=args.size, step=args.step, um=args.um,
                       min_dim=args.min_dim, halo=halo)

    if args.mode == "filter" and args.requests:
        cache = {s["path"]: s for s in summary["sheets"]}
        out_req, req_stats = filter_requests(
            args.requests, args.closed_dir,
            size=args.size, step=args.step, um=args.um,
            min_dim=args.min_dim, halo=halo, cache=cache,
        )
        summary["requests_filter"] = req_stats
        if args.out_requests:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_requests)), exist_ok=True)
            with open(args.out_requests, "w") as fh:
                json.dump(out_req, fh, indent=2)
        elif not args.out:
            print(json.dumps(out_req, indent=2))
            return 0

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(summary, fh, indent=2)
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
