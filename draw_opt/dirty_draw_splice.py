#!/usr/bin/env python3
"""dirty_draw_splice.py: Exact incremental redraw & byte-for-byte tar splicer.

Wraps closegaps_dirty_windows.py (verified SHA-256 recorded in output)
to:
  1. Classify clean vs dirty windows for post-closegaps *_pos.npz sheets, taking the
     exact union of:
       - closegaps_dirty_windows.py dirty windows (from the `filled` mask + 1-cell
         normal-difference stencil halo), AND
       - any direct coordinate/mask diff (yx, dz, z, ok) or window-box mismatch
         when --old-sheets is provided.
  2. Emit a minimal runner200.py / cardcut request JSON containing ONLY dirty windows.
  3. After dirty windows are drawn, splice unchanged windows byte-for-byte from
     --old-maps-tar and newly drawn dirty windows byte-for-byte from --dirty-maps-tar
     into an uncompressed deterministic --out-tar (atomic .part + os.replace).
  4. Verify:
       - 100% expected window/file completeness (zero missing, zero duplicate, zero extra),
       - all 4 required PNG channels decode cleanly and are non-empty (bad=0),
       - exact SHA-256 manifest JSON emitted alongside --out-tar.

Usage:
  # Plan / emit dirty-only request manifest:
  dirty_draw_splice.py --old-sheets OLD_DIR --new-sheets NEW_DIR \
      --out-requests dirty.json --out-summary summary.json --dry-run

  # Splice unchanged + dirty drawn maps into final verified tar:
  dirty_draw_splice.py --old-sheets OLD_DIR --new-sheets NEW_DIR \
      --old-maps-tar old_maps.tar --dirty-maps-tar dirty_maps.tar \
      --out-tar final_maps.tar --splice-only
"""
import argparse
import concurrent.futures
import glob
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (_HERE,):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

import closegaps_dirty_windows as cdw  # noqa: E402

REQUIRED_PNG_CHANNELS = ("v5_fwd", "v5_rev", "v3_fwd", "v3_rev")
OPTIONAL_CHANNELS = ("v5_dz",)

CHANNEL_SUFFIX = {
    "v5_fwd": "__v5r1g__fwd.png",
    "v5_rev": "__v5r1g__rev.png",
    "v3_fwd": "__v3g__fwd.png",
    "v3_rev": "__v3g__rev.png",
    "v5_dz": "__v5r1g__dz.npz",
}

_SUFFIX_TO_CHANNEL = {v: k for k, v in CHANNEL_SUFFIX.items()}
_MAP_RE = re.compile(
    r"^(?P<prefix>.*?/?)(?P<key>[^/]+?)(?P<suffix>__(?:v5r1g__(?:fwd|rev)\.png|v3g__(?:fwd|rev)\.png|v5r1g__dz\.npz))$"
)
_SHEET_NAME_RE = re.compile(r"^(?P<scroll>PHerc[A-Za-z0-9]+)_(?P<name>j\d+)(?:_[^_]+)*_pos\.npz$")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def parse_scroll_and_name(filename: str, scroll_override: Optional[str] = None) -> Tuple[str, str]:
    base = os.path.basename(filename)
    m = _SHEET_NAME_RE.match(base)
    if m:
        return scroll_override or m.group("scroll"), m.group("name")
    stem = base[:-8] if base.endswith("_pos.npz") else os.path.splitext(base)[0]
    if "_" in stem:
        sc, nm = stem.split("_", 1)
        return scroll_override or sc, nm
    return scroll_override or "UNKNOWN", stem


def window_key(scroll: str, name: str, box: List[int], shift: int = 0) -> str:
    y0, x0 = int(box[0]), int(box[1])
    if shift == 0:
        return f"{scroll}__{name}_y{y0:05d}_x{x0:05d}"
    tag = f"dp{shift}" if shift > 0 else f"dm{-shift}"
    return f"{scroll}__{name}{tag}_y{y0:05d}_x{x0:05d}"


def _ok_mask_from_npz(z) -> np.ndarray:
    if "yx" in z.files:
        return (z["yx"] > 0).all(axis=-1)
    if "filled" in z.files:
        return np.asarray(z["filled"], dtype=bool)
    raise ValueError("NPZ is missing both 'yx' and 'filled'")


def _compute_exact_diff_mask(old_path: str, new_path: str) -> Tuple[Optional[np.ndarray], List[Tuple[int, int, int, int]], bool, str]:
    """Compare old and new *_pos.npz byte-level arrays.

    Returns (diff_mask_or_None_if_full_sheet_dirty, old_raw_boxes_list, ok_exact_match, reason).
    """
    with np.load(old_path) as zo, np.load(new_path) as zn:
        old_ok = _ok_mask_from_npz(zo)
        new_ok = _ok_mask_from_npz(zn)
        if old_ok.shape != new_ok.shape:
            return None, [], False, "shape_changed"
        diff = old_ok != new_ok
        if "yx" in zo.files and "yx" in zn.files:
            if zo["yx"].shape != zn["yx"].shape:
                return None, [], False, "yx_shape_changed"
            diff |= (zo["yx"] != zn["yx"]).any(axis=-1)
        elif ("yx" in zo.files) != ("yx" in zn.files):
            return None, [], False, "yx_presence_changed"
        if "dz" in zo.files and "dz" in zn.files:
            if zo["dz"].shape != zn["dz"].shape:
                return None, [], False, "dz_shape_changed"
            diff |= zo["dz"] != zn["dz"]
        elif ("dz" in zo.files) != ("dz" in zn.files):
            return None, [], False, "dz_presence_changed"
        if "z" in zo.files and "z" in zn.files:
            if zo["z"].shape != zn["z"].shape:
                return None, [], False, "z_shape_changed"
            z_diff = zo["z"] != zn["z"]
            if z_diff.any():
                diff |= z_diff[:, None]
        elif ("z" in zo.files) != ("z" in zn.files):
            return None, [], False, "z_presence_changed"
        return diff, [], bool((~diff).all()), "compared"


def _windows_for_ok(ok: np.ndarray, size: int, step: int, um: float, min_dim: int):
    raw_wins = [w for w, _ in cdw.named_windows(cdw.sheet_windows(ok, size=size, step=step, um=um))]
    wins = []
    skipped = 0
    for w in raw_wins:
        if min(w[2], w[3]) < min_dim:
            skipped += 1
            continue
        wins.append(tuple(int(v) for v in w))
    return wins, skipped


def classify_sheet_exact(
    new_path: str,
    old_path: Optional[str],
    size: int = 4224,
    step: int = 3840,
    um: float = 9.596,
    min_dim: int = 384,
    halo: int = 1,
    explicit_box=None,
) -> dict:
    """Classify windows of a sheet using closegaps_dirty_windows.py + exact old-vs-new diff."""
    with np.load(new_path) as zn:
        has_filled = "filled" in zn.files
        new_ok = _ok_mask_from_npz(zn)
        gh, gw = new_ok.shape
        filled = np.asarray(zn["filled"], dtype=bool) if has_filled else np.zeros((gh, gw), dtype=bool)

    if has_filled:
        base_res = cdw.classify_sheet(
            new_path, size=size, step=step, um=um, min_dim=min_dim, halo=halo, explicit_box=explicit_box
        )
        cdw_dirty_boxes = {tuple(d["box"]) for d in base_res["dirty"]}
        all_wins = [tuple(d["box"]) for d in base_res["dirty"]] + [tuple(c["box"]) for c in base_res["clean"]]
        all_wins.sort()
        skipped_small = base_res["skipped_small_windows"]
        total_filled_px = base_res["total_filled_px"]
    else:
        if explicit_box is not None:
            all_wins = [tuple(int(v) for v in explicit_box)]
            skipped_small = 0
        else:
            all_wins, skipped_small = _windows_for_ok(new_ok, size=size, step=step, um=um, min_dim=min_dim)
        cdw_dirty_boxes = set()
        total_filled_px = 0

    full_dirty_reason = None
    diff_mask = None
    old_win_set = None
    if old_path is None:
        if not has_filled:
            full_dirty_reason = "no_old_sheet_and_no_filled_mask"
    elif not os.path.exists(old_path):
        full_dirty_reason = "new_sheet_not_in_old"
    else:
        diff_mask, _, _, cmp_reason = _compute_exact_diff_mask(old_path, new_path)
        if diff_mask is None:
            full_dirty_reason = cmp_reason
        else:
            with np.load(old_path) as zo:
                old_ok = _ok_mask_from_npz(zo)
            if explicit_box is not None:
                old_wins = [tuple(int(v) for v in explicit_box)]
            else:
                old_wins, _ = _windows_for_ok(old_ok, size=size, step=step, um=um, min_dim=min_dim)
            old_win_set = set(old_wins)

    # Combine filled mask and exact diff mask for reporting & zero-error check.
    union_change = filled.copy()
    if diff_mask is not None:
        union_change |= diff_mask

    dirty = []
    clean = []
    obsolete_old_boxes = []
    if old_win_set is not None:
        new_win_set = set(all_wins)
        obsolete_old_boxes = [list(b) for b in sorted(old_win_set - new_win_set)]

    covered = np.zeros((gh, gw), dtype=bool)
    for w in all_wins:
        sy0, sy1, sx0, sx1 = cdw.window_grid_bounds(w, gh, gw, halo=0)
        hy0, hy1, hx0, hx1 = cdw.window_grid_bounds(w, gh, gw, halo=halo)
        n_filled_strict = int(filled[sy0:sy1, sx0:sx1].sum())
        n_filled_halo = int(filled[hy0:hy1, hx0:hx1].sum())
        n_diff_halo = int(diff_mask[hy0:hy1, hx0:hx1].sum()) if diff_mask is not None else 0
        box_mismatch = (old_win_set is not None) and (w not in old_win_set)
        in_cdw_dirty = w in cdw_dirty_boxes

        reasons = []
        if full_dirty_reason is not None:
            reasons.append(full_dirty_reason)
        if in_cdw_dirty:
            reasons.append("cdw_filled")
        if n_diff_halo > 0:
            reasons.append("array_diff")
        if box_mismatch:
            reasons.append("window_box_changed")

        rec = {
            "box": [int(w[0]), int(w[1]), int(w[2]), int(w[3])],
            "grid_strict": [int(sy0), int(sy1), int(sx0), int(sx1)],
            "grid_checked": [int(hy0), int(hy1), int(hx0), int(hx1)],
            "filled_px_strict": n_filled_strict,
            "filled_px_checked": n_filled_halo,
            "diff_px_checked": n_diff_halo,
            "box_mismatch": bool(box_mismatch),
            "reasons": reasons,
        }
        if reasons:
            dirty.append(rec)
            covered[hy0:hy1, hx0:hx1] |= True
        else:
            clean.append(rec)

    total_change_px = int(union_change.sum())
    covered_change_px = int((union_change & covered).sum())
    uncovered_change_px = total_change_px - covered_change_px

    # Note: if a change is outside every window >= min_dim (e.g. tiny sliver skipped by runner200),
    # record it explicitly without marking it as a false negative on clean windows.
    clean_change_px = sum(
        int(union_change[c["grid_checked"][0]:c["grid_checked"][1], c["grid_checked"][2]:c["grid_checked"][3]].sum())
        for c in clean
    )

    return {
        "file": os.path.basename(new_path),
        "new_path": new_path,
        "old_path": old_path,
        "grid_shape": [int(gh), int(gw)],
        "has_filled": bool(has_filled),
        "full_dirty_reason": full_dirty_reason,
        "total_windows": len(all_wins),
        "skipped_small_windows": int(skipped_small),
        "dirty_windows": len(dirty),
        "clean_windows": len(clean),
        "obsolete_old_windows": len(obsolete_old_boxes),
        "obsolete_old_boxes": obsolete_old_boxes,
        "total_filled_px": int(total_filled_px),
        "total_changed_px": total_change_px,
        "covered_changed_px": covered_change_px,
        "uncovered_changed_px": uncovered_change_px,
        "clean_window_changed_px": int(clean_change_px),
        "dirty": dirty,
        "clean": clean,
    }


def _collect_sheet_plan(args):
    new_dir = os.path.abspath(args.new_sheets)
    old_dir = os.path.abspath(args.old_sheets) if args.old_sheets else None
    halo = 0 if args.no_halo else int(args.halo)

    new_paths = sorted(glob.glob(os.path.join(new_dir, "*_pos.npz")))
    if not new_paths:
        raise FileNotFoundError(f"No *_pos.npz files found in --new-sheets: {new_dir}")

    old_by_base = {}
    if old_dir is not None:
        if not os.path.isdir(old_dir):
            raise FileNotFoundError(f"--old-sheets directory not found: {old_dir}")
        for p in sorted(glob.glob(os.path.join(old_dir, "*_pos.npz"))):
            old_by_base[os.path.basename(p)] = p

    new_bases = {os.path.basename(p) for p in new_paths}
    removed_old = sorted(set(old_by_base.keys()) - new_bases)
    if removed_old and not args.allow_missing_old_sheets:
        raise ValueError(
            f"{len(removed_old)} sheet(s) in --old-sheets missing from --new-sheets "
            f"(pass --allow-missing-old-sheets to ignore): {removed_old[:5]}"
        )

    # Optional --requests gives authoritative (scroll, name, volume, out, shift) per sheet.
    req_meta_by_base = {}
    req_template = None
    if args.requests:
        with open(args.requests, "r") as fh:
            req_template = json.load(fh)
        items = req_template["items"] if isinstance(req_template, dict) else req_template
        for it in items:
            if it.get("kind", "sheet") != "sheet":
                continue
            b = os.path.basename(it.get("src", ""))
            if b:
                req_meta_by_base.setdefault(b, []).append(it)

    sheets = []
    dirty_items = []
    clean_entries = []
    dirty_entries = []

    tot_w = tot_d = tot_c = tot_skip = tot_obs = tot_clean_chg = 0

    for new_p in new_paths:
        base = os.path.basename(new_p)
        old_p = old_by_base.get(base) if old_dir is not None else None
        if old_dir is not None and old_p is None:
            # Mark brand-new sheet cleanly as full_dirty via non-existent sentinel path.
            old_p_arg = os.path.join(old_dir, base)
        else:
            old_p_arg = old_p

        metas = req_meta_by_base.get(base)
        if metas is None:
            sc, nm = parse_scroll_and_name(base, scroll_override=args.scroll)
            metas = [
                {
                    "kind": "sheet",
                    "scroll": sc,
                    "volume": args.volume,
                    "src": new_p,
                    "name": nm,
                    "out": args.out_name,
                    "shift": int(args.shift),
                }
            ]

        for meta in metas:
            explicit_box = meta.get("box")
            res = classify_sheet_exact(
                new_path=new_p,
                old_path=old_p_arg,
                size=args.size,
                step=args.step,
                um=args.um,
                min_dim=args.min_dim,
                halo=halo,
                explicit_box=explicit_box,
            )
            if res["clean_window_changed_px"] != 0:
                raise AssertionError(
                    f"Invariant violated on {base}: clean_window_changed_px={res['clean_window_changed_px']}"
                )
            sc = meta["scroll"]
            nm = meta["name"]
            shift = int(meta.get("shift", 0))
            res["scroll"] = sc
            res["name"] = nm
            res["shift"] = shift
            res["out"] = meta.get("out", args.out_name)

            for d in res["dirty"]:
                k = window_key(sc, nm, d["box"], shift=shift)
                d["key"] = k
                it = dict(meta)
                it["src"] = new_p
                it["box"] = d["box"]
                dirty_items.append(it)
                dirty_entries.append({"key": k, "sheet": base, "box": d["box"], "reasons": d["reasons"]})

            for c in res["clean"]:
                k = window_key(sc, nm, c["box"], shift=shift)
                c["key"] = k
                clean_entries.append({"key": k, "sheet": base, "box": c["box"]})

            sheets.append(res)
            tot_w += res["total_windows"]
            tot_d += res["dirty_windows"]
            tot_c += res["clean_windows"]
            tot_skip += res["skipped_small_windows"]
            tot_obs += res["obsolete_old_windows"]
            tot_clean_chg += res["clean_window_changed_px"]

    # Ensure zero duplicate window keys across plan.
    all_keys = [e["key"] for e in clean_entries] + [e["key"] for e in dirty_entries]
    if len(all_keys) != len(set(all_keys)):
        seen = set()
        dups = []
        for k in all_keys:
            if k in seen:
                dups.append(k)
            seen.add(k)
        raise ValueError(f"Duplicate window keys in plan: {dups[:10]}")

    reduction_x = (tot_w / tot_d) if tot_d > 0 else None
    plan = {
        "cdw_module": os.path.abspath(cdw.__file__),
        "cdw_sha256": sha256_file(os.path.abspath(cdw.__file__)),
        "old_sheets": old_dir,
        "new_sheets": new_dir,
        "params": {
            "size": args.size,
            "step": args.step,
            "um": args.um,
            "min_dim": args.min_dim,
            "halo_grid_cells": halo,
        },
        "num_sheets": len(sheets),
        "removed_old_sheets": removed_old,
        "total_windows": tot_w,
        "dirty_windows": tot_d,
        "clean_windows": tot_c,
        "skipped_small_windows": tot_skip,
        "obsolete_old_windows": tot_obs,
        "clean_window_changed_px": tot_clean_chg,
        "draw_reduction_x": round(reduction_x, 4) if reduction_x is not None else None,
        "pct_windows_reused": round(100.0 * tot_c / tot_w, 4) if tot_w > 0 else 0.0,
        "clean_entries": clean_entries,
        "dirty_entries": dirty_entries,
        "sheets": sheets,
    }

    if isinstance(req_template, dict):
        dirty_req = dict(req_template)
        dirty_req["items"] = dirty_items
    else:
        dirty_req = {
            "id": args.request_id,
            "level": int(args.level),
            "items": dirty_items,
        }
    dirty_req["dirty_filter"] = {
        "total_input_windows": tot_w,
        "dirty_output_windows": tot_d,
        "clean_skipped_windows": tot_c,
        "draw_reduction_x": plan["draw_reduction_x"],
        "halo_grid_cells": halo,
        "cdw_sha256": plan["cdw_sha256"],
    }
    return plan, dirty_req


def _index_tar_members(tar_path: str) -> Dict[Tuple[str, str], tarfile.TarInfo]:
    """Index tar members by (window_key, channel_tag), rejecting duplicates."""
    idx: Dict[Tuple[str, str], tarfile.TarInfo] = {}
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name.lstrip("./")
            match = _MAP_RE.match(name)
            if not match:
                continue
            key = match.group("key")
            ch = _SUFFIX_TO_CHANNEL[match.group("suffix")]
            tk = (key, ch)
            if tk in idx:
                raise ValueError(f"Duplicate member for {tk} in {tar_path}: {idx[tk].name} vs {m.name}")
            idx[tk] = m
    return idx


def _verify_png_bytes(raw: bytes) -> Tuple[bool, int, int, int, str]:
    """Decode PNG bytes and verify non-empty content (img.size > 0 and nonzero px > 0)."""
    if not raw:
        return False, 0, 0, 0, "empty_bytes"
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return False, 0, 0, 0, "decode_failed"
    nz = int(np.count_nonzero(img > 0))
    h, w = int(img.shape[0]), int(img.shape[1])
    if nz == 0:
        return False, w, h, 0, "all_zero_channel"
    return True, w, h, nz, "ok"


def _copy_tarinfo(src_ti: tarfile.TarInfo, size: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name=src_ti.name.lstrip("./"))
    ti.size = size
    ti.mode = src_ti.mode
    ti.mtime = src_ti.mtime
    ti.uid = src_ti.uid
    ti.gid = src_ti.gid
    ti.uname = src_ti.uname
    ti.gname = src_ti.gname
    ti.type = tarfile.REGTYPE
    return ti


def splice_tars(plan: dict, args) -> dict:
    """Byte-for-byte splice unchanged windows from old_maps_tar + dirty windows from dirty_maps_tar."""
    t0 = time.perf_counter()
    old_tar_path = args.old_maps_tar
    dirty_tar_path = args.dirty_maps_tar
    out_tar_path = os.path.abspath(args.out_tar)
    if not old_tar_path:
        raise ValueError("--old-maps-tar is required for splicing")
    if not os.path.exists(old_tar_path):
        raise FileNotFoundError(f"--old-maps-tar not found: {old_tar_path}")

    clean_keys = sorted(e["key"] for e in plan["clean_entries"])
    dirty_keys = sorted(e["key"] for e in plan["dirty_entries"])

    if dirty_keys and not dirty_tar_path:
        raise ValueError(f"--dirty-maps-tar is required because {len(dirty_keys)} dirty window(s) exist")
    if dirty_tar_path and not os.path.exists(dirty_tar_path):
        raise FileNotFoundError(f"--dirty-maps-tar not found: {dirty_tar_path}")

    old_idx = _index_tar_members(old_tar_path)
    dirty_idx = _index_tar_members(dirty_tar_path) if dirty_tar_path else {}

    # Auto-detect whether dz.npz is included unless --png-only is passed.
    if args.png_only:
        channels = REQUIRED_PNG_CHANNELS
    elif args.include_dz:
        channels = REQUIRED_PNG_CHANNELS + OPTIONAL_CHANNELS
    else:
        has_dz = any((k, "v5_dz") in old_idx for k in clean_keys) or any((k, "v5_dz") in dirty_idx for k in dirty_keys)
        channels = REQUIRED_PNG_CHANNELS + OPTIONAL_CHANNELS if has_dz else REQUIRED_PNG_CHANNELS

    # Plan exact (src_kind, key, channel, tarinfo) list and verify 100% completeness.
    missing = []
    copy_plan = []
    for k in clean_keys:
        for ch in channels:
            ti = old_idx.get((k, ch))
            if ti is None:
                missing.append(("old", k, ch))
            else:
                copy_plan.append(("old", k, ch, ti))
    for k in dirty_keys:
        for ch in channels:
            ti = dirty_idx.get((k, ch))
            if ti is None:
                missing.append(("dirty", k, ch))
            else:
                copy_plan.append(("dirty", k, ch, ti))

    if missing:
        raise RuntimeError(f"Missing {len(missing)} required map file(s) before splice; first 10: {missing[:10]}")

    # Check zero duplicate output archive member names and sort deterministically.
    copy_plan.sort(key=lambda item: item[3].name.lstrip("./"))
    out_names = [item[3].name.lstrip("./") for item in copy_plan]
    if len(out_names) != len(set(out_names)):
        raise RuntimeError("Duplicate archive member names detected in splice output plan")

    os.makedirs(os.path.dirname(out_tar_path), exist_ok=True)
    part_path = out_tar_path + f".part.{os.getpid()}"

    members_manifest = []
    png_verify_jobs = []
    bad_files = []
    bytes_from_old = 0
    bytes_from_dirty = 0
    files_from_old = 0
    files_from_dirty = 0

    try:
        old_tf = tarfile.open(old_tar_path, "r:*")
        dirty_tf = tarfile.open(dirty_tar_path, "r:*") if dirty_tar_path else None
        try:
            with tarfile.open(part_path, "w") as out_tf:
                for src_kind, key, ch, src_ti in copy_plan:
                    src_tf = old_tf if src_kind == "old" else dirty_tf
                    ef = src_tf.extractfile(src_ti)
                    if ef is None:
                        raise RuntimeError(f"Cannot read member {src_ti.name} from {src_kind} tar")
                    raw = ef.read()
                    if len(raw) == 0:
                        bad_files.append({"name": src_ti.name.lstrip("./"), "reason": "zero_bytes"})
                    ti_out = _copy_tarinfo(src_ti, len(raw))
                    out_tf.addfile(ti_out, io.BytesIO(raw))

                    digest = sha256_bytes(raw)
                    rec = {
                        "name": ti_out.name,
                        "key": key,
                        "channel": ch,
                        "source": src_kind,
                        "bytes": len(raw),
                        "sha256": digest,
                    }
                    idx_pos = len(members_manifest)
                    members_manifest.append(rec)
                    if src_kind == "old":
                        bytes_from_old += len(raw)
                        files_from_old += 1
                    else:
                        bytes_from_dirty += len(raw)
                        files_from_dirty += 1

                    if ch in REQUIRED_PNG_CHANNELS:
                        png_verify_jobs.append((idx_pos, ti_out.name, raw))
        finally:
            old_tf.close()
            if dirty_tf is not None:
                dirty_tf.close()

        # Verify all 4 PNG channels decode and are non-empty (gentle bounded threadpool).
        workers = max(1, min(int(args.verify_threads), len(png_verify_jobs) or 1))
        min_nz = None
        max_nz = 0
        if workers == 1:
            results = [(_p, _n, _verify_png_bytes(_r)) for _p, _n, _r in png_verify_jobs]
        else:
            def _do(job):
                p, n, r = job
                return p, n, _verify_png_bytes(r)

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_do, png_verify_jobs))

        for pos, name, (ok, w, h, nz, reason) in results:
            members_manifest[pos]["width"] = w
            members_manifest[pos]["height"] = h
            members_manifest[pos]["nonzero_px"] = nz
            if not ok:
                bad_files.append({"name": name, "reason": reason, "nonzero_px": nz})
            else:
                min_nz = nz if min_nz is None else min(min_nz, nz)
                if nz > max_nz:
                    max_nz = nz

        if bad_files:
            raise RuntimeError(f"PNG verification failed: bad={len(bad_files)} first={bad_files[:5]}")

        os.replace(part_path, out_tar_path)
    except Exception:
        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        raise

    splice_s = time.perf_counter() - t0
    out_sha = sha256_file(out_tar_path)
    out_bytes = os.path.getsize(out_tar_path)

    manifest = {
        "schema": "dirty_draw_splice.manifest.v1",
        "out_tar": out_tar_path,
        "out_tar_bytes": out_bytes,
        "out_tar_sha256": out_sha,
        "cdw_sha256": plan["cdw_sha256"],
        "old_maps_tar": os.path.abspath(old_tar_path),
        "dirty_maps_tar": os.path.abspath(dirty_tar_path) if dirty_tar_path else None,
        "channels": list(channels),
        "total_windows": plan["total_windows"],
        "clean_windows": len(clean_keys),
        "dirty_windows": len(dirty_keys),
        "draw_reduction_x": plan["draw_reduction_x"],
        "files_total": len(members_manifest),
        "files_from_old": files_from_old,
        "files_from_dirty": files_from_dirty,
        "bytes_from_old": bytes_from_old,
        "bytes_from_dirty": bytes_from_dirty,
        "png_channels_checked": len(png_verify_jobs),
        "png_min_nonzero_px": min_nz,
        "png_max_nonzero_px": max_nz,
        "bad": len(bad_files),
        "splice_seconds": round(splice_s, 4),
        "members": members_manifest,
    }
    manifest_path = args.out_manifest or (out_tar_path + ".sha256.json")
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    tmp_m = manifest_path + f".part.{os.getpid()}"
    with open(tmp_m, "w") as fh:
        json.dump(manifest, fh, indent=2)
    os.replace(tmp_m, manifest_path)
    manifest["manifest_path"] = os.path.abspath(manifest_path)
    return manifest


def _write_json_atomic(path: str, obj: dict):
    ap = os.path.abspath(path)
    os.makedirs(os.path.dirname(ap), exist_ok=True)
    tmp = ap + f".part.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, ap)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Exact incremental dirty-window redraw planner & byte-for-byte tar splicer."
    )
    ap.add_argument("--old-sheets", default=None, help="Directory of pre-closegaps *_pos.npz sheets")
    ap.add_argument("--new-sheets", required=True, help="Directory of post-closegaps *_pos.npz sheets")
    ap.add_argument("--old-maps-tar", default=None, help="Existing maps tar (source of clean windows)")
    ap.add_argument("--dirty-maps-tar", default=None, help="Newly drawn dirty-window maps tar")
    ap.add_argument("--out-tar", default=None, help="Output uncompressed spliced tar path")
    ap.add_argument("--out-requests", default=None, help="Output minimal dirty-only runner200 request JSON")
    ap.add_argument("--requests", default=None, help="Optional input runner200 request JSON to filter")
    ap.add_argument("--out-manifest", default=None, help="Output SHA-256 manifest JSON (default: <out-tar>.sha256.json)")
    ap.add_argument("--out-summary", default=None, help="Optional summary report JSON path")
    ap.add_argument("--dry-run", action="store_true", help="Plan dirty vs clean without splicing tars")
    ap.add_argument("--splice-only", action="store_true", help="Skip emitting dirty request JSON; splice & verify")
    ap.add_argument("--size", type=int, default=4224)
    ap.add_argument("--step", type=int, default=3840)
    ap.add_argument("--um", type=float, default=9.596)
    ap.add_argument("--min-dim", type=int, default=384)
    ap.add_argument("--halo", type=int, default=1, help="Normal-stencil halo in 8-vox grid cells (default: 1)")
    ap.add_argument("--no-halo", action="store_true", help="Disable 1-cell normal-stencil halo check")
    ap.add_argument("--scroll", default=None, help="Optional scroll name override when synthesizing requests")
    ap.add_argument("--volume", default="", help="Volume zarr path when synthesizing requests")
    ap.add_argument("--out-name", default="maps", help="Output folder name when synthesizing requests")
    ap.add_argument("--shift", type=int, default=0, help="Depth shift when synthesizing requests")
    ap.add_argument("--level", type=int, default=0, help="Queue priority level when synthesizing requests")
    ap.add_argument("--request-id", default="dirty_redraw", help="Request ID when synthesizing requests")
    ap.add_argument("--include-dz", action="store_true", help="Require & splice __v5r1g__dz.npz alongside 4 PNGs")
    ap.add_argument("--png-only", action="store_true", help="Splice only the 4 required PNG channels (skip dz.npz)")
    ap.add_argument("--allow-missing-old-sheets", action="store_true")
    ap.add_argument("--verify-threads", type=int, default=4)
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    plan, dirty_req = _collect_sheet_plan(args)

    if args.out_requests and not args.splice_only:
        _write_json_atomic(args.out_requests, dirty_req)

    splice_info = None
    if not args.dry_run and args.out_tar:
        splice_info = splice_tars(plan, args)
    elif args.splice_only and not args.out_tar:
        raise ValueError("--splice-only requires --out-tar")

    summary = {
        "schema": "dirty_draw_splice.summary.v1",
        "cdw_sha256": plan["cdw_sha256"],
        "num_sheets": plan["num_sheets"],
        "total_windows": plan["total_windows"],
        "dirty_windows": plan["dirty_windows"],
        "clean_windows": plan["clean_windows"],
        "skipped_small_windows": plan["skipped_small_windows"],
        "obsolete_old_windows": plan["obsolete_old_windows"],
        "clean_window_changed_px": plan["clean_window_changed_px"],
        "draw_reduction_x": plan["draw_reduction_x"],
        "pct_windows_reused": plan["pct_windows_reused"],
        "dry_run": bool(args.dry_run),
        "splice_only": bool(args.splice_only),
        "total_seconds": round(time.perf_counter() - t_start, 4),
    }
    if args.out_requests and not args.splice_only:
        summary["out_requests"] = os.path.abspath(args.out_requests)
    if splice_info is not None:
        summary["splice"] = {k: v for k, v in splice_info.items() if k != "members"}

    if args.out_summary:
        full_summary = dict(summary)
        full_summary["sheets"] = plan["sheets"]
        _write_json_atomic(args.out_summary, full_summary)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
