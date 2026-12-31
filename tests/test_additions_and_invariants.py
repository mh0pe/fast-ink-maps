"""Invariant & unit tests for strictly additive fast-ink-maps modules."""
import ast
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import sys
import types
import zlib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_baseline_files_byte_identical():
    res = subprocess.run(
        [
            "git", "-C", str(ROOT), "diff", "--diff-filter=MD", "--name-only", "origin/main",
            "--", ".", ":(exclude)README.md", ":(exclude)ADDITIONS.md",
            ":(exclude).gitignore", ":(exclude).github/",
            ":(exclude)Dockerfile", ":(exclude).dockerignore",
            ":(exclude)CONTRIBUTING.md", ":(exclude).coveragerc",
            ":(exclude)assets/",
            ":(exclude)tests/test_additions_and_invariants.py",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "", f"Modified or deleted baseline files: {res.stdout}"


def test_sheet10_state_and_cut_on_card_hashes_match_baseline():
    # Verify cut_on_card source digest matches origin/main exactly
    c_files = [
        "cut_on_card/feed.cpp",
        "cut_on_card/cut_cpu.cpp",
        "cut_on_card/cut.h",
        "cut_on_card/cut_api.h",
        "ten/b200/cut100.sh",
        "ten/b200/tools100.py",
    ]
    h_cur = hashlib.sha256()
    h_base = hashlib.sha256()
    for rel in c_files:
        h_cur.update((ROOT / rel).read_bytes())
        base_bytes = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"origin/main:{rel}"]
        )
        h_base.update(base_bytes)
    assert h_cur.hexdigest() == h_base.hexdigest()

    # Verify sheet10.py state() source is unchanged from origin/main
    s_cur = (ROOT / "ten" / "run" / "sheet10.py").read_text()
    s_base = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", "origin/main:ten/run/sheet10.py"],
        text=True,
    )
    assert s_cur == s_base
    fn_node = next(
        n for n in ast.parse(s_cur).body if isinstance(n, ast.FunctionDef) and n.name == "state"
    )
    assert fn_node.name == "state"


def test_multidepth_cut37_defaults_exact():
    sys.path.insert(0, str(ROOT / "multidepth"))
    import multidepth_cut37 as md

    sig_c = inspect.signature(md.MultiDepthCutter.__init__)
    sig_a = inspect.signature(md.MultiDepthAhead.__init__)
    assert sig_c.parameters["mode"].default == "exact"
    assert sig_a.parameters["mode"].default == "exact"
    assert md.validate_depths((-8, -4, 0, 4, 8)) == (-8, -4, 0, 4, 8)
    with pytest.raises(ValueError):
        md.validate_depths((-12, 0))


def test_coarse_to_fine_screen_and_seal_guard():
    sys.path.insert(0, str(ROOT / "draw_opt"))
    import coarse_to_fine_screen as c2f

    with pytest.raises(c2f.SealViolationError):
        c2f.assert_not_sealed("PHerc1447_sheet001")
    with pytest.raises(c2f.SealViolationError):
        c2f.assert_not_sealed(c2f.RESERVED_HOLDOUT_CUBES[0])
    v3 = {d: np.zeros((192, 192), dtype=np.float32) for d in (-8, -4, 0, 4, 8)}
    v5 = np.zeros((192, 192), dtype=np.float32)
    mask = np.ones((192, 192), dtype=bool)
    v5[96, 96] = 0.8
    res = c2f.compute_tile_activation(v3, v5, mask, target_depth=4)
    assert res["core_triggered_tiles"] >= 1
    assert res["active_tiles"] >= res["core_triggered_tiles"]


def test_both10_single_reader_and_fd_cache(tmp_path):
    sys.path.insert(0, str(ROOT / "draw_opt"))
    import both10_single_reader as sr

    assert sr.normalize_readers("v3") == "v3"
    assert sr.normalize_readers("5,3") == "both"
    assert sr.readers_to_only("v5") == (5,)

    sys.path.insert(0, str(ROOT / "prefetch"))
    import shared_ct_prefetch as scp

    seg = tmp_path / "a.seg"
    seg.write_bytes(b"abcdefgh" * 8)
    cache = scp._FdCache(max_fds=1)
    try:
        assert cache.pread(str(seg), 8, 0) == b"abcdefgh"
    finally:
        cache.close()


def test_tile_screen_smoke():
    sys.path.insert(0, str(ROOT / "draw_opt"))
    import tile_screen as ts

    starts = ts.tile_starts(600)
    assert starts == [0, 192, 216]
    boxes = ts.tile_boxes_q(150, 150)
    assert len(boxes) == len(starts) * len(starts)

    v3 = {d: np.zeros((150, 150), dtype=np.float32) for d in ts.DEFAULT_DEPTHS}
    v5 = np.zeros((150, 150), dtype=np.float32)
    mask = np.ones((150, 150), dtype=bool)
    v5[10, 10] = 0.9

    safe = ts.plan_tiles(v3, v5, mask, target_depth=4, preset="safe")
    assert safe["core_active_tiles"] == 1
    assert safe["active_tiles"] >= safe["core_active_tiles"]
    assert "SCREENED-NEGATIVE" in safe["note"]

    direct = ts.plan_tiles(v3, v5, mask, target_depth=4, preset="direct20")
    assert direct["core_active_tiles"] == 1
    assert direct["active_tiles"] == 1

    cov = ts.core_input_coverage(
        safe["active_grid"], safe["nonempty_grid"], 150 * ts.Q_SCALE, 150 * ts.Q_SCALE
    )
    assert cov.shape == (150, 150)
    assert cov[10, 10]

