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
            ":(exclude)pyproject.toml",
            ":(exclude)tools/",
            ":(exclude)tests/",
            ":(exclude)draw_opt/",
            ":(exclude)prefetch/",
            ":(exclude)cut_on_card/build.sh",
            ":(exclude)ten/b200/pack100.py",
            ":(exclude)ten/b200/edit100.py",
            ":(exclude)ten/b200/names100.py",
            ":(exclude)ten/b200/build100.sh",
            ":(exclude)ten/b200/server.sh",
            ":(exclude)ten/b200/known100.json",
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


def _compute_sheet10_state(run_dir: Path) -> str:
    src = (run_dir / "sheet10.py").read_text(encoding="utf-8")
    fn_node = next(
        n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "state"
    )
    ns = {"os": os, "zlib": zlib, "HERE": str(run_dir.resolve())}
    prev = sys.modules.get("build10")
    sys.modules["build10"] = types.ModuleType("build10")
    try:
        exec(compile(ast.Module([fn_node], []), "sheet10.py", "exec"), ns)
        return ns["state"]()
    finally:
        if prev is None:
            sys.modules.pop("build10", None)
        else:
            sys.modules["build10"] = prev


def test_pack100_compatible_and_card(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "pack100_dual_arch_test", ROOT / "ten" / "b200" / "pack100.py"
    )
    assert spec is not None and spec.loader is not None
    pack100 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack100)

    assert pack100.compatible("100", "100") is True
    assert pack100.compatible("100", "103") is True
    assert pack100.compatible("103", "103") is True
    assert pack100.compatible("103", "100") is False
    with pytest.raises(ValueError):
        pack100.compatible("80", "100")

    monkeypatch.setattr(pack100, "TARGET", "100")
    monkeypatch.setattr(pack100, "detect", lambda: "100")
    pack100.card()
    monkeypatch.setattr(pack100, "detect", lambda: "103")
    pack100.card()

    monkeypatch.setattr(pack100, "TARGET", "103")
    monkeypatch.setattr(pack100, "detect", lambda: "103")
    pack100.card()
    monkeypatch.setattr(pack100, "detect", lambda: "100")
    with pytest.raises(RuntimeError, match="sm_103"):
        pack100.card()


def test_edit100_dual_arch_and_b300_state(tmp_path):
    import shutil

    for p in (ROOT / "ten").iterdir():
        if p.is_file():
            shutil.copy2(p, tmp_path / p.name)
    for name in ("map10.cu", "sheet10.py"):
        shutil.copy2(ROOT / "ten" / "run" / name, tmp_path / name)

    out_100 = tmp_path / "ten_100.py"
    env_100 = {**os.environ, "INK_SM": "100"}
    subprocess.run(
        [sys.executable, "-I", str(ROOT / "ten" / "b200" / "edit100.py"),
         str(ROOT / "ten" / "ten.py"), str(out_100)],
        env=env_100,
        check=True,
    )
    txt_100 = out_100.read_text(encoding="utf-8")
    assert "c in ((10, 0), (10, 3))" in txt_100
    assert "(ready(n, f'{c[0]}{c[1]}a') for n in" in txt_100
    shutil.copy2(out_100, tmp_path / "ten.py")
    assert _compute_sheet10_state(tmp_path) == "466401ed"

    out_103 = tmp_path / "ten_103.py"
    env_103 = {**os.environ, "INK_SM": "103"}
    subprocess.run(
        [sys.executable, "-I", str(ROOT / "ten" / "b200" / "edit100.py"),
         str(ROOT / "ten" / "ten.py"), str(out_103)],
        env=env_103,
        check=True,
    )
    assert out_103.read_bytes() == (ROOT / "ten" / "ten.py").read_bytes()
    shutil.copy2(out_103, tmp_path / "ten.py")
    assert _compute_sheet10_state(tmp_path) == "77fe66e6"


def test_names100_dual_arch_and_b300_transforms(tmp_path):
    import shutil

    for target, expected_tuple, expected_card in (
        ("100", "(('100', '103') if name == 'ten' else ('100a', '103a'))", "def todays(card='100'):"),
        ("103", "(('103',) if name == 'ten' else ('103a',))", "def todays(card='103'):"),
    ):
        work = tmp_path / f"run_{target}"
        work.mkdir()
        for p in (ROOT / "ten" / "run").glob("*.py"):
            shutil.copy2(p, work / p.name)
        shutil.copy2(ROOT / "ten" / "b200" / "pack100.py", work / "pack100.py")
        subprocess.run(
            [sys.executable, "-I", str(ROOT / "ten" / "b200" / "names100.py"), str(work)],
            env={**os.environ, "INK_SM": target},
            check=True,
        )
        build10_txt = (work / "build10.py").read_text(encoding="utf-8")
        assert expected_tuple in build10_txt
        assert expected_card in build10_txt
        assert f"TARGET = '{target}'" in (work / "pack100.py").read_text(encoding="utf-8")
        for p in work.glob("*.py"):
            if p.name in ("names100.py", "pack100.py", "maps100.py"):
                continue
            txt = p.read_text(encoding="utf-8")
            assert "lib_103" not in txt
            assert "lib_100" not in txt


def test_cut_build_script_and_known100_dual_arch():
    import json

    build_sh = (ROOT / "cut_on_card" / "build.sh").read_text(encoding="utf-8")
    assert "for a in 100a 103a 86 80; do" in build_sh

    known = json.loads((ROOT / "ten" / "b200" / "known100.json").read_text(encoding="utf-8"))
    ref_key = "77fe66e6_103"
    ref_hashes = known[ref_key]
    for key in ("77fe66e6_103", "d2d01b1a_100", "466401ed_100", "466401ed_103"):
        assert known[key] == ref_hashes
    for key in ("d2d01b1a_100", "466401ed_100", "466401ed_103"):
        assert known["compared"][key] == {
            "files": 27,
            "differ": 0,
            "not_drawn": 18,
            "theirs": "kit15a, readers 77fe66e6, 24 December 2026, 19:11 UTC",
        }


def test_vesuvius_core_delegation_and_standalone_modes(monkeypatch):
    import importlib

    sys.path.insert(0, str(ROOT / "draw_opt"))
    sys.path.insert(0, str(ROOT / "prefetch"))
    import ram_budget as rb
    import shared_ct_prefetch as scp
    import tile_screen as ts

    assert "NVIDIA B200 (179 GiB VRAM)" in (rb.__doc__ or "")
    assert "NVIDIA B300 (>= 288 GiB HBM3e" in (rb.__doc__ or "")

    saved_ts_plan = ts.plan_tiles
    saved_rb_predict = rb.predict_job
    saved_rb_main = rb.main
    saved_scp_feed = scp.DEFAULT_FEED_SO_CANDIDATES
    saved_scp_vcd = scp.DEFAULT_VCD_SO_CANDIDATES
    saved_scp_fdcache = scp._FdCache
    saved_scp_vol_id = scp.vol_cache_id

    sentinel_ts = object()
    sentinel_rb_predict = object()
    sentinel_rb_main = lambda: 42
    sentinel_scp_vol_id = lambda p: f"delegated:{p}"

    fake_fleet_pkg = types.ModuleType("fleet")
    fake_fleet_ts = types.ModuleType("fleet.tile_screen")
    fake_fleet_ts.plan_tiles = sentinel_ts
    fake_fleet_ts._private_ignored = "nope"
    fake_fleet_ts.os = os
    fake_fleet_rb = types.ModuleType("fleet.ram_budget")
    fake_fleet_rb.predict_job = sentinel_rb_predict
    fake_fleet_rb.main = sentinel_rb_main
    fake_fleet_pkg.tile_screen = fake_fleet_ts
    fake_fleet_pkg.ram_budget = fake_fleet_rb

    fake_core_pkg = types.ModuleType("vesuvius_core")
    fake_core_fleet_pkg = types.ModuleType("vesuvius_core.fleet")
    fake_core_fleet_ts = types.ModuleType("vesuvius_core.fleet.tile_screen")
    fake_core_fleet_ts.plan_tiles = sentinel_ts
    fake_core_fleet_pkg.tile_screen = fake_core_fleet_ts
    fake_core_prefetch = types.ModuleType("vesuvius_core.prefetch")
    fake_core_prefetch.DEFAULT_FEED_SO_CANDIDATES = ("/bad/feed.so",)
    fake_core_prefetch.DEFAULT_VCD_SO_CANDIDATES = ("/bad/vcd.so",)
    fake_core_prefetch.vol_cache_id = sentinel_scp_vol_id
    fake_core_pkg.fleet = fake_core_fleet_pkg
    fake_core_pkg.prefetch = fake_core_prefetch

    saved_mods = {
        k: sys.modules.get(k)
        for k in (
            "fleet",
            "fleet.tile_screen",
            "fleet.ram_budget",
            "vesuvius_core",
            "vesuvius_core.fleet",
            "vesuvius_core.fleet.tile_screen",
            "vesuvius_core.prefetch",
        )
    }

    try:
        # 1) Missing upstream -> standalone mode
        for k in saved_mods:
            sys.modules.pop(k, None)
        monkeypatch.delenv("VESUVIUS_FORCE_STANDALONE", raising=False)
        for mod in (ts, rb, scp):
            importlib.reload(mod)
            assert mod._USING_VESUVIUS_CORE is False
            assert mod._upstream is None

        # 2) Upstream present -> delegated mode for all three modules
        sys.modules["fleet"] = fake_fleet_pkg
        sys.modules["fleet.tile_screen"] = fake_fleet_ts
        sys.modules["fleet.ram_budget"] = fake_fleet_rb
        sys.modules["vesuvius_core"] = fake_core_pkg
        sys.modules["vesuvius_core.fleet"] = fake_core_fleet_pkg
        sys.modules["vesuvius_core.fleet.tile_screen"] = fake_core_fleet_ts
        sys.modules["vesuvius_core.prefetch"] = fake_core_prefetch

        importlib.reload(ts)
        assert ts._USING_VESUVIUS_CORE is True
        assert ts.plan_tiles is sentinel_ts
        assert not hasattr(ts, "_private_ignored")

        importlib.reload(rb)
        assert rb._USING_VESUVIUS_CORE is True
        assert rb.predict_job is sentinel_rb_predict
        assert rb.main is sentinel_rb_main

        importlib.reload(scp)
        assert scp._USING_VESUVIUS_CORE is True
        assert scp.vol_cache_id is sentinel_scp_vol_id
        assert scp.DEFAULT_FEED_SO_CANDIDATES == saved_scp_feed
        assert scp.DEFAULT_VCD_SO_CANDIDATES == saved_scp_vcd
        assert scp._FdCache is not None

        # 3) Fallback path: vesuvius_core.fleet.tile_screen when top-level fleet is absent
        sys.modules.pop("fleet", None)
        sys.modules.pop("fleet.tile_screen", None)
        sys.modules.pop("fleet.ram_budget", None)
        importlib.reload(ts)
        assert ts._USING_VESUVIUS_CORE is True
        assert ts.plan_tiles is sentinel_ts

        # 4) VESUVIUS_FORCE_STANDALONE=1 overrides even when upstream is importable
        sys.modules["fleet"] = fake_fleet_pkg
        sys.modules["fleet.tile_screen"] = fake_fleet_ts
        sys.modules["fleet.ram_budget"] = fake_fleet_rb
        monkeypatch.setenv("VESUVIUS_FORCE_STANDALONE", "1")
        for mod in (ts, rb, scp):
            importlib.reload(mod)
            assert mod._USING_VESUVIUS_CORE is False
            assert mod._upstream is None
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        monkeypatch.setenv("VESUVIUS_FORCE_STANDALONE", "1")
        importlib.reload(ts)
        importlib.reload(rb)
        importlib.reload(scp)

    assert ts.plan_tiles is not sentinel_ts
    assert callable(ts.plan_tiles) and ts.plan_tiles.__module__ == saved_ts_plan.__module__
    assert callable(rb.predict_job) and rb.predict_job.__module__ == saved_rb_predict.__module__
    assert callable(rb.main) and rb.main.__module__ == saved_rb_main.__module__
    assert scp.DEFAULT_FEED_SO_CANDIDATES == saved_scp_feed
    assert scp.DEFAULT_VCD_SO_CANDIDATES == saved_scp_vcd
    assert scp._FdCache.__name__ == saved_scp_fdcache.__name__
    assert scp.vol_cache_id("a/b") == saved_scp_vol_id("a/b")



