"""Offline synthetic unit tests for splice, dirty-window, budget, tile-screen, queue, same100, and charts."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
import types
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for rel in ("draw_opt", "ten/b200", "results"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import charts
import closegaps_dirty_windows as cdw
import dirty_draw_splice as dds
import draw_queue
import ram_budget as rb
import same100
import tile_screen as ts


def _png_bytes(arr: np.ndarray) -> bytes:
    ok, enc = cv2.imencode(".png", arr)
    assert ok
    return enc.tobytes()


def _make_maps_tar(tar_path: Path, keys: list[str], *, include_dz: bool = False,
                   zero_png: bool = False, raw_override: dict[tuple[str, str], bytes] | None = None,
                   add_dir: bool = False, add_ignored: bool = False, duplicate_first: bool = False) -> None:
    img = np.zeros((16, 16), dtype=np.uint8)
    if not zero_png:
        img[4:8, 4:8] = 200
    good_png = _png_bytes(img)
    dz_buf = io.BytesIO()
    np.savez(dz_buf, fwd=np.zeros((4, 4), dtype=np.uint8), rev=np.zeros((4, 4), dtype=np.uint8))
    dz_bytes = dz_buf.getvalue()

    channels = list(dds.REQUIRED_PNG_CHANNELS) + (["v5_dz"] if include_dz else [])
    with tarfile.open(tar_path, "w") as tf:
        if add_dir:
            dti = tarfile.TarInfo("maps")
            dti.type = tarfile.DIRTYPE
            tf.addfile(dti)
        if add_ignored:
            iti = tarfile.TarInfo("maps/README.txt")
            iti.size = 5
            tf.addfile(iti, io.BytesIO(b"hello"))
        for k in keys:
            for ch in channels:
                suf = dds.CHANNEL_SUFFIX[ch]
                raw = (raw_override or {}).get((k, ch), dz_bytes if ch == "v5_dz" else good_png)
                prefix = "maps/v3/d+0/" if ch.startswith("v3") else "maps/d+0/"
                ti = tarfile.TarInfo(f"{prefix}{k}{suf}")
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
                if duplicate_first:
                    ti2 = tarfile.TarInfo(f"dup/{k}{suf}")
                    ti2.size = len(raw)
                    tf.addfile(ti2, io.BytesIO(raw))
                    duplicate_first = False


def test_charts_renders_to_tmp_without_touching_repo(tmp_path, monkeypatch):
    for csv_file in (ROOT / "results").glob("*.csv"):
        shutil.copy2(csv_file, tmp_path / csv_file.name)
    monkeypatch.setattr(charts, "ROOT", tmp_path)
    fig = charts.Chart(120, "Test", "Sub")
    fig.bar(10, 10, 0, None)  # non-positive bar length early return
    charts.benchmark()
    charts.cutoffs()
    charts.workflow_and_cards()
    for out_png in ("five-depths.png", "cutoffs.png", "workflow-and-cards.png"):
        assert (tmp_path / out_png).is_file()
        assert (tmp_path / out_png).stat().st_size > 1000

    # Exercise __main__ block cleanly with save redirected to tmp_path
    saved = []

    def _fake_save(self, name):
        out = tmp_path / f"main_{name}"
        self.im.save(out, optimize=True)
        saved.append(name)

    with patch("PIL.Image.Image.save", lambda self, p, **kw: saved.append(Path(p).name)):
        runpy.run_path(str(ROOT / "results/charts.py"), run_name="__main__")
    assert "five-depths.png" in saved


def test_tile_screen_validation_and_depth_scope():
    with pytest.raises(ValueError, match="smaller than tile size"):
        ts.tile_starts(200)
    assert ts.tile_starts(576) == [0, 192]
    with pytest.raises(ValueError, match="divisible by q_scale"):
        ts.tile_boxes_q(100, 100, tile=385)

    v3 = {d: np.zeros((150, 150), dtype=np.float32) for d in ts.DEFAULT_DEPTHS}
    v5 = np.zeros((150, 150), dtype=np.float32)
    mask = np.ones((150, 150), dtype=bool)
    v3[4][20, 20] = 0.5

    with pytest.raises(ValueError, match="Unknown preset"):
        ts.plan_tiles(v3, v5, mask, target_depth=4, preset="nonexistent")
    with pytest.raises(ValueError, match="v3_scope must be"):
        ts.plan_tiles(v3, v5, mask, target_depth=4, v3_scope="bad")
    with pytest.raises(ValueError, match="halo_tiles must be"):
        ts.plan_tiles(v3, v5, mask, target_depth=4, halo_tiles=-1)
    with pytest.raises(ValueError, match="min_px must be"):
        ts.plan_tiles(v3, v5, mask, target_depth=4, min_px=0)
    with pytest.raises(ValueError, match="support_mask shape"):
        ts.plan_tiles(v3, v5, np.ones((10, 10), dtype=bool), target_depth=4)
    with pytest.raises(ValueError, match="requires all five depths"):
        ts.plan_tiles({0: v3[0]}, v5, mask, target_depth=4, v3_scope="all5")

    bad_v3 = {**v3, 4: np.zeros((10, 10), dtype=np.float32)}
    with pytest.raises(ValueError, match="shape mismatch"):
        ts.plan_tiles(bad_v3, v5, mask, target_depth=4, v3_scope="all5")
    with pytest.raises(ValueError, match="Missing v3_maps"):
        ts.plan_tiles({0: v3[0]}, v5, mask, target_depth=4, v3_scope="depth")
    with pytest.raises(ValueError, match="shape mismatch"):
        ts.plan_tiles(bad_v3, v5, mask, target_depth=4, v3_scope="depth")

    res = ts.plan_tiles(
        v3, v5, mask, target_depth=4, preset="aggressive",
        thr_v3=0.4, thr_v5_d0=0.4, halo_tiles=0, v3_scope="depth", min_px=1,
    )
    assert res["core_active_tiles"] == 1
    assert res["skipped_nonempty_tiles"] == 8
    cov = ts.core_input_coverage(res["active_grid"], res["nonempty_grid"], 600, 600)
    assert not cov[-1, -1]


def test_same100_directory_json_diff_and_cli(tmp_path, monkeypatch):
    ours_dir = tmp_path / "ours_dir"
    (ours_dir / "pub").mkdir(parents=True)
    theirs_json = tmp_path / "theirs.json"
    theirs_map = {}
    for i in range(4):
        for s in same100.FIVE:
            rel = f"pub/p{i}{s}"
            data = f"payload-{i}-{s}".encode()
            (ours_dir / rel).write_bytes(data)
            md5 = hashlib.md5(data).hexdigest()
            theirs_map[rel] = [md5, "sha256_placeholder"] if i == 0 else md5
    theirs_json.write_text(json.dumps(theirs_map))

    # Case 1: standalone known_<readers>.json file + 0 files differ
    known_raw = tmp_path / "known_d2d01b1a_100.json"
    five_sums = {k: "b" * 32 for k in same100.FIVE}
    known_raw.write_text(json.dumps(five_sums))
    assert same100.main("d2d01b1a_100", str(ours_dir), str(known_raw), str(theirs_json)) is False

    # Case 2: existing known100.json with 'compared' key
    known_old = tmp_path / "known100.json"
    known_old.write_text(json.dumps({"77fe66e6_103": five_sums, "compared": {}, "first drawn by": "77fe66e6_103"}))
    assert same100.main("d2d01b1a_100", str(ours_dir), str(known_old), str(theirs_json)) is False

    # Case 3: difference detected -> returns True and emits __v5r1k__/__v3k__ names
    first_rel = f"pub/p0{sorted(same100.FIVE)[0]}"
    (ours_dir / first_rel).write_bytes(b"changed-bytes")
    known_rec = tmp_path / "rec.json"
    known_rec.write_text(json.dumps({"known sheet": {"d2d01b1a_100": five_sums}}))
    assert same100.main("d2d01b1a_100", str(ours_dir), str(known_rec), str(theirs_json)) is True

    # Case 4: __main__ CLI entry point returning exit code 0
    (ours_dir / first_rel).write_bytes(f"payload-0-{sorted(same100.FIVE)[0]}".encode())
    monkeypatch.setattr(
        sys, "argv",
        ["same100.py", "d2d01b1a_100", str(ours_dir), str(known_old), str(theirs_json)],
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "ten/b200/same100.py"), run_name="__main__")
    assert exc.value.code == 0


def test_draw_queue_free_gib_validation_cleanup_and_cli(tmp_path, monkeypatch):
    # Test free_gib single-GPU vs multi-GPU + cgroup clamping
    meminfo = "MemTotal: 134217728 kB\nMemAvailable: 67108864 kB\n"
    cg = tmp_path / "cgroup"
    (cg / "memory").mkdir(parents=True)
    (cg / "memory.max").write_text("max\n")  # triggers ValueError branch
    (cg / "memory.current").write_text("0\n")
    (cg / "memory/memory.limit_in_bytes").write_text(str(32 << 30))
    (cg / "memory/memory.usage_in_bytes").write_text(str(8 << 30))

    orig_read_text = Path.read_text

    def _fake_read_text(self, *a, **kw):
        s = str(self)
        if s == "/proc/meminfo":
            return meminfo
        if s.startswith("/sys/fs/cgroup"):
            rel = s[len("/sys/fs/cgroup/"):]
            return orig_read_text(cg / rel, *a, **kw)
        return orig_read_text(self, *a, **kw)

    with patch.object(subprocess, "check_output", return_value="81920\n"), \
         patch.object(Path, "read_text", _fake_read_text):
        gpu_g, host_g = draw_queue.free_gib()
    assert gpu_g == 80.0 and host_g == 24.0

    with patch.object(subprocess, "check_output", return_value="81920\n81920\n"):
        with pytest.raises(ValueError, match="one GPU"):
            draw_queue.free_gib()

    # Validation failures
    bad1 = tmp_path / "empty.json"
    bad1.write_text("[]")
    with pytest.raises(ValueError, match="nonempty list"):
        draw_queue.validate(bad1)
    bad2 = tmp_path / "missing_fields.json"
    bad2.write_text(json.dumps([{"scroll": "S"}]))
    with pytest.raises(ValueError, match="needs scroll"):
        draw_queue.validate(bad2)

    # Setup work dir for draw() error & cleanup branches
    work = tmp_path / "workroot"
    with pytest.raises(FileNotFoundError):
        draw_queue.draw(work, tmp_path / "d0", [bad1], 1, 80, 40)

    (work / "work").mkdir(parents=True)
    (work / "pack").mkdir(parents=True)
    (work / "work/active-pack").write_text(str(work / "pack"))
    with pytest.raises(ValueError, match="No completed build"):
        draw_queue.draw(work, tmp_path / "d0", [bad1], 1, 80, 40)

    (work / "base/v3kit").mkdir(parents=True)
    (work / "base/reader-v5.pt").write_bytes(b"pt")
    prog = work / "pack/maps100.py"
    prog.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "base, manifest, tag, out = sys.argv[1:]\n"
        "name = json.loads(Path(manifest).read_text())[0]['name']\n"
        "if name == 'fail1': sys.exit(2)\n"
        "p = Path(out) / 'prof'\n"
        "p.mkdir()\n"
        "(p / f'{tag}.json').write_text(json.dumps({'check': {'PHerc0841__check10': 0}, 'files': ['a.png']}))\n"
    )
    with pytest.raises(ValueError, match="at least 61 GiB"):
        draw_queue.draw(work, tmp_path / "d0", [bad1], 1, 50, 40)

    m1 = tmp_path / "m1.json"
    m2 = tmp_path / "m2.json"
    m1.write_text(json.dumps([{"scroll": "S", "volume": "V", "src": "M", "name": "fail1", "out": "/vol/in/d0"}]))
    m2.write_text(json.dumps([{"scroll": "S", "volume": "V", "src": "M", "name": "ok2", "out": "/vol/in/d0"}]))

    # Exercise post-failure insufficient memory RuntimeError (lines 105-111)
    seq_free = iter([(100.0, 64.0), (20.0, 64.0)])
    with patch.object(draw_queue, "free_gib", side_effect=lambda: next(seq_free)):
        with pytest.raises(RuntimeError, match="to start next job"):
            draw_queue.draw(work, tmp_path / "dest_fail_mem", [m1, m2], 1, 80, 40)

    # Exercise finally termination + TimeoutExpired kill cleanup when an exception occurs mid-flight
    fake_child = MagicMock()
    fake_child.poll.return_value = None
    fake_child.wait.side_effect = [subprocess.TimeoutExpired("cmd", 10), 0]
    with patch.object(draw_queue, "free_gib", side_effect=[(200.0, 128.0), RuntimeError("boom")]), \
         patch.object(draw_queue, "start", return_value=(fake_child, tmp_path / "p", "0001")):
        with pytest.raises(RuntimeError, match="boom"):
            draw_queue.draw(work, tmp_path / "dest_abort", [m2, m2], 2, 80, 40)
    fake_child.terminate.assert_called_once()
    fake_child.kill.assert_called_once()

    # CLI main() success and parser.error failure
    dest_cli = tmp_path / "dest_cli"
    monkeypatch.setattr(
        sys, "argv",
        ["draw_queue.py", str(work), str(dest_cli), str(m2), "--workers", "1", "--gpu-gib", "80", "--host-gib", "40"],
    )
    with patch.object(draw_queue, "free_gib", return_value=(200.0, 128.0)):
        assert draw_queue.main() == 0
    assert (dest_cli / "0001").is_dir()

    # Duplicate dest triggers FileExistsError -> parser.error -> SystemExit(2)
    with patch.object(draw_queue, "free_gib", return_value=(200.0, 128.0)):
        with pytest.raises(SystemExit) as exc:
            draw_queue.main()
        assert exc.value.code == 2

    # Exercise __main__ block
    dest_main = tmp_path / "dest_main"
    monkeypatch.setattr(
        sys, "argv",
        ["draw_queue.py", str(work), str(dest_main), str(m2), "--gpu-gib", "80", "--host-gib", "40"],
    )
    with patch("subprocess.check_output", return_value="163840\n"), \
         patch.object(Path, "read_text", _fake_read_text):
        with pytest.raises(SystemExit) as exc2:
            runpy.run_path(str(ROOT / "ten/b200/draw_queue.py"), run_name="__main__")
        assert exc2.value.code == 2  # host_g=24 < 40 -> parser.error -> exit 2


def test_closegaps_dirty_windows_full(tmp_path, monkeypatch):
    # Empty/sparse sheet skipped by area threshold < 0.1 cm2
    sparse = np.zeros((80, 80), dtype=bool)
    sparse[10, 10] = True
    assert cdw.sheet_windows(sparse) == []

    # named_windows conflict raises ValueError
    with pytest.raises(ValueError, match="no single crop covers"):
        list(cdw.named_windows([(0, 0, 500, 400), (0, 0, 400, 500)]))

    # runner_once keeps largest area per origin
    dedup = cdw.runner_once([(0, 0, 400, 400), (0, 0, 600, 600), (100, 0, 400, 400)])
    assert len(dedup) == 2 and dedup[0] == (0, 0, 600, 600)

    # classify_sheet error when 'filled' missing
    no_fill = tmp_path / "bad_pos.npz"
    np.savez(no_fill, yx=np.ones((60, 60, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="missing 'filled'"):
        cdw.classify_sheet(str(no_fill))

    # Sheet with two windows (size=512, step=512 on 140x80 grid -> 1112x632 px), one dirty and one clean,
    # plus a tiny sliver sheet with window < min_dim
    cdir = tmp_path / "closed"
    cdir.mkdir()
    yx = np.ones((140, 80, 2), dtype=np.float32)
    filled = np.zeros((140, 80), dtype=bool)
    filled[5, 5] = True  # dirty only in first window
    s1 = cdir / "PHerc1545_j01_pos.npz"
    np.savez(s1, yx=yx, filled=filled)

    # Sheet without 'yx' (uses ok = filled.copy()) and smaller than min_dim=600 when tested
    filled2 = np.zeros((60, 60), dtype=bool)
    filled2[10:55, 10:55] = True
    s2 = cdir / "PHerc1545_j02_pos.npz"
    np.savez(s2, filled=filled2)

    r_small = cdw.classify_sheet(str(s2), size=512, step=512, min_dim=600)
    assert r_small["skipped_small_windows"] >= 1
    r_exp = cdw.classify_sheet(str(s1), explicit_box=[0, 0, 512, 512])
    assert r_exp["total_windows"] == 1 and r_exp["dirty_windows"] == 1

    # filter_requests with dict & list formats, non-sheet item, fallback path, unmatched path, explicit_box
    ext_sheet = tmp_path / "external_pos.npz"
    np.savez(ext_sheet, filled=filled2)
    req_dict_path = tmp_path / "req_dict.json"
    req_dict_path.write_text(json.dumps({
        "id": "batch1",
        "items": [
            {"kind": "note", "msg": "keep"},
            {"scroll": "PHerc1545", "src": "/old/PHerc1545_j01_pos.npz"},
            {"scroll": "PHerc1545", "src": "/old/PHerc1545_j01_pos.npz", "box": [0, 0, 512, 512]},
            {"scroll": "PHerc1545", "src": str(ext_sheet)},
            {"scroll": "PHerc1545", "src": "/missing/ghost_pos.npz"},
        ],
    }))
    req_list_path = tmp_path / "req_list.json"
    req_list_path.write_text(json.dumps([{"scroll": "PHerc1545", "src": "/old/PHerc1545_j01_pos.npz"}]))
    out_list, _ = cdw.filter_requests(str(req_list_path), str(cdir), 512, 512, 9.596, 384, 1)
    assert isinstance(out_list, list) and len(out_list) == 1

    # CLI main() branches: list -> file, filter -> out_requests, filter -> stdout, __main__
    out_sum = tmp_path / "sum.json"
    out_req = tmp_path / "dirty_req.json"
    assert cdw.main([str(cdir), "--mode", "list", "--size", "512", "--step", "512", "--out", str(out_sum)]) == 0
    assert out_sum.is_file()
    assert cdw.main([
        str(cdir), "--mode", "filter", "--size", "512", "--step", "512",
        "--requests", str(req_dict_path), "--out-requests", str(out_req),
    ]) == 0
    assert out_req.is_file()
    assert cdw.main([
        str(cdir), "--mode", "filter", "--size", "512", "--step", "512",
        "--requests", str(req_dict_path),
    ]) == 0

    monkeypatch.setattr(sys, "argv", ["closegaps_dirty_windows.py", str(cdir), "--size", "512", "--step", "512", "--no-halo"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "draw_opt/closegaps_dirty_windows.py"), run_name="__main__")
    assert exc.value.code == 0


def test_dirty_draw_splice_end_to_end_and_edge_branches(tmp_path, monkeypatch):
    # Helper & parser checks
    assert dds.parse_scroll_and_name("PHerc1545_j03_closed_pos.npz") == ("PHerc1545", "j03")
    assert dds.parse_scroll_and_name("scrollA_sheetB_pos.npz") == ("scrollA", "sheetB")
    assert dds.parse_scroll_and_name("singleton.npz") == ("UNKNOWN", "singleton")
    assert dds.window_key("S", "n", [16, 32, 512, 512], shift=0) == "S__n_y00016_x00032"
    assert dds.window_key("S", "n", [16, 32, 512, 512], shift=4) == "S__ndp4_y00016_x00032"
    assert dds.window_key("S", "n", [16, 32, 512, 512], shift=-4) == "S__ndm4_y00016_x00032"

    empty_npz = tmp_path / "empty.npz"
    np.savez(empty_npz, other=np.zeros(3))
    with np.load(empty_npz) as z, pytest.raises(ValueError, match="missing both"):
        dds._ok_mask_from_npz(z)

    # _compute_exact_diff_mask mismatch branches
    p_base = tmp_path / "base.npz"
    yx0 = np.ones((20, 20, 2), dtype=np.float32)
    dz0 = np.zeros((20, 20), dtype=np.float32)
    z0 = np.arange(20, dtype=np.float32)
    np.savez(p_base, yx=yx0, dz=dz0, z=z0)

    def _save_cmp(name, **arrays):
        p = tmp_path / f"{name}.npz"
        np.savez(p, **arrays)
        return dds._compute_exact_diff_mask(str(p_base), str(p))

    assert _save_cmp("sh", yx=np.ones((22, 20, 2), dtype=np.float32))[3] == "shape_changed"
    assert _save_cmp("yx_sh", yx=np.ones((20, 20, 3), dtype=np.float32))[3] == "yx_shape_changed"
    assert _save_cmp("yx_pr", filled=np.ones((20, 20), dtype=bool))[3] == "yx_presence_changed"
    assert _save_cmp("dz_sh", yx=yx0, dz=np.zeros((20, 20, 1), dtype=np.float32))[3] == "dz_shape_changed"
    assert _save_cmp("dz_pr", yx=yx0)[3] == "dz_presence_changed"
    assert _save_cmp("z_sh", yx=yx0, dz=dz0, z=np.zeros((21,), dtype=np.float32))[3] == "z_shape_changed"
    assert _save_cmp("z_pr", yx=yx0, dz=dz0)[3] == "z_presence_changed"
    z_mod = z0.copy()
    z_mod[3] = 99.0
    dm, _, exact, reason = _save_cmp("z_diff", yx=yx0, dz=dz0, z=z_mod)
    assert reason == "compared" and not exact and dm[3].all()

    # classify_sheet_exact without 'filled' and without old_path, with non-existent old_path, and shape_changed
    no_fill_sheet = tmp_path / "nofill_pos.npz"
    np.savez(no_fill_sheet, yx=np.ones((80, 80, 2), dtype=np.float32))
    r_nf = dds.classify_sheet_exact(str(no_fill_sheet), None, size=512, step=512)
    assert r_nf["full_dirty_reason"] == "no_old_sheet_and_no_filled_mask"
    r_nf_box = dds.classify_sheet_exact(str(no_fill_sheet), str(tmp_path / "absent.npz"), explicit_box=[0, 0, 512, 512])
    assert r_nf_box["full_dirty_reason"] == "new_sheet_not_in_old"
    r_sh = dds.classify_sheet_exact(str(no_fill_sheet), str(p_base), size=512, step=512, min_dim=700)
    assert r_sh["full_dirty_reason"] == "shape_changed" and r_sh["skipped_small_windows"] >= 1

    # PNG verification failure cases
    assert dds._verify_png_bytes(b"")[4] == "empty_bytes"
    assert dds._verify_png_bytes(b"not-a-png")[4] == "decode_failed"
    assert dds._verify_png_bytes(_png_bytes(np.zeros((8, 8), dtype=np.uint8)))[4] == "all_zero_channel"

    # Build a realistic 2-window old/new directory pair (1 clean window, 1 dirty window) and splice tars!
    old_dir = tmp_path / "old_sheets"
    new_dir = tmp_path / "new_sheets"
    EmptyDir = tmp_path / "empty_sheets"
    old_dir.mkdir()
    new_dir.mkdir()
    EmptyDir.mkdir()

    yx_old = np.ones((140, 80, 2), dtype=np.float32)
    yx_new = yx_old.copy()
    yx_new[5, 5, 0] = 2.0
    filled = np.zeros((140, 80), dtype=bool)
    filled[5, 5] = True
    np.savez(old_dir / "PHerc1545_j01_pos.npz", yx=yx_old)
    np.savez(new_dir / "PHerc1545_j01_pos.npz", yx=yx_new, filled=filled)

    # Error checks on _collect_sheet_plan
    np.savez(old_dir / "PHerc1545_j99_pos.npz", yx=yx_old)
    with pytest.raises(FileNotFoundError, match="No \\*_pos.npz"):
        dds.main(["--new-sheets", str(EmptyDir), "--dry-run"])
    with pytest.raises(FileNotFoundError, match="--old-sheets directory not found"):
        dds.main(["--new-sheets", str(new_dir), "--old-sheets", str(tmp_path / "nope"), "--dry-run"])
    with pytest.raises(ValueError, match="missing from --new-sheets"):
        dds.main(["--new-sheets", str(new_dir), "--old-sheets", str(old_dir), "--dry-run"])

    # Dry-run planning with --allow-missing-old-sheets + custom --requests
    req_in = tmp_path / "req_in.json"
    req_in.write_text(json.dumps({
        "id": "r1",
        "items": [
            {"kind": "barrier"},
            {
                "kind": "sheet", "scroll": "PHerc1545", "volume": "vol0",
                "src": str(new_dir / "PHerc1545_j01_pos.npz"), "name": "j01",
                "out": "/vol/in/d+0", "shift": 0,
            },
        ],
    }))
    out_req = tmp_path / "out_dirty_req.json"
    out_sum = tmp_path / "out_sum.json"
    assert dds.main([
        "--old-sheets", str(old_dir), "--new-sheets", str(new_dir),
        "--allow-missing-old-sheets", "--requests", str(req_in),
        "--size", "512", "--step", "512",
        "--out-requests", str(out_req), "--out-summary", str(out_sum), "--dry-run",
    ]) == 0
    summary_data = json.loads(out_sum.read_text())
    assert summary_data["dirty_windows"] == 1 and summary_data["clean_windows"] == 1

    # Remove j99 from old_dir, add a brand-new sheet in new_dir to test new_sheet_not_in_old in plan, then remove it
    (old_dir / "PHerc1545_j99_pos.npz").unlink()
    clean_key = summary_data["sheets"][0]["clean"][0]["key"]
    dirty_key = summary_data["sheets"][0]["dirty"][0]["key"]

    old_tar = tmp_path / "old_maps.tar"
    dirty_tar = tmp_path / "dirty_maps.tar"
    _make_maps_tar(old_tar, [clean_key, dirty_key], include_dz=True, add_dir=True, add_ignored=True)
    _make_maps_tar(dirty_tar, [dirty_key], include_dz=True)

    # Duplicate member detection
    dup_tar = tmp_path / "dup.tar"
    _make_maps_tar(dup_tar, [dirty_key], duplicate_first=True)
    with pytest.raises(ValueError, match="Duplicate member"):
        dds._index_tar_members(str(dup_tar))

    # Splice failure branches (missing args, missing channel, corrupt PNG cleanup)
    with pytest.raises(ValueError, match="--splice-only requires --out-tar"):
        dds.main(["--new-sheets", str(new_dir), "--splice-only", "--size", "512", "--step", "512"])
    with pytest.raises(ValueError, match="--old-maps-tar is required"):
        dds.main(["--new-sheets", str(new_dir), "--out-tar", str(tmp_path / "x.tar"), "--size", "512", "--step", "512"])
    with pytest.raises(ValueError, match="--dirty-maps-tar is required"):
        dds.main([
            "--old-sheets", str(old_dir), "--new-sheets", str(new_dir),
            "--old-maps-tar", str(old_tar), "--out-tar", str(tmp_path / "x.tar"),
            "--size", "512", "--step", "512",
        ])

    incomplete_dirty = tmp_path / "inc_dirty.tar"
    _make_maps_tar(incomplete_dirty, [dirty_key], include_dz=False)
    with pytest.raises(RuntimeError, match="Missing .* required map"):
        dds.main([
            "--old-sheets", str(old_dir), "--new-sheets", str(new_dir),
            "--old-maps-tar", str(old_tar), "--dirty-maps-tar", str(incomplete_dirty),
            "--out-tar", str(tmp_path / "x.tar"), "--include-dz", "--size", "512", "--step", "512",
        ])

    zero_dirty = tmp_path / "zero_dirty.tar"
    _make_maps_tar(zero_dirty, [dirty_key], zero_png=True)
    with pytest.raises(RuntimeError, match="PNG verification failed"):
        dds.main([
            "--old-sheets", str(old_dir), "--new-sheets", str(new_dir),
            "--old-maps-tar", str(old_tar), "--dirty-maps-tar", str(zero_dirty),
            "--out-tar", str(tmp_path / "bad_out.tar"), "--png-only",
            "--verify-threads", "1", "--size", "512", "--step", "512",
        ])
    assert not list(tmp_path.glob("bad_out.tar.part.*"))

    # Happy-path byte-for-byte splice (multi-threaded verification + auto-detected dz.npz)
    final_tar = tmp_path / "final_maps.tar"
    assert dds.main([
        "--old-sheets", str(old_dir), "--new-sheets", str(new_dir),
        "--old-maps-tar", str(old_tar), "--dirty-maps-tar", str(dirty_tar),
        "--out-tar", str(final_tar), "--verify-threads", "2",
        "--size", "512", "--step", "512",
    ]) == 0
    assert final_tar.is_file()
    manifest = json.loads(Path(str(final_tar) + ".sha256.json").read_text())
    assert manifest["bad"] == 0
    assert manifest["files_total"] == 10  # 2 windows * (4 PNGs + 1 dz.npz)

    # __main__ entry point
    monkeypatch.setattr(
        sys, "argv",
        ["dirty_draw_splice.py", "--new-sheets", str(new_dir), "--size", "512", "--step", "512", "--dry-run"],
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "draw_opt/dirty_draw_splice.py"), run_name="__main__")
    assert exc.value.code == 0


def test_ram_budget_predictions_guard_tar_and_cli(tmp_path, monkeypatch):
    # Profile & pool helpers
    assert rb.recommend_gb_pool("flatboi_0172", 4224, 4224, 100, "solo_full") == 0.0
    assert rb.recommend_gb_pool("r1_r5", 4224, 4224, 100, "solo_full", explicit_gb=9.5) == 9.5
    assert rb.recommend_gb_pool("r1_r5", 2048, 2048, 10, "solo_full") == 6.0
    assert rb.recommend_gb_pool("r1_r5", 4224, 4224, 100, "cosched_high") == 12.0
    assert rb.recommend_gb_pool("r1_r5", 4224, 4224, 100, "solo_full") == 16.0

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert rb._is_expandable_segments(None) is True
    assert rb._is_expandable_segments(False) is False

    for only in ((5, 3), (5,), (3,)):
        p = rb.predict_job(
            {"job_kind": "r1_r5", "max_h": 4224, "max_w": 4224, "n_windows": 20,
             "only": only, "twins": True, "n_rim_windows": 10},
            rb.PROFILES["cosched_tight"],
        )
        assert p["pred_vram_gib"] > 0 and p["pred_host_gib"] > 0

    fb = rb.predict_job(
        {"job_kind": "flatboi_0172", "flatboi_shape": (512, 512, 64), "prefetch_next_flatboi": True},
        rb.PROFILES["tiny"],
    )
    assert fb["gb_pool"] == 0.0 and fb["host"]["r_flatboi"] > 0

    # Live RSS and nvidia-smi probing
    assert rb._read_proc_rss_gib(os.getpid()) > 0.0
    assert rb._read_proc_rss_gib(-99999) == 0.0

    def _mock_run(cmd, **kw):
        res = MagicMock()
        res.returncode = 0
        if "pid,used_memory" in cmd[1]:
            res.stdout = f"\n{os.getpid()}, 2048\n999999, bad\n"
        else:
            res.stdout = "184320, 4096, 180224\n"
        return res

    with patch.object(subprocess, "run", side_effect=_mock_run):
        live = rb.probe_live()
    assert live["gpu_total_gib"] == 180.0 and os.getpid() in live["compute_apps_gib"]

    # Ledger corruption handling
    bad_ledger = tmp_path / "bad_ledger.json"
    bad_ledger.write_text("[1, 2, 3]")
    with pytest.raises(ValueError, match="Expected an object"):
        rb._load_ledger_unlocked(str(bad_ledger))

    # BudgetGuard admission, dead-PID reaping, live sibling accounting, double-acquire, timeout, release
    lock_p = str(tmp_path / "budget.lock")
    led_p = str(tmp_path / "reservations.json")
    sib = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        Path(led_p).write_text(json.dumps({
            "999999999": {"job_id": "dead", "pred_vram_gib": 50.0, "pred_host_gib": 20.0},
            str(sib.pid): {"job_id": "sibling", "pred_vram_gib": 10.0, "pred_host_gib": 5.0},
        }))

        guard = rb.BudgetGuard("jobA", lock_path=lock_p, ledger_path=led_p)
        with pytest.raises(ValueError, match="No valid profiles"):
            guard.acquire({}, preferred_profiles=("invalid",))

        with patch.object(rb, "probe_live", return_value={
            "gpu_total_gib": 0.0, "gpu_used_gib": 0.0, "gpu_free_gib": 0.0,
            "host_total_gib": 64.0, "host_avail_gib": 48.0, "compute_apps_gib": {},
        }):
            with pytest.raises(RuntimeError, match="requires one GPU"):
                guard.acquire({"n_windows": 1})

        fake_live_ok = {
            "gpu_total_gib": 180.0, "gpu_used_gib": 10.0, "gpu_free_gib": 170.0,
            "host_total_gib": 256.0, "host_avail_gib": 200.0, "compute_apps_gib": {},
        }
        with patch.object(rb, "probe_live", return_value=fake_live_ok):
            prof, pred = guard.acquire({"max_h": 1024, "max_w": 1024, "n_windows": 2})
            assert prof["name"] == "solo_full"
            with pytest.raises(RuntimeError, match="release it before reuse"):
                guard.acquire({"n_windows": 1})
            # Another guard in the same PID sees existing PID reservation
            dup_guard = rb.BudgetGuard("jobDup", lock_path=lock_p, ledger_path=led_p)
            with pytest.raises(RuntimeError, match="already holds a reservation"):
                dup_guard.acquire({"n_windows": 1})
        guard.release()
        assert str(os.getpid()) not in json.loads(Path(led_p).read_text())
    finally:
        sib.kill()
        sib.wait()

    # Timeout waiting under tight VRAM
    tight_live = {
        "gpu_total_gib": 80.0, "gpu_used_gib": 75.0, "gpu_free_gib": 5.0,
        "host_total_gib": 64.0, "host_avail_gib": 40.0, "compute_apps_gib": {},
    }
    clock = iter([100.0, 135.0, 170.0])
    wait_guard = rb.BudgetGuard("jobWait", lock_path=lock_p, ledger_path=led_p)
    with patch.object(rb, "probe_live", return_value=tight_live), \
         patch.object(rb.time, "time", side_effect=lambda: next(clock)), \
         patch.object(rb.time, "sleep", return_value=None):
        with pytest.raises(TimeoutError, match="BudgetGuard timeout"):
            wait_guard.acquire({"n_windows": 1}, timeout_s=50.0)

    # inspect_r1r5_tar
    empty_tar = tmp_path / "empty.tar"
    with tarfile.open(empty_tar, "w"):
        pass
    with pytest.raises(ValueError, match="no manifest.json"):
        rb.inspect_r1r5_tar(str(empty_tar))

    r1r5_tar = tmp_path / "bundle.tar"
    with tarfile.open(r1r5_tar, "w") as tf:
        m_bytes = json.dumps({
            "job_id": "j42", "scroll": "PHerc1545",
            "zarr_url": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1545/vol.zarr/",
            "depths": [-8, -4, 0, 4, 8],
        }).encode()
        mti = tarfile.TarInfo("manifest.json")
        mti.size = len(m_bytes)
        tf.addfile(mti, io.BytesIO(m_bytes))

        npz_buf = io.BytesIO()
        np.savez(npz_buf, z=np.zeros((64, 64), dtype=np.float32), step_vox=np.float32(4.0))
        nb = npz_buf.getvalue()
        nti = tarfile.TarInfo("s1.npz")
        nti.size = len(nb)
        tf.addfile(nti, io.BytesIO(nb))

    spec = rb.inspect_r1r5_tar(str(r1r5_tar))
    assert spec["job_id"] == "j42" and spec["vol_rel"] == "PHerc1545/vol.zarr" and spec["n_depths"] == 5

    # CLI main(): default calibration, --live, --job valid, --job non-dict error, __main__
    monkeypatch.setattr(sys, "argv", ["ram_budget.py"])
    assert rb.main() == 0

    monkeypatch.setattr(sys, "argv", ["ram_budget.py", "--live"])
    with patch.object(rb, "probe_live", return_value=fake_live_ok):
        assert rb.main() == 0

    job_json = tmp_path / "job.json"
    job_json.write_text(json.dumps({"max_h": 1024, "max_w": 1024, "n_windows": 4}))
    monkeypatch.setattr(sys, "argv", ["ram_budget.py", "--job", str(job_json), "--profile", "tiny"])
    assert rb.main() == 0

    bad_job = tmp_path / "bad_job.json"
    bad_job.write_text("[1, 2]")
    monkeypatch.setattr(sys, "argv", ["ram_budget.py", "--job", str(bad_job)])
    with pytest.raises(SystemExit) as exc:
        rb.main()
    assert exc.value.code == 2

    monkeypatch.setattr(sys, "argv", ["ram_budget.py", "--profile", "solo_full"])
    with pytest.raises(SystemExit) as exc2:
        runpy.run_path(str(ROOT / "draw_opt/ram_budget.py"), run_name="__main__")
    assert exc2.value.code == 0


def test_remaining_branches_for_99_pct(tmp_path):
    # ram_budget: OSError in probe_live, FileNotFoundError in _load_ledger_unlocked,
    # no-op release(), and dead-PID reap save during failed/timeout admission
    assert rb._load_ledger_unlocked(str(tmp_path / "missing_ledger.json")) == {}
    with patch.object(subprocess, "run", side_effect=OSError("no nvidia-smi")):
        live_no_gpu = rb.probe_live()
    assert live_no_gpu["gpu_total_gib"] == 0.0

    g = rb.BudgetGuard("noop", lock_path=str(tmp_path / "l.lock"), ledger_path=str(tmp_path / "l.json"))
    g.release()  # no-op when not held

    Path(g.ledger_path).write_text(json.dumps({"999999998": {"pred_vram_gib": 10.0, "pred_host_gib": 5.0}}))
    tight_live = {
        "gpu_total_gib": 80.0, "gpu_used_gib": 79.0, "gpu_free_gib": 1.0,
        "host_total_gib": 64.0, "host_avail_gib": 40.0, "compute_apps_gib": {},
    }
    with patch.object(rb, "probe_live", return_value=tight_live):
        with pytest.raises(TimeoutError):
            g.acquire({"n_windows": 1}, timeout_s=0.0)
    assert "999999998" not in json.loads(Path(g.ledger_path).read_text())

    # dirty_draw_splice: explicit_box with existing old_path, window_box_changed,
    # brand-new sheet in old_dir/new_dir plan, duplicate window keys, missing tar files, 0-byte member
    old_d = tmp_path / "old_s"
    new_d = tmp_path / "new_s"
    old_d.mkdir()
    new_d.mkdir()
    yx_a = np.zeros((140, 140, 2), dtype=np.float32)
    yx_a[4:80, 4:80] = 1.0
    yx_b = np.zeros((140, 140, 2), dtype=np.float32)
    yx_b[8:80, 8:80] = 1.0  # shifted active bbox -> window_box_changed
    p_old = old_d / "PHerc1545_j01_pos.npz"
    p_new = new_d / "PHerc1545_j01_pos.npz"
    p_brand = new_d / "PHerc1545_j02_pos.npz"
    np.savez(p_old, yx=yx_a)
    np.savez(p_new, yx=yx_b)
    np.savez(p_brand, yx=yx_b)

    r_exp = dds.classify_sheet_exact(str(p_new), str(p_old), explicit_box=[0, 0, 512, 512])
    assert r_exp["total_windows"] == 1
    r_box_chg = dds.classify_sheet_exact(str(p_new), str(p_old), size=512, step=512)
    assert any("window_box_changed" in d["reasons"] for d in r_box_chg["dirty"])

    # Brand-new sheet j02 in new_d + missing --old-maps-tar file error
    with pytest.raises(FileNotFoundError, match="--old-maps-tar not found"):
        dds.main([
            "--old-sheets", str(old_d), "--new-sheets", str(new_d),
            "--old-maps-tar", str(tmp_path / "no_old.tar"),
            "--out-tar", str(tmp_path / "o.tar"), "--size", "512", "--step", "512",
        ])

    existing_old_tar = tmp_path / "empty_old.tar"
    _make_maps_tar(existing_old_tar, [])
    with pytest.raises(FileNotFoundError, match="--dirty-maps-tar not found"):
        dds.main([
            "--old-sheets", str(old_d), "--new-sheets", str(new_d),
            "--old-maps-tar", str(existing_old_tar),
            "--dirty-maps-tar", str(tmp_path / "no_dirty.tar"),
            "--out-tar", str(tmp_path / "o.tar"), "--size", "512", "--step", "512",
        ])

    # Duplicate window keys in --requests
    dup_req = tmp_path / "dup_req.json"
    item = {"kind": "sheet", "scroll": "PHerc1545", "volume": "v", "src": str(p_new),
            "name": "j01", "out": "/vol/in/d+0", "shift": 0, "box": [0, 0, 512, 512]}
    dup_req.write_text(json.dumps([item, item]))
    with pytest.raises(ValueError, match="Duplicate window keys"):
        dds.main(["--new-sheets", str(new_d), "--requests", str(dup_req), "--dry-run"])

    # Missing clean window in old_tar + 0-byte dirty PNG member
    clean_d = tmp_path / "clean_only"
    clean_d.mkdir()
    filled_zero = np.zeros((140, 140), dtype=bool)
    np.savez(clean_d / "PHerc1545_j01_pos.npz", yx=yx_a, filled=filled_zero)
    with pytest.raises(RuntimeError, match="Missing .* required map"):
        dds.main([
            "--new-sheets", str(clean_d), "--old-maps-tar", str(existing_old_tar),
            "--out-tar", str(tmp_path / "o.tar"), "--size", "512", "--step", "512",
        ])

    dirty_only = tmp_path / "dirty_only"
    dirty_only.mkdir()
    filled_one = np.zeros((140, 140), dtype=bool)
    filled_one[20, 20] = True
    np.savez(dirty_only / "PHerc1545_j01_pos.npz", yx=yx_a, filled=filled_one)
    # Discover key via dry-run
    sum_p = tmp_path / "dsum.json"
    dds.main(["--new-sheets", str(dirty_only), "--out-summary", str(sum_p), "--dry-run", "--size", "512", "--step", "512"])
    dkey = json.loads(sum_p.read_text())["sheets"][0]["dirty"][0]["key"]
    zero_byte_tar = tmp_path / "zb.tar"
    _make_maps_tar(zero_byte_tar, [dkey], raw_override={(dkey, "v5_fwd"): b""})
    with pytest.raises(RuntimeError, match="PNG verification failed"):
        dds.main([
            "--new-sheets", str(dirty_only), "--old-maps-tar", str(existing_old_tar),
            "--dirty-maps-tar", str(zero_byte_tar), "--out-tar", str(tmp_path / "o.tar"),
            "--size", "512", "--step", "512",
        ])

