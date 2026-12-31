"""Comprehensive offline synthetic unit tests for draw_opt screen, tuner, and single-reader modules."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import types
import zlib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import draw_opt.both10_single_reader as sr
import draw_opt.coarse_to_fine_screen as c2f
import draw_opt.sm120_ten_tune as stt

# Ensure bare imports inside draw_opt resolve to the exact same module objects.
sys.modules.setdefault("both10_single_reader", sr)
sys.modules.setdefault("coarse_to_fine_screen", c2f)
sys.modules.setdefault("sm120_ten_tune", stt)


# ---------------------------------------------------------------------------
# Minimal PNG helper + optional cv2 fallback for slim CPU-only containers
# ---------------------------------------------------------------------------


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_gray_png(path: str | Path, arr: np.ndarray) -> str:
    """Write an 8-bit or 16-bit grayscale PNG using stdlib struct + zlib."""
    a = np.asarray(arr)
    assert a.ndim == 2 and a.dtype in (np.uint8, np.uint16)
    h, w = a.shape
    bit_depth = 16 if a.dtype == np.uint16 else 8
    payload = np.asarray(a, dtype=">u2") if bit_depth == 16 else np.asarray(a, dtype=np.uint8)
    rows = b"".join(b"\x00" + payload[r].tobytes() for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, 0, 0, 0, 0)
    raw = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(rows))
        + _png_chunk(b"IEND", b"")
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(raw)
    return str(p)


def _read_gray_png_fallback(path: str, _flags: int = -1):
    p = Path(path)
    if not p.is_file():
        return None
    data = p.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    pos = 8
    w = h = bit_depth = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, bit_depth, _, _, _, _ = struct.unpack(">IIBBBBB", chunk)
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    decomp = zlib.decompress(bytes(idat))
    row_bytes = w * (2 if bit_depth == 16 else 1)
    stride = 1 + row_bytes
    out = np.empty((h, w), dtype=np.uint16 if bit_depth == 16 else np.uint8)
    for r in range(h):
        sl = decomp[r * stride + 1 : (r + 1) * stride]
        if bit_depth == 16:
            out[r] = np.frombuffer(sl, dtype=">u2").astype(np.uint16)
        else:
            out[r] = np.frombuffer(sl, dtype=np.uint8)
    return out


@pytest.fixture(autouse=True)
def _ensure_cv2_available(monkeypatch):
    """Use real cv2 when installed; provide grayscale PNG fallback in slim containers."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.IMREAD_UNCHANGED = -1
        fake_cv2.imread = _read_gray_png_fallback
        monkeypatch.setitem(sys.modules, "cv2", fake_cv2)


# ---------------------------------------------------------------------------
# Lightweight deterministic NumPy-backed FakeTorch / FakeTen / FakeBoth10
# ---------------------------------------------------------------------------


class FakeTensor:
    """Minimal NumPy-backed tensor mock supporting sm120_ten_tune & single_reader operations."""

    def __init__(self, arr, is_cuda: bool = True, mem_fmt: str = "contiguous"):
        self._arr = np.asarray(arr)
        self.is_cuda = is_cuda
        self._mem_fmt = mem_fmt

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    def numel(self) -> int:
        return int(self._arr.size)

    def __len__(self) -> int:
        return len(self._arr)

    def detach(self) -> "FakeTensor":
        return FakeTensor(self._arr.copy(), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def clone(self) -> "FakeTensor":
        return FakeTensor(self._arr.copy(), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def float(self) -> "FakeTensor":
        return FakeTensor(self._arr.astype(np.float32), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def to(self, dt) -> "FakeTensor":
        np_dt = np.float16 if dt == "float16" else np.float32
        return FakeTensor(self._arr.astype(np_dt), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def cuda(self) -> "FakeTensor":
        return FakeTensor(self._arr, is_cuda=True, mem_fmt=self._mem_fmt)

    def is_contiguous(self, memory_format: str = "contiguous") -> bool:
        return self._mem_fmt == memory_format

    def contiguous(self, memory_format: str = "contiguous") -> "FakeTensor":
        return FakeTensor(np.ascontiguousarray(self._arr), is_cuda=self.is_cuda, mem_fmt=memory_format)

    def view(self, *shape) -> "FakeTensor":
        return FakeTensor(self._arr.reshape(*shape), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def flatten(self) -> "FakeTensor":
        return FakeTensor(self._arr.reshape(-1), is_cuda=self.is_cuda, mem_fmt="contiguous")

    def abs(self) -> "FakeTensor":
        return FakeTensor(np.abs(self._arr), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def sum(self) -> "FakeTensor":
        return FakeTensor(np.array(self._arr.sum()), is_cuda=self.is_cuda)

    def max(self) -> "FakeTensor":
        return FakeTensor(np.array(self._arr.max()), is_cuda=self.is_cuda)

    def mean(self) -> "FakeTensor":
        return FakeTensor(np.array(self._arr.mean()), is_cuda=self.is_cuda)

    def item(self):
        return self._arr.item()

    def _unwrap(self, other):
        return other._arr if isinstance(other, FakeTensor) else other

    def __getitem__(self, idx) -> "FakeTensor":
        if isinstance(idx, FakeTensor):
            idx = idx._arr
        return FakeTensor(self._arr[idx], is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def __add__(self, other) -> "FakeTensor":
        return FakeTensor(self._arr + self._unwrap(other), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def __radd__(self, other) -> "FakeTensor":
        return FakeTensor(self._unwrap(other) + self._arr, is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def __sub__(self, other) -> "FakeTensor":
        return FakeTensor(self._arr - self._unwrap(other), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def __mul__(self, other) -> "FakeTensor":
        return FakeTensor(self._arr * self._unwrap(other), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def __rmul__(self, other) -> "FakeTensor":
        return FakeTensor(self._unwrap(other) * self._arr, is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def __truediv__(self, other) -> "FakeTensor":
        return FakeTensor(self._arr / self._unwrap(other), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def __pow__(self, power) -> "FakeTensor":
        return FakeTensor(self._arr ** self._unwrap(power), is_cuda=self.is_cuda, mem_fmt=self._mem_fmt)

    def __eq__(self, other):  # type: ignore[override]
        return FakeTensor(self._arr == self._unwrap(other), is_cuda=self.is_cuda)

    def __ne__(self, other):  # type: ignore[override]
        return FakeTensor(self._arr != self._unwrap(other), is_cuda=self.is_cuda)

    def __and__(self, other) -> "FakeTensor":
        return FakeTensor(np.logical_and(self._arr, self._unwrap(other)), is_cuda=self.is_cuda)


def build_fake_torch(cc=(12, 0), event_ms_seq=None):
    """Construct an offline fake `torch` module with configurable device capability."""
    mod = types.ModuleType("torch")
    mod.__version__ = "2.7.0+mock"
    mod.version = types.SimpleNamespace(cuda="12.8")
    mod.float32 = "float32"
    mod.float16 = "float16"
    mod.contiguous_format = "contiguous"
    mod.channels_last = "channels_last"
    mod.channels_last_3d = "channels_last_3d"

    @contextlib.contextmanager
    def inference_mode():
        yield

    mod.inference_mode = inference_mode

    class _Gen:
        def __init__(self, device="cpu"):
            self.device = device
            self.rng = np.random.default_rng(0)

        def manual_seed(self, seed: int):
            self.rng = np.random.default_rng(int(seed))
            return self

    mod.Generator = _Gen

    def randn(shape, generator=None, dtype=None):
        rng = generator.rng if generator is not None else np.random.default_rng(42)
        arr = rng.standard_normal(size=shape).astype(np.float32)
        return FakeTensor(arr, is_cuda=False)

    def linspace(start, end, steps):
        return FakeTensor(np.linspace(start, end, steps, dtype=np.float32), is_cuda=False)

    def exp(t: FakeTensor):
        return FakeTensor(np.exp(t._arr), is_cuda=t.is_cuda, mem_fmt=t._mem_fmt)

    def isfinite(t: FakeTensor):
        return FakeTensor(np.isfinite(t._arr), is_cuda=t.is_cuda)

    def quantile(t: FakeTensor, q: float):
        return FakeTensor(np.array(np.quantile(t._arr, q), dtype=np.float32), is_cuda=t.is_cuda)

    def compile_fn(fn, mode=None):
        def _wrapped(*args, **kwargs):
            return fn(*args, **kwargs)

        _wrapped._compile_mode = mode
        return _wrapped

    mod.randn = randn
    mod.linspace = linspace
    mod.exp = exp
    mod.isfinite = isfinite
    mod.quantile = quantile
    mod.compile = compile_fn

    # torch.nn.functional
    F = types.SimpleNamespace()

    def _conv3d(inp, weight, bias=None, **kwargs):
        out = inp._arr * float(np.mean(weight._arr))
        if bias is not None:
            out = out + float(np.mean(bias._arr))
        return FakeTensor(out, is_cuda=inp.is_cuda, mem_fmt=inp._mem_fmt)

    def _conv2d(inp, weight, bias=None, **kwargs):
        out = inp._arr * float(np.mean(weight._arr))
        if bias is not None:
            out = out + float(np.mean(bias._arr))
        return FakeTensor(out, is_cuda=inp.is_cuda, mem_fmt=inp._mem_fmt)

    def _gelu(x: FakeTensor):
        a = x._arr
        return FakeTensor(0.5 * a * (1.0 + np.tanh(0.79788456 * (a + 0.044715 * a**3))), is_cuda=x.is_cuda, mem_fmt=x._mem_fmt)

    F.conv3d = _conv3d
    F.conv2d = _conv2d
    F.gelu = _gelu
    mod.nn = types.SimpleNamespace(functional=F)

    # torch.backends
    cudnn = types.SimpleNamespace(
        benchmark=False,
        allow_tf32=False,
        deterministic=False,
        version=lambda: 90700,
    )
    cuda_matmul = types.SimpleNamespace(allow_tf32=False)
    mod.backends = types.SimpleNamespace(
        cudnn=cudnn,
        cuda=types.SimpleNamespace(matmul=cuda_matmul),
    )

    # torch.cuda
    ms_iter = iter(event_ms_seq or [])

    class _Event:
        def __init__(self, enable_timing: bool = False):
            self.enable_timing = enable_timing

        def record(self):
            return None

        def elapsed_time(self, _other) -> float:
            return float(next(ms_iter, 4.0))

    class _Stream:
        def wait_event(self, _ev):
            return None

        def record_event(self):
            return _Event()

    class _CUDAGraph:
        def replay(self):
            return None

    @contextlib.contextmanager
    def _stream_ctx(_q):
        yield

    @contextlib.contextmanager
    def _graph_ctx(_g, stream=None, capture_error_mode=None):
        yield

    cur_stream = _Stream()
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
        get_device_capability=lambda: tuple(cc),
        synchronize=lambda: None,
        max_memory_allocated=lambda: 2_500_000_000,
        max_memory_reserved=lambda: 3_000_000_000,
        Stream=_Stream,
        Event=_Event,
        CUDAGraph=_CUDAGraph,
        stream=_stream_ctx,
        graph=_graph_ctx,
        current_stream=lambda: cur_stream,
    )
    return mod


def build_fake_ten_and_both10(fail_cfg_keys=()):
    """Build synthetic `ten`, `both10`, and `reader_v5.network` modules."""
    ten_mod = types.ModuleType("ten")
    ten_mod.L2 = None

    class Steps:
        dt = "float16"

        def cl(self, x: FakeTensor) -> FakeTensor:
            return x.contiguous()

        def bend(self, y: FakeTensor, _n, _mode, bias=None) -> FakeTensor:
            return y + bias if bias is not None else y

    class Ten(Steps):
        CFG = {"e2": 2, "f1": 1}

        def __init__(self, model, half: bool = True):
            for fk in fail_cfg_keys:
                if self.CFG.get(fk) == 17:
                    raise RuntimeError(f"Unsupported synthetic CFG {fk}=17")
            self.model = model
            self.half = half
            self.cfg_snapshot = dict(self.CFG)

        def wide(self, x: FakeTensor, blocks):
            for _ in blocks:
                x = x + 0.0
            return x

        def __call__(self, x: FakeTensor):
            nb = x.shape[0]
            h, w = x.shape[-2], x.shape[-1]
            # Run a wide block so selective compile_conv is exercised during sweep too
            w2d = FakeTensor(np.ones((1, 1, 1, 1), dtype=np.float32))
            b1d = FakeTensor(np.zeros((1,), dtype=np.float32))
            x2d = FakeTensor(x._arr[:, :, 0, :, :], is_cuda=True)
            y2d = self.wide(x2d, [(w2d, b1d, 1, w2d, b1d, w2d, b1d, 0.0)])
            ink = FakeTensor(y2d._arr[:, 0, :, :].copy(), is_cuda=True)
            dz = FakeTensor(np.zeros((nb, h, w), dtype=np.float32), is_cuda=True)
            over = FakeTensor(np.ones((nb,), dtype=np.int32), is_cuda=True)
            return ink, dz, over

    class Planar(Steps):
        def __init__(self, model, half: bool = True):
            self.model = model
            self.half = half

        def __call__(self, x: FakeTensor):
            nb = x.shape[0]
            h, w = x.shape[-2], x.shape[-1]
            ink = FakeTensor(x._arr[:, 0, 0, :, :].copy(), is_cuda=True)
            over = FakeTensor(np.ones((nb,), dtype=np.int32), is_cuda=True)
            return ink, over

    ten_mod.Steps = Steps
    ten_mod.Ten = Ten
    ten_mod.Planar = Planar

    both10_mod = types.ModuleType("both10")
    both10_mod.TAG3 = "__v3g__"
    both10_mod.TAG5 = "__v5r1g__"
    both10_mod.ten = ten_mod
    both10_mod.quick10 = types.SimpleNamespace(
        fetched=[],
        fetch=lambda *paths: both10_mod.quick10.fetched.append(paths),
        wait=lambda: None,
    )
    both10_mod.planar = lambda path: {"kind": "v3_model", "path": path}
    both10_mod.load_reader = lambda path: {"kind": "v5_model", "path": path}
    both10_mod.sizes = lambda: (16, 32, 2, 4)
    both10_mod.load = lambda w5="/w/reader-v5.pt", begun=None: ["orig_load_sentinel"]

    rv5_pkg = types.ModuleType("reader_v5")
    rv5_net = types.ModuleType("reader_v5.network")
    rv5_net.load_reader = both10_mod.load_reader
    rv5_pkg.network = rv5_net

    return ten_mod, both10_mod, rv5_pkg, rv5_net


# ===========================================================================
# 1. Tests for draw_opt/both10_single_reader.py
# ===========================================================================


def test_single_reader_normalize_and_only(monkeypatch):
    monkeypatch.setenv("READERS", " V3 + V5 ")
    assert sr.normalize_readers(None) == "both"
    assert sr.readers_to_only(None) == (5, 3)

    for raw, exp_norm, exp_only in [
        ("v3", "v3", (3,)),
        ("3", "v3", (3,)),
        ("v5", "v5", (5,)),
        ("5", "v5", (5,)),
        ("both", "both", (5, 3)),
        ("v5+v3", "both", (5, 3)),
        ("5,3", "both", (5, 3)),
        ("3,5", "both", (5, 3)),
    ]:
        assert sr.normalize_readers(raw) == exp_norm
        assert sr.readers_to_only(raw) == exp_only

    with pytest.raises(ValueError, match="Unsupported READERS"):
        sr.normalize_readers("v4_invalid")


def test_single_reader_import_both10_from_kit_dir(monkeypatch, tmp_path):
    monkeypatch.delitem(sys.modules, "both10", raising=False)
    kit = tmp_path / "fake_kit"
    kit.mkdir()
    (kit / "both10.py").write_text("MARKER = 'loaded_from_kit_dir'\n", encoding="utf-8")
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(kit)])

    b = sr._import_both10(str(kit))
    assert b.MARKER == "loaded_from_kit_dir"
    # Second call hits sys.modules fast path
    assert sr._import_both10(str(kit)) is b


def test_single_reader_load_for_readers_all_modes_and_cache(monkeypatch):
    fake_torch = build_fake_torch()
    _, fake_b10, _, _ = build_fake_ten_and_both10()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    sr._clear_cache()

    # Missing READER3 raises for v3 and both, but NOT for v5
    monkeypatch.delenv("READER3", raising=False)
    with pytest.raises(RuntimeError, match="READER3 environment variable"):
        sr.load_for_readers(fake_b10, "v3")
    with pytest.raises(RuntimeError, match="READER3 environment variable"):
        sr.load_for_readers(fake_b10, "both")

    futs_v5 = sr.load_for_readers(fake_b10, "v5", w5="/tmp/fake_v5.pt", use_cache=True)
    m5, n5, n3, took5 = futs_v5[0].result(timeout=5)
    assert m5["kind"] == "v5_model" and n5 is not None and n3 is None
    assert "V5 loaded" in took5 and "V5 set up" in took5
    # Cache hit returns exact same Future
    assert sr.load_for_readers(fake_b10, "v5", w5="/tmp/fake_v5.pt", use_cache=True)[0] is futs_v5[0]

    monkeypatch.setenv("READER3", "/tmp/fake_v3.pth")
    futs_v3 = sr.load_for_readers(fake_b10, "v3", use_cache=False)
    m5_3, n5_3, n3_3, took3 = futs_v3[0].result(timeout=5)
    assert m5_3 is None and n5_3 is None and n3_3 is not None
    assert "V3 loaded" in took3 and "V3 set up" in took3

    futs_both = sr.load_for_readers(fake_b10, "both", w5="/tmp/fake_v5.pt", use_cache=True)
    mb, nb5, nb3, tookb = futs_both[0].result(timeout=5)
    assert mb is not None and nb5 is not None and nb3 is not None
    assert {"V3 loaded", "V5 loaded", "V5 set up", "waited for V3", "V3 set up"}.issubset(tookb)

    sr._clear_cache()


def test_single_reader_context_and_run_and_cli(monkeypatch, tmp_path, capsys):
    fake_torch = build_fake_torch()
    _, fake_b10, _, _ = build_fake_ten_and_both10()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("READER3", "/tmp/fake_v3.pth")

    recorded = {}

    def _fake_run(files, inp, out5, out3, **kwargs):
        # Invoke replaced B.load() inside single_reader_context to verify interception
        loaded = fake_b10.load(kwargs["w5"])[0].result(timeout=5)
        recorded["out5"] = out5
        recorded["out3"] = out3
        recorded["kwargs"] = kwargs
        recorded["loaded_tuple_len"] = len(loaded)
        return {"drawing": 0.25, "squares": 4}

    fake_b10.run = _fake_run
    monkeypatch.setitem(sys.modules, "both10", fake_b10)

    # Validation errors on missing output dirs
    with pytest.raises(ValueError, match="out3 must be provided"):
        sr.run(["a.vol"], "/in", out3=None, readers="v3", both10_mod=fake_b10)
    with pytest.raises(ValueError, match="out5 must be provided"):
        sr.run(["a.vol"], "/in", out5=None, readers="v5", both10_mod=fake_b10)
    with pytest.raises(ValueError, match="Both out5 and out3"):
        sr.run(["a.vol"], "/in", out5=str(tmp_path / "o5"), out3=None, readers="both", both10_mod=fake_b10)

    # Test leave="auto" fallback path when first import fails and dirname is added
    hook_dir = tmp_path / "hook_fallback"
    hook_dir.mkdir()
    (hook_dir / "both10_fast_hooks.py").write_text(
        "def skip_empty_tiles(f, name, z):\n    return {}\n", encoding="utf-8"
    )
    monkeypatch.delitem(sys.modules, "both10_fast_hooks", raising=False)
    monkeypatch.setattr(sr, "__file__", str(hook_dir / "both10_single_reader.py"))
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(hook_dir)])

    orig_load = fake_b10.load
    res3 = sr.run(
        ["a.vol"],
        "/in",
        out5=None,
        out3=str(tmp_path / "o3"),
        readers="v3",
        leave="auto",
        both10_mod=fake_b10,
        use_cache=False,
    )
    assert fake_b10.load is orig_load
    assert res3["readers_mode"] == "v3" and res3["only"] == [3]
    assert callable(recorded["kwargs"]["leave"])
    assert "b10_skip5_" in recorded["out5"]

    res5 = sr.run(
        ["a.vol"],
        "/in",
        out5=str(tmp_path / "o5"),
        out3=None,
        readers="v5",
        leave=None,
        both10_mod=fake_b10,
        use_cache=False,
    )
    assert res5["readers_mode"] == "v5" and res5["only"] == [5]
    assert "b10_skip3_" in recorded["out3"]

    # CLI: --dry-run
    monkeypatch.setattr(sys, "argv", ["both10_single_reader.py", "--readers", "v3", "--dry-run"])
    assert sr.main() == 0
    dry_json = json.loads(capsys.readouterr().out)
    assert dry_json["readers"] == "v3" and dry_json["only"] == [3]

    # CLI: missing --files without --dry-run -> SystemExit(2)
    monkeypatch.setattr(sys, "argv", ["both10_single_reader.py", "--readers", "v3"])
    with pytest.raises(SystemExit):
        sr.main()
    capsys.readouterr()

    # CLI: full execution
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "both10_single_reader.py",
            "--readers",
            "both",
            "--files",
            "p1.vol",
            "--inp",
            "/in",
            "--out5",
            str(tmp_path / "cli5"),
            "--out3",
            str(tmp_path / "cli3"),
            "--skip-empty",
            "--sixteen",
            "--no-twins",
        ],
    )
    assert sr.main() == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["readers_mode"] == "both"
    assert recorded["kwargs"]["sixteen"] is True
    assert recorded["kwargs"]["twins"] is False

    # __main__ guard via runpy
    monkeypatch.setattr(sys, "argv", ["both10_single_reader.py", "--readers", "v5", "--dry-run"])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_path(str(ROOT / "draw_opt" / "both10_single_reader.py"), run_name="__main__")
    assert excinfo.value.code == 0
    capsys.readouterr()


# ===========================================================================
# 2. Tests for draw_opt/sm120_ten_tune.py
# ===========================================================================


def test_sm120_gpu_query_caps_and_preset_resolution(monkeypatch):
    # 1) Valid nvidia-smi line
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **kw: "NVIDIA RTX PRO 6000 Blackwell, 12.0, 512, 95000, 97887, 14\n",
    )
    info = stt.query_gpu_info()
    assert info["available"] is True
    assert info["compute_cap"] == [12, 0]
    assert info["memory_free_mib"] == 95000

    # 2) Empty output
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "")
    assert stt.query_gpu_info()["available"] is False

    # 3) Subprocess error
    def _raise_smi(*a, **kw):
        raise FileNotFoundError("nvidia-smi missing")

    monkeypatch.setattr(subprocess, "check_output", _raise_smi)
    err_info = stt.query_gpu_info()
    assert err_info["available"] is False and "nvidia-smi missing" in err_info["error"]

    # Capability helpers & auto preset guard on sm_100 / sm_103 / sm_120 / fallback
    assert stt.is_tcgen05_cap((10, 0)) is True
    assert stt.is_tcgen05_cap((10, 3)) is True
    assert stt.is_tcgen05_cap((12, 0)) is False
    assert stt.is_sm120_cap((12, 0)) is True
    assert stt.is_sm120_cap((10, 0)) is False
    assert stt.is_sm120_cap(None) is False

    assert stt.resolve_preset("auto", cc=(10, 0)) is None
    assert stt.resolve_preset("auto", cc=(10, 3)) is None
    assert stt.resolve_preset("auto", cc=(12, 0)).name == "sm120_tuned"
    assert stt.resolve_preset("auto", cc=(8, 9)).name == "baseline"

    over = stt.resolve_preset(
        "sm120_exact",
        cc=(12, 0),
        overrides={"nb5": 8, "nb3": None, "ten_cfg": {"f1": "3d"}},
    )
    assert over.nb5 == 8 and over.nb3 == 32 and over.ten_cfg == {"f1": "3d"}

    with pytest.raises(ValueError, match="Unknown preset"):
        stt.resolve_preset("nonexistent_preset")


def test_sm120_apply_runtime_preset_and_diff_helpers(monkeypatch, tmp_path):
    fake_torch = build_fake_torch(cc=(12, 0))
    fake_ten, fake_b10, _, _ = build_fake_ten_and_both10()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # No-op preset=None
    with stt.apply_runtime_preset(None) as yielded:
        assert yielded is None

    # Full runtime preset with channels_last_3d, tf32 flags, ten_cfg, compile_scope='wide_only', both10.sizes
    pr = stt.Sm120Preset(
        name="custom_test",
        cudnn_benchmark=True,
        cudnn_allow_tf32=True,
        matmul_allow_tf32=True,
        channels_last_3d=True,
        compile_mode="max-autotune-no-cudagraphs",
        compile_scope="wide_only",
        nb5=6,
        nb3=12,
        ns=3,
        ahead=5,
        ten_cfg={"f1": "3d"},
    )
    orig_conv3d = fake_torch.nn.functional.conv3d
    orig_conv2d = fake_torch.nn.functional.conv2d
    orig_cfg = dict(fake_ten.Ten.CFG)
    orig_sizes = fake_b10.sizes

    with stt.apply_runtime_preset(pr, torch_mod=None, ten_mod=fake_ten, both10_mod=fake_b10) as active_pr:
        assert active_pr is pr
        assert fake_torch.backends.cudnn.benchmark is True
        assert fake_torch.backends.cudnn.allow_tf32 is True
        assert fake_torch.backends.cuda.matmul.allow_tf32 is True
        assert fake_ten.Ten.CFG["f1"] == "3d"
        assert fake_b10.sizes() == (6, 12, 3, 5)

        # Exercise wrapped conv3d & conv2d layout conversion
        x5 = FakeTensor(np.ones((1, 1, 2, 4, 4), dtype=np.float32), is_cuda=True, mem_fmt="contiguous")
        w5 = FakeTensor(np.ones((1, 1, 1, 1, 1), dtype=np.float32), is_cuda=True, mem_fmt="contiguous")
        y5 = fake_torch.nn.functional.conv3d(x5, w5)
        assert y5._mem_fmt == "channels_last_3d"

        x4 = FakeTensor(np.ones((1, 1, 4, 4), dtype=np.float32), is_cuda=True, mem_fmt="contiguous")
        w4 = FakeTensor(np.ones((1, 1, 1, 1), dtype=np.float32), is_cuda=True, mem_fmt="contiguous")
        y4 = fake_torch.nn.functional.conv2d(x4, w4)
        assert y4._mem_fmt == "channels_last"

        # Exercise Steps.cl preservation across 5D, 4D, and 3D tensors
        st = fake_ten.Steps()
        assert st.cl(x5)._mem_fmt == "channels_last_3d"
        assert st.cl(x4)._mem_fmt == "channels_last"
        x3 = FakeTensor(np.ones((1, 4, 4), dtype=np.float32), is_cuda=True)
        assert st.cl(x3)._mem_fmt == "contiguous"

        # Exercise compiled Ten.wide
        t_inst = fake_ten.Ten(model={})
        b1 = FakeTensor(np.zeros((1,), dtype=np.float32))
        out_w = t_inst.wide(x4, [(w4, b1, 1, w4, b1, w4, b1, 0.5)])
        assert out_w.shape == (1, 1, 4, 4)

    # Verify strict restoration on exit
    assert fake_torch.backends.cudnn.benchmark is False
    assert fake_torch.nn.functional.conv3d is orig_conv3d
    assert fake_torch.nn.functional.conv2d is orig_conv2d
    assert fake_ten.Ten.CFG == orig_cfg
    assert fake_b10.sizes is orig_sizes

    # _diff_stats: exact, non-exact, and all-nonfinite
    a = FakeTensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    b = FakeTensor(np.array([1.0, 2.5, 3.0], dtype=np.float32))
    assert stt._diff_stats(a, a)["exact"] is True
    ds = stt._diff_stats(a, b)
    assert ds["exact"] is False and ds["max_abs_diff"] == pytest.approx(0.5)
    nan_t = FakeTensor(np.array([np.nan, np.inf], dtype=np.float32))
    ds_nan = stt._diff_stats(nan_t, a[:2])
    assert ds_nan["exact"] is False and np.isinf(ds_nan["max_abs_diff"])

    # _make_inputs at small nb=1, depth=2 (tests real TILE=384 path quickly)
    inp = stt._make_inputs(1, 2, seed=7)
    assert inp.shape == (1, 1, 2, stt.TILE, stt.TILE) and inp.is_cuda

    # _bench_fn error path & _clone_out single-tensor path
    err_res = stt._bench_fn(lambda _x: (_ for _ in ()).throw(RuntimeError("kernel fail")), a, use_cudagraph=False)
    assert err_res["ok"] is False and "kernel fail" in err_res["error"]
    assert stt._clone_out(a).shape == (3,)

    # _setup_imports & _parse_combos
    kit_d = tmp_path / "kit_imp"
    kit_d.mkdir()
    norms_d = tmp_path / "norms_imp"
    monkeypatch.delenv("READER3", raising=False)
    monkeypatch.delenv("NORMS_DIR", raising=False)
    stt._setup_imports(str(kit_d), "/tmp/r3.pth", str(norms_d))
    assert norms_d.is_dir() and str(kit_d) in sys.path
    assert stt._parse_combos("4,8,1; ; 8,16,2;") == [(4, 8, 1), (8, 16, 2)]


def test_sm120_run_sweep_and_cli_main(monkeypatch, tmp_path, capsys):
    import gc

    monkeypatch.setattr(gc, "collect", lambda *a, **kw: 0)
    # Provide decreasing event times so a later Ten.CFG candidate beats baseline t/s
    ms_seq = [10.0, 10.0] + [8.0] * 10 + [5.0] * 100
    fake_torch = build_fake_torch(cc=(12, 0), event_ms_seq=ms_seq)
    fake_ten, fake_b10, rv5_pkg, rv5_net = build_fake_ten_and_both10(fail_cfg_keys=("k",))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "ten", fake_ten)
    monkeypatch.setitem(sys.modules, "both10", fake_b10)
    monkeypatch.setitem(sys.modules, "reader_v5", rv5_pkg)
    monkeypatch.setitem(sys.modules, "reader_v5.network", rv5_net)
    monkeypatch.setattr(stt, "TILE", 8)

    # Error guard 1: GPU unavailable
    monkeypatch.setattr(stt, "query_gpu_info", lambda: {"available": False})
    base_args = argparse.Namespace(
        kit_dir=str(tmp_path / "kit"),
        w5="/tmp/w5.pt",
        w3="/tmp/w3.pth",
        norms_dir=str(tmp_path / "norms"),
        min_free_vram_mb=24576,
        warmup=1,
        iters=2,
        combos="4,8,1",
        test_tf32=True,
        skip_compile=False,
        json_out=str(tmp_path / "out" / "sweep.json"),
    )
    with pytest.raises(RuntimeError, match="No GPU available"):
        stt.run_sweep(base_args)

    # Error guard 2: Insufficient VRAM
    monkeypatch.setattr(
        stt,
        "query_gpu_info",
        lambda: {"available": True, "compute_cap": [12, 0], "memory_free_mib": 1024},
    )
    with pytest.raises(RuntimeError, match="Insufficient free VRAM"):
        stt.run_sweep(base_args)

    # Valid GPU + os.nice OSError tolerance
    def _fail_nice(_n):
        raise OSError("permission denied")

    monkeypatch.setattr(os, "nice", _fail_nice)
    monkeypatch.setattr(
        stt,
        "query_gpu_info",
        lambda: {
            "available": True,
            "name": "NVIDIA RTX PRO 6000 Blackwell",
            "compute_cap": [12, 0],
            "memory_free_mib": 90000,
        },
    )

    # CLI: --sweep (runs full 5-phase sweep including tf32, compile probe, cfg sweep, batch sweep, json_out)
    json_out = tmp_path / "out" / "cli_sweep.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sm120_ten_tune.py",
            "--sweep",
            "--test-tf32",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--combos",
            "4,8,1",
            "--norms-dir",
            str(tmp_path / "norms"),
            "--json-out",
            str(json_out),
        ],
    )
    assert stt.main() == 0
    assert json_out.is_file()
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["best_preset"] is not None
    assert any(r.get("ok") is False for r in saved["cfg_sweep"])  # k=17 failure branch covered
    capsys.readouterr()

    # Also exercise torch.compile raising an exception inside Step 3 probe
    def _broken_compile(*a, **kw):
        raise RuntimeError("inductor backend unavailable")

    fake_torch.compile = _broken_compile
    err_probe_args = argparse.Namespace(**{**vars(base_args), "json_out": None, "test_tf32": False})
    rep_err = stt.run_sweep(err_probe_args)
    assert rep_err["compile_probe"]["v5_full_eager"]["ok"] is False
    assert rep_err["compile_probe"]["v5_full_cudagraph"]["ok"] is False
    assert rep_err["compile_probe"]["v5_wide_only_cg"]["ok"] is False
    capsys.readouterr()

    # CLI: --dry-run on B200 (10, 0) -> strict no-op
    monkeypatch.setattr(
        stt,
        "query_gpu_info",
        lambda: {"available": True, "name": "NVIDIA B200", "compute_cap": [10, 0], "memory_free_mib": 180000},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["sm120_ten_tune.py", "--preset", "auto", "--dry-run", "--ten-cfg-json", '{"f1":"3d"}'],
    )
    assert stt.main() == 0
    dry_b200 = json.loads(capsys.readouterr().out)
    assert dry_b200["tcgen05_card"] is True and dry_b200["resolved_preset"] is None

    # CLI: default mode (no --dry-run, no --sweep) on sm_120
    monkeypatch.setattr(
        stt,
        "query_gpu_info",
        lambda: {"available": True, "name": "RTX PRO 6000", "compute_cap": [12, 0], "memory_free_mib": 90000},
    )
    monkeypatch.setattr(sys, "argv", ["sm120_ten_tune.py", "--preset", "auto"])
    assert stt.main() == 0
    dflt_out = json.loads(capsys.readouterr().out)
    assert dflt_out["resolved_preset"]["name"] == "sm120_tuned"

    # __main__ guard via runpy (mock subprocess nvidia-smi for fresh module namespace)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **kw: "NVIDIA B200, 10.0, 100, 180000, 183359, 0\n",
    )
    monkeypatch.setattr(sys, "argv", ["sm120_ten_tune.py", "--preset", "auto", "--dry-run"])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_path(str(ROOT / "draw_opt" / "sm120_ten_tune.py"), run_name="__main__")
    assert excinfo.value.code == 0
    capsys.readouterr()


# ===========================================================================
# 3. Tests for draw_opt/coarse_to_fine_screen.py
# ===========================================================================


def test_c2f_seal_guard_hashes_grid_and_decoding(tmp_path):
    # Seal guard checks: PHerc1447, standalone 1447, and all 12 holdout cubes rejected
    for bad in ("PHerc1447_s1", "pherc1447", "scroll_1447_p2", "1447", *c2f.RESERVED_HOLDOUT_CUBES):
        with pytest.raises(c2f.SealViolationError):
            c2f.assert_not_sealed(bad)
    # Non-sealed identifiers (including 114470 superstring) pass
    for ok in ("PHerc0846A", "PHerc0172_piece114470", "PHercParis4"):
        c2f.assert_not_sealed(ok)

    # sha256_file
    assert c2f.sha256_file("") is None
    assert c2f.sha256_file(str(tmp_path / "missing.bin")) is None
    f_bin = tmp_path / "sample.bin"
    f_bin.write_bytes(b"vesuvius-c2f")
    assert len(c2f.sha256_file(str(f_bin))) == 64

    # both10_grid & full_tile_coords
    assert c2f.both10_grid(200) == [0]
    assert c2f.both10_grid(384) == [0]
    assert c2f.both10_grid(600) == [0, 192, 216]
    yx, ys, xs = c2f.full_tile_coords(600, 384)
    assert yx.shape == (3, 2) and ys == [0, 192, 216] and xs == [0]

    # tile_boxes_quarter_res validation & unaligned full dimensions
    with pytest.raises(ValueError, match="Expected positive tile dimensions"):
        c2f.tile_boxes_quarter_res(0, 100)
    with pytest.raises(ValueError, match="Expected positive tile dimensions"):
        c2f.tile_boxes_quarter_res(100, 100, h_full=500, w_full=400)
    boxes, _, _ = c2f.tile_boxes_quarter_res(150, 144, h_full=603, w_full=579)
    assert len(boxes) == 3 * 3

    # decode_both10_png: missing, 8-bit, and 16-bit
    with pytest.raises(FileNotFoundError):
        c2f.decode_both10_png(str(tmp_path / "no_such.png"))

    p8 = write_gray_png(tmp_path / "u8.png", np.array([[0, 1, 255]], dtype=np.uint8))
    prob8, mask8 = c2f.decode_both10_png(p8)
    assert mask8.tolist() == [[False, True, True]]
    assert prob8[0, 0] == 0.0 and prob8[0, 1] == 0.0 and prob8[0, 2] == pytest.approx(1.0)

    p16 = write_gray_png(tmp_path / "u16.png", np.array([[0, 65535]], dtype=np.uint16))
    prob16, mask16 = c2f.decode_both10_png(p16)
    assert mask16.tolist() == [[False, True]]
    assert prob16[0, 1] == pytest.approx(1.0)

    # load_dz_abs_max: NaN/Inf sanitization + padding when stored dz is smaller than target_hw
    dz_p = tmp_path / "dz.npz"
    np.savez(
        dz_p,
        fwd=np.array([[np.nan, -3.5], [np.inf, 1.0]], dtype=np.float32),
        rev=np.array([[2.25, -np.inf], [0.5, -4.0]], dtype=np.float32),
    )
    dz_exact = c2f.load_dz_abs_max(str(dz_p), (2, 2))
    np.testing.assert_allclose(dz_exact, np.array([[2.25, 3.5], [0.5, 4.0]], dtype=np.float32))
    dz_pad = c2f.load_dz_abs_max(str(dz_p), (4, 5))
    assert dz_pad.shape == (4, 5) and dz_pad[1, 1] == pytest.approx(4.0) and dz_pad[3, 4] == 0.0


def test_c2f_dilation_activation_ct_blocks_and_leave_hook():
    # _overlaps, dilate_grid, diff_zero_guaranteed_mask, compute_exact_diff_zero_pixel_mask errors & edges
    with pytest.raises(ValueError, match="Box count"):
        c2f._overlaps((2, 2), [(0, 0, 0, 10, 0, 10)])
    with pytest.raises(ValueError, match="2-D grid"):
        c2f.dilate_grid(np.ones((3,), dtype=bool), 1)
    with pytest.raises(ValueError, match="nonnegative halo"):
        c2f.dilate_grid(np.ones((2, 2), dtype=bool), -1)

    g0 = np.zeros((3, 3), dtype=bool)
    # Regular grid dilation (overlaps=None) + early break on all-zero grid
    assert not c2f.dilate_grid(g0, 3).any()
    g_mid = np.zeros((3, 3), dtype=bool)
    g_mid[1, 1] = True
    assert c2f.dilate_grid(g_mid, 1).all()

    with pytest.raises(ValueError, match="Mismatched tile grids"):
        c2f.diff_zero_guaranteed_mask(np.ones((2, 2), dtype=bool), np.ones((2, 3), dtype=bool))
    assert not c2f.diff_zero_guaranteed_mask(g_mid, np.ones((3, 3), dtype=bool), overlaps=None).any()
    assert c2f.diff_zero_guaranteed_mask(np.ones((2, 2), dtype=bool), np.ones((2, 2), dtype=bool), overlaps=None).all()

    with pytest.raises(ValueError, match="Scale must be positive"):
        c2f.compute_exact_diff_zero_pixel_mask(g_mid, g_mid, 384, 384, scale=0)
    with pytest.raises(ValueError, match="Tile grids do not match"):
        c2f.compute_exact_diff_zero_pixel_mask(g_mid, g_mid, 384, 384)

    # compute_tile_activation validation checks
    hq, wq = 288, 288  # 1152x1152 full -> ys=[0,192,384,576,768] (5x5 grid)
    v3 = {d: np.zeros((hq, wq), dtype=np.float32) for d in c2f.DEFAULT_DEPTHS}
    v5 = np.zeros((hq, wq), dtype=np.float32)
    mask = np.ones((hq, wq), dtype=bool)
    # Make top-left tile (0..96, 0..96) completely empty in Stage-1 mask
    mask[:96, :96] = False

    with pytest.raises(ValueError, match="v3_scope"):
        c2f.compute_tile_activation(v3, v5, mask, target_depth=4, v3_scope="bad")
    with pytest.raises(ValueError, match="min_px"):
        c2f.compute_tile_activation(v3, v5, mask, target_depth=4, min_px=0)
    with pytest.raises(ValueError, match="halo_tiles"):
        c2f.compute_tile_activation(v3, v5, mask, target_depth=4, halo_tiles=-1)
    with pytest.raises(KeyError, match="target_depth"):
        c2f.compute_tile_activation({0: v3[0]}, v5, mask, target_depth=4, v3_scope="depth")
    with pytest.raises(ValueError, match="Shape mismatch"):
        c2f.compute_tile_activation(v3, np.zeros((10, 10), dtype=np.float32), mask, target_depth=4)
    with pytest.raises(ValueError, match="dz map"):
        c2f.compute_tile_activation(
            v3, v5, mask, target_depth=4, dz_trigger=True, dz_abs_d0=np.zeros((5, 5), dtype=np.float32)
        )

    # Trigger via V3, V5(d=0), AND dz_trigger in bottom-right corner so top-left empty tile stays outside halo
    dz = np.zeros((hq, wq), dtype=np.float32)
    v3[4][260, 260] = 0.50
    v5[265, 265] = 0.60
    v5[270, 250] = 0.20  # >= thr_v5_d0 * 0.5 (0.15) but < 0.30 -> only triggers via dz!
    dz[270, 250] = 3.0
    act = c2f.compute_tile_activation(
        v3,
        v5,
        mask,
        target_depth=4,
        thr_v3=0.30,
        thr_v5_d0=0.30,
        halo_tiles=1,
        v3_scope="all5",
        dz_trigger=True,
        dz_abs_d0=dz,
        dz_min_abs=2.0,
    )
    assert act["triggered_by_v3"] >= 1
    assert act["triggered_by_v5_d0"] >= 1
    assert act["triggered_by_dz"] >= 1
    assert act["skipped_empty_tiles"] >= 1
    np.testing.assert_array_equal(c2f._unpack_bool_grid(act["active_grid_rle"]), act["_active_grid"])

    # filter_ct_blocks_for_active_tiles with 3D surface_z_minmax + out-of-range coordinate
    surf_z = np.full((36, 36, 2), np.nan, dtype=np.float32)
    surf_z[4:, 4:, 0] = 100.0
    surf_z[4:, 4:, 1] = 140.0
    blk3d = c2f.filter_ct_blocks_for_active_tiles(
        [(-500, -500), *act["active_yx"]],
        (hq * 4, wq * 4),
        block_size=64,
        pad_xy=8,
        surface_z_minmax=surf_z,
        pad_z=16,
    )
    assert blk3d["active_blocks_2d_count"] > 0
    assert blk3d["active_blocks_3d_count"] > 0

    # make_c2f_leave_hook: basename match, strict/non-strict missing piece, geometry mismatch, set/index modes
    z_obj = types.SimpleNamespace(yx=np.array(act["_yx_all"], dtype=np.int32), H=hq * 4, W=wq * 4)
    hook_bn = c2f.make_c2f_leave_hook({"/other/dir/pieceA.vol": act})
    sk_bn = hook_bn("/mnt/in/pieceA.vol", "V5 front", z_obj)
    assert len(sk_bn) == act["total_tiles"] - act["active_tiles"]
    assert hook_bn("/mnt/in/pieceA.vol", "V5 front", types.SimpleNamespace()) == {}

    with pytest.raises(KeyError, match="missing from active_tiles"):
        hook_bn("/mnt/in/unknown.vol", "V5 front", z_obj)

    hook_loose = c2f.make_c2f_leave_hook({"/other/dir/pieceA.vol": act}, strict_unknown_piece=False)
    assert hook_loose("/mnt/in/unknown.vol", "V5 front", z_obj) == {}

    z_bad_hw = types.SimpleNamespace(yx=np.array(act["_yx_all"], dtype=np.int32), H=9999, W=9999)
    with pytest.raises(ValueError, match="Wrong tile geometry"):
        hook_bn("/mnt/in/pieceA.vol", "V5 front", z_bad_hw)

    hook_set_coord = c2f.make_c2f_leave_hook({tuple(act["active_yx"][0])}, by_coord=True)
    assert len(hook_set_coord("any.vol", "V5 back", z_obj)) == act["total_tiles"] - 1

    hook_idx = c2f.make_c2f_leave_hook({0, 2}, by_coord=False, allowed_sides=None)
    sk_idx = hook_idx("any.vol", "custom_side", z_obj)
    assert 0 not in sk_idx and 2 not in sk_idx and 1 in sk_idx


def _populate_synthetic_both10_outputs(files, out5, out3, only, leave=None):
    """Write deterministic 96x96 quarter-res PNGs (384x384 full -> 1 tile) matching both10 naming."""
    hq, wq = 96, 96
    img_low = np.full((hq, wq), 20, dtype=np.uint8)  # prob ~ 0.075 (nonempty, below 0.30)
    img_hi = img_low.copy()
    img_hi[20:30, 20:30] = 200  # prob ~ 0.78

    z_stub = types.SimpleNamespace(yx=np.array([[0, 0], [0, 192]], dtype=np.int32), H=384, W=576)
    img_low_rect = np.full((96, 144), 20, dtype=np.uint8)
    img_hi_rect = img_low_rect.copy()
    img_hi_rect[20:30, 20:30] = 200  # triggers left tile (0,0), right tile (0,192) is halo

    for f in files:
        stem = f[3:-4]
        if 3 in only and out3:
            b3 = out3 + stem + "__v3g__"
            im = img_hi_rect if "dp4" in f else img_low_rect
            write_gray_png(b3 + "fwd.png", im)
            write_gray_png(b3 + "rev.png", img_low_rect)
        if 5 in only and out5:
            if leave is not None:
                leave(f, "V5 front", z_stub)
                leave(f, "V5 back", z_stub)
            b5 = out5 + stem + "__v5r1g__"
            write_gray_png(b5 + "fwd.png", img_low_rect)
            write_gray_png(b5 + "rev.png", img_low_rect)
            np.savez(
                b5 + "dz.npz",
                fwd=np.full((96, 144), 2.5, dtype=np.float32),
                rev=np.zeros((96, 144), dtype=np.float32),
            )


def test_c2f_pipeline_and_cli_commands(monkeypatch, tmp_path, capsys):
    # 1. CLI self-test
    monkeypatch.setattr(sys, "argv", ["coarse_to_fine_screen.py", "self-test"])
    assert c2f.main() == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["self_test"] == "PASS"

    # 2. _parse_sheet_depth variants
    assert c2f._parse_sheet_depth("no_double_underscore.png", "dir0") is None
    assert c2f._parse_sheet_depth("PHerc0846A__p1_dm8__v5r1g__fwd.png", "dir0") == ("PHerc0846A", "p1_", -8)
    assert c2f._parse_sheet_depth("PHerc0846A__p1_dp4__v5r1g__fwd.png", "dir0") == ("PHerc0846A", "p1_", 4)
    assert c2f._parse_sheet_depth("PHerc0846A__p1_d-4__v5r1g__fwd.png", "dir0") == ("PHerc0846A", "p1_", -4)
    assert c2f._parse_sheet_depth("PHerc0846A__p1_d+8__v5r1g__fwd.png", "dir0") == ("PHerc0846A", "p1_", 8)
    assert c2f._parse_sheet_depth("PHerc0846A__p1_s-4_x__v5r1g__fwd.png", "dir0") == ("PHerc0846A", "p1_s0_x", -4)
    assert c2f._parse_sheet_depth("PHerc0846A__p1__v5r1g__fwd.png", "dir0") == ("PHerc0846A", "p1", 0)

    # 3. CLI calibrate: empty error + complete 5-depth synthetic directory sweep
    maps_root = tmp_path / "maps"
    maps_root.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        ["coarse_to_fine_screen.py", "calibrate", "--maps-root", str(maps_root), "--dirs", "missing_dir"],
    )
    with pytest.raises(RuntimeError, match="No complete 5-depth sheets"):
        c2f.main()

    d_sub = "PHerc0846A_cal"
    p5_dir = maps_root / d_sub
    p3_dir = maps_root / "v3" / d_sub
    p5_dir.mkdir(parents=True)
    p3_dir.mkdir(parents=True)
    # Ignored files inside calibrate scan (1447 and invalid depth dm12)
    write_gray_png(p5_dir / "PHerc1447__s1_d0__v5r1g__fwd.png", np.ones((96, 144), dtype=np.uint8))
    write_gray_png(p5_dir / "PHerc0846A__s1_dm12__v5r1g__fwd.png", np.ones((96, 144), dtype=np.uint8))

    # Build a 3-tile (96x192 quarter-res -> 384x768 full, including 1 empty tile) complete 5-depth sheet
    suffixes = {-8: "dm8", -4: "dm4", 0: "dp0", 4: "dp4", 8: "dp8"}
    for d, suf in suffixes.items():
        base_name = f"PHerc0846A__sheetA_{suf}"
        im5 = np.full((96, 192), 40, dtype=np.uint8)  # prob ~ 0.15
        im3 = np.full((96, 192), 40, dtype=np.uint8)
        im5[:, :96] = 0  # make left tile (0,0) mask-empty in Stage 1 to cover `not m0[...].any(): continue`
        im3[:, :96] = 0
        if d == 4:
            # Put strong V5 off-depth ink (>= 0.50) in rightmost tile so high thr=0.80 misses it while low thr=0.05 hits
            im5[10:20, 160:175] = 220
        write_gray_png(p5_dir / f"{base_name}__v5r1g__fwd.png", im5)
        write_gray_png(p5_dir / f"{base_name}__v5r1g__rev.png", im3)
        np.savez(
            p5_dir / f"{base_name}__v5r1g__dz.npz",
            fwd=np.full((96, 192), 3.0, dtype=np.float32),
            rev=np.zeros((96, 192), dtype=np.float32),
        )
        write_gray_png(p3_dir / f"{base_name}__v3g__fwd.png", im3)
        write_gray_png(p3_dir / f"{base_name}__v3g__rev.png", im3)

    cal_out = tmp_path / "cal_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coarse_to_fine_screen.py",
            "calibrate",
            "--maps-root",
            str(maps_root),
            "--dirs",
            "missing_dir",
            d_sub,
            "--thresholds",
            "0.05",
            "0.80",
            "--halos",
            "0",
            "1",
            "--dz-trigger",
            "--out",
            str(cal_out),
        ],
    )
    assert c2f.main() == 0
    cal_data = json.loads(cal_out.read_text(encoding="utf-8"))
    assert cal_data["sheets"] == 1 and len(cal_data["rows"]) == 8
    capsys.readouterr()

    # 4. CLI plan: --height without --width error + full CPU planning
    pos_suffixes = {0: "dp0", 4: "dp4", 8: "dp8"}
    v3_specs = [f"{d}={p3_dir / f'PHerc0846A__sheetA_{suf}__v3g__fwd.png'}" for d, suf in pos_suffixes.items()]
    v5_d0_fwd = str(p5_dir / "PHerc0846A__sheetA_dp0__v5r1g__fwd.png")
    v5_d0_dz = str(p5_dir / "PHerc0846A__sheetA_dp0__v5r1g__dz.npz")
    plan_out = tmp_path / "plan_manifest.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coarse_to_fine_screen.py",
            "plan",
            "--sheet-id",
            "PHerc0846A__sheetA",
            "--v3-fwd",
            *v3_specs,
            "--off-depths",
            "4",
            "8",
            "--v5-d0-fwd",
            v5_d0_fwd,
            "--height",
            "384",
            "--out",
            str(plan_out),
        ],
    )
    with pytest.raises(ValueError, match="Provide both --height and --width"):
        c2f.main()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coarse_to_fine_screen.py",
            "plan",
            "--sheet-id",
            "PHerc0846A__sheetA",
            "--v3-fwd",
            *v3_specs,
            "--off-depths",
            "4",
            "8",
            "--v5-d0-fwd",
            v5_d0_fwd,
            "--v5-d0-dz",
            v5_d0_dz,
            "--preset",
            "safe",
            "--dz-trigger",
            "--height",
            "384",
            "--width",
            "768",
            "--out",
            str(plan_out),
        ],
    )
    assert c2f.main() == 0
    plan_manifest = json.loads(plan_out.read_text(encoding="utf-8"))
    assert plan_manifest["mode"] == c2f.MODE_ID
    capsys.readouterr()

    # 5. run_c2f_pipeline validation errors + full CLI `run` end-to-end with fake both10
    fake_torch = build_fake_torch()
    _, fake_b10, _, _ = build_fake_ten_and_both10()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def _pipeline_b10_run(files, inp, out5, out3, **kwargs):
        _pipeline_b10_run.last = "cached_state"
        _populate_synthetic_both10_outputs(files, out5, out3, kwargs["only"], leave=kwargs.get("leave"))
        return {"drawing": 0.1, "squares": len(files) * 2}

    fake_b10.run = _pipeline_b10_run
    monkeypatch.setitem(sys.modules, "both10", fake_b10)

    kit_dir = tmp_path / "kit_sha"
    kit_dir.mkdir()
    (kit_dir / "both10.py").write_text("# dummy both10 for sha256 provenance\n", encoding="utf-8")

    # Unexpected depth & missing depth errors
    with pytest.raises(ValueError, match="Unexpected depth"):
        c2f.run_c2f_pipeline(
            [{"sheet_id": "PHerc0846A__bad1", "files_by_depth": {12: "/i/a_dp12.vol"}}],
            out5_dir=str(tmp_path / "e5"),
            out3_dir=str(tmp_path / "e3"),
        )
    with pytest.raises(ValueError, match="Missing depth"):
        c2f.run_c2f_pipeline(
            [{"sheet_id": "PHerc0846A__bad2", "files_by_depth": {0: "/i/a_d0.vol"}}],
            out5_dir=str(tmp_path / "e5"),
            out3_dir=str(tmp_path / "e3"),
        )

    valid_files = {
        -8: "/i/PHerc0846A_p1_dm8.vol",
        -4: "/i/PHerc0846A_p1_dm4.vol",
        0: "/i/PHerc0846A_p1_d0.vol",
        4: "/i/PHerc0846A_p1_dp4.vol",
        8: "/i/PHerc0846A_p1_dp8.vol",
    }
    # Duplicate off-depth input across two sheets raises ValueError
    with pytest.raises(ValueError, match="Duplicate off-depth input"):
        c2f.run_c2f_pipeline(
            [
                {"sheet_id": "PHerc0846A__s1", "files_by_depth": valid_files},
                {"sheet_id": "PHerc0846A__s2", "files_by_depth": valid_files},
            ],
            out5_dir=str(tmp_path / "dup5") + "/",
            out3_dir=str(tmp_path / "dup3") + "/",
            kit_dir=str(kit_dir),
        )

    # Full CLI `run`
    sheets_json = tmp_path / "sheets.json"
    sheets_json.write_text(
        json.dumps(
            [
                {
                    "sheet_id": "PHerc0846A__p1",
                    "files_by_depth": {str(k): v for k, v in valid_files.items()},
                    "shape_hw": [384, 576],
                }
            ]
        ),
        encoding="utf-8",
    )
    out5_run = str(tmp_path / "run5") + "/"
    out3_run = str(tmp_path / "run3") + "/"
    manifest_run = tmp_path / "run_manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coarse_to_fine_screen.py",
            "run",
            "--sheets-json",
            str(sheets_json),
            "--out5",
            out5_run,
            "--out3",
            out3_run,
            "--manifest",
            str(manifest_run),
            "--kit-dir",
            str(kit_dir),
            "--preset",
            "balanced",
            "--dz-trigger",
        ],
    )
    assert c2f.main() == 0
    run_m = json.loads(manifest_run.read_text(encoding="utf-8"))
    assert run_m["mode"] == c2f.MODE_ID
    assert run_m["provenance"]["both10_sha256"] is not None
    assert run_m["extra"]["leave_hook_stats"]["calls"] == 8  # 4 off-depths x 2 sides
    capsys.readouterr()

    # __main__ guard via runpy
    monkeypatch.setattr(sys, "argv", ["coarse_to_fine_screen.py", "self-test"])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_path(str(ROOT / "draw_opt" / "coarse_to_fine_screen.py"), run_name="__main__")
    assert excinfo.value.code == 0
    capsys.readouterr()
