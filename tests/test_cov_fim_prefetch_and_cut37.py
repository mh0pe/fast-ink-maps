"""Comprehensive offline synthetic coverage tests for prefetch.shared_ct_prefetch and multidepth.multidepth_cut37."""
from __future__ import annotations

import contextlib
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import types
import zlib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import multidepth.multidepth_cut37 as md
import prefetch.shared_ct_prefetch as scp


# ===========================================================================
# Helpers & Lightweight Fakes (Zero Network, Zero GPU, Zero External .so)
# ===========================================================================


class FakeEvent:
    def __init__(self) -> None:
        self.id = id(self)


class FakeStream:
    _next_id = 100

    def __init__(self) -> None:
        FakeStream._next_id += 1
        self.cuda_stream = FakeStream._next_id
        self.waited_events: list[object] = []

    def wait_event(self, ev: object) -> None:
        self.waited_events.append(ev)

    def record_event(self) -> FakeEvent:
        return FakeEvent()


class FakeTensor:
    """NumPy-backed lightweight tensor with real ctypes memory pointers and zero-copy slice views."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr
        self.recorded_streams: list[object] = []

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    def data_ptr(self) -> int:
        return int(self._arr.ctypes.data)

    def __getitem__(self, item) -> "FakeTensor":
        return FakeTensor(self._arr[item])

    def clone(self) -> "FakeTensor":
        return FakeTensor(np.ascontiguousarray(self._arr.copy()))

    def cuda(self) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def tolist(self):
        return self._arr.tolist()

    def numpy(self) -> np.ndarray:
        return self._arr

    def record_stream(self, stream: object) -> None:
        self.recorded_streams.append(stream)


def make_fake_torch(cuda_available: bool = True, capability: tuple[int, int] = (10, 0)):
    mod = types.ModuleType("fake_torch")
    mod.uint8 = np.uint8
    mod.int32 = np.int32
    mod.int64 = np.int64

    cur_stream = FakeStream()

    class _CudaNS:
        @staticmethod
        def is_available() -> bool:
            return cuda_available

        @staticmethod
        def get_device_capability() -> tuple[int, int]:
            return capability

        @staticmethod
        def current_stream() -> FakeStream:
            return cur_stream

        @staticmethod
        def Stream() -> FakeStream:
            return FakeStream()

        @staticmethod
        @contextlib.contextmanager
        def stream(s):
            nonlocal cur_stream
            prev = cur_stream
            cur_stream = s
            try:
                yield s
            finally:
                cur_stream = prev

    mod.cuda = _CudaNS()

    @contextlib.contextmanager
    def inference_mode():
        yield

    mod.inference_mode = inference_mode

    def zeros(shape, dtype=np.uint8, device=None):
        return FakeTensor(np.zeros(shape, dtype=dtype))

    def empty(shape, dtype=np.uint8, device=None):
        return FakeTensor(np.zeros(shape, dtype=dtype))

    def from_numpy(arr: np.ndarray):
        return FakeTensor(np.ascontiguousarray(arr))

    mod.zeros = zeros
    mod.empty = empty
    mod.from_numpy = from_numpy
    return mod


class FakeVol(ctypes.Structure):
    _fields_ = [("tag", ctypes.c_int)]

    def __init__(self, me: int = 7) -> None:
        super().__init__(me)
        self.me = me
        self.keep = FakeTensor(np.zeros((4,), dtype=np.uint8))


class FakeWin(ctypes.Structure):
    _fields_ = [("h_c", ctypes.c_int), ("w_c", ctypes.c_int)]

    def __init__(self, h: int, w: int) -> None:
        super().__init__(min(h, 1 << 30), min(w, 1 << 30))
        self.h = h
        self.w = w


class _CFuncWrapper:
    def __init__(self, fn) -> None:
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class FakeExactLib:
    """In-memory ctypes simulator for cut37_exact and apply_patch."""

    def __init__(self, patches_per_shift: dict[int, list[tuple[int, int]]] | None = None, force_overflow_once: int = 0):
        self.patches_per_shift = patches_per_shift or {}
        self.force_overflow_once = force_overflow_once
        self.launch_calls = 0
        self.patch_calls = 0
        self.cut37_exact = _CFuncWrapper(self._cut37_exact)
        self.apply_patch = _CFuncWrapper(self._apply_patch)

    def _cut37_exact(
        self,
        stream,
        v_ptr,
        w_ptr,
        e37_ptr,
        e21_ptr,
        n_shifts,
        s0_arr,
        sh_arr,
        o37_ptr,
        idx0, val0, cap0,
        idx1, val1, cap1,
        idx2, val2, cap2,
        idx3, val3, cap3,
        cnt_ptr,
    ) -> int:
        self.launch_calls += 1
        w = ctypes.cast(w_ptr, ctypes.POINTER(FakeWin)).contents
        hw = int(w.h_c) * int(w.w_c)
        # Fill base 37-slice slab deterministically: slice s gets value (s + 10)
        o37 = (ctypes.c_uint8 * (37 * hw)).from_address(int(o37_ptr))
        for s in range(37):
            ctypes.memset(int(o37_ptr) + s * hw, s + 10, hw)

        idxs = [idx0, idx1, idx2, idx3]
        vals = [val0, val1, val2, val3]
        caps = [cap0, cap1, cap2, cap3]
        cnts = (ctypes.c_int64 * 4).from_address(int(cnt_ptr))

        if self.force_overflow_once > 0 and self.launch_calls == 1 and n_shifts > 0:
            cnts[0] = int(caps[0]) + self.force_overflow_once
            return 0

        for k in range(int(n_shifts)):
            sh = int(sh_arr[k])
            entries = self.patches_per_shift.get(sh, [])
            cnts[k] = len(entries)
            if idxs[k] and vals[k]:
                idx_buf = (ctypes.c_uint32 * int(caps[k])).from_address(int(idxs[k]))
                val_buf = (ctypes.c_uint8 * int(caps[k])).from_address(int(vals[k]))
                for pos, (off, val) in enumerate(entries):
                    if pos < int(caps[k]):
                        idx_buf[pos] = int(off)
                        val_buf[pos] = int(val)
        return 0

    def _apply_patch(self, stream, dst_ptr, idx_ptr, val_ptr, n) -> int:
        self.patch_calls += 1
        n_i = int(n)
        idx_buf = (ctypes.c_uint32 * n_i).from_address(int(idx_ptr))
        val_buf = (ctypes.c_uint8 * n_i).from_address(int(val_ptr))
        for t in range(n_i):
            off = int(idx_buf[t])
            ctypes.memset(int(dst_ptr) + off, int(val_buf[t]), 1)
        return 0


def make_fake_cardcut(tmp_path: Path):
    cut_h = tmp_path / "cut.h"
    if not cut_h.exists():
        cut_h.write_text("// synthetic cut.h\n", encoding="utf-8")

    mod = types.ModuleType("fake_cardcut_mod")
    mod.__file__ = str(tmp_path / "cardcut.py")

    def ok(rc: int) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA error {rc}")

    class Sheet:
        def __init__(self, src: str = "mem") -> None:
            self.src = src
            self.on = FakeTensor(np.ones((2,), dtype=np.uint8))

    class Turn:
        def __init__(self, owner, idx: int) -> None:
            self.owner = owner
            self.idx = idx
            self.finished = False

        def over(self) -> None:
            self.finished = True

    class FakeCutter:
        def __init__(self, card: bool = True, empty_vol: bool = False) -> None:
            self.card = card
            self.empty_vol = empty_vol
            self.planned_calls: list[tuple] = []
            self.cut_calls = 0
            self.done_tokens: list[int] = []

        def plan(self, S, y0, x0, h, w, shift=0, E=None, turn=None):
            self.planned_calls.append((S, y0, x0, h, w, shift, len(E)))
            W = FakeWin(h, w)
            V = None if self.empty_vol else FakeVol(me=len(self.planned_calls))
            e37 = FakeTensor(np.ascontiguousarray(E))
            ev = FakeEvent()
            return (V, W, e37, S, ev)

        def cut(self, planned):
            self.cut_calls += 1
            _V, W, _e37, _S, _ev = planned
            arr = np.broadcast_to(
                (np.arange(37, dtype=np.uint8)[:, None, None] + 10),
                (37, W.h, W.w),
            ).copy()
            return FakeTensor(arr) if self.card else arr

        def done(self, token: int) -> None:
            self.done_tokens.append(token)

    FakeCutter.__module__ = "fake_cardcut_mod"
    mod.ok = ok
    mod.Sheet = Sheet
    mod.Turn = Turn
    mod.FakeCutter = FakeCutter
    return mod


class FakeVcdLib:
    """In-memory vc_decompress library using zlib + ctypes.memmove."""

    def __init__(self) -> None:
        self.vc_decompress = _CFuncWrapper(self._vc_decompress)

    @staticmethod
    def _vc_decompress(src_ptr, clen, dst_ptr, dst_sz) -> int:
        addr = src_ptr.value if isinstance(src_ptr, ctypes.c_void_p) else int(src_ptr)
        daddr = dst_ptr.value if isinstance(dst_ptr, ctypes.c_void_p) else int(dst_ptr)
        if not addr or not daddr:
            return 0
        raw = ctypes.string_at(addr, int(clen))
        if raw.startswith(b"CORRUPT"):
            return 0
        try:
            out = zlib.decompress(raw)
        except zlib.error:
            return 0
        if len(out) != int(dst_sz):
            return 0
        ctypes.memmove(daddr, out, len(out))
        return 1


class FakeFeedLib:
    """In-memory feed.so ctypes simulator backed by a dict of S3 objects."""

    def __init__(
        self,
        store: dict[str, bytes] | None = None,
        fail_new: bool = False,
        fail_get: bool = False,
        short_read_delta: int = 0,
    ) -> None:
        self.store = dict(store or {})
        self.fail_new = fail_new
        self.fail_get = fail_get
        self.short_read_delta = short_read_delta
        self.ended = False
        self.kept_bytes = 0
        self.last_proxy: tuple[bytes, int] = (b"", 0)
        self.get_calls: list[tuple] = []

        self.feed_new = _CFuncWrapper(self._feed_new)
        self.feed_get = _CFuncWrapper(self._feed_get)
        self.feed_count = _CFuncWrapper(self._feed_count)
        self.feed_end = _CFuncWrapper(self._feed_end)
        self.feed_keep = _CFuncWrapper(self._feed_keep)
        self.feed_kept = _CFuncWrapper(self._feed_kept)

    def _feed_new(self, host, proxy_host, proxy_port, ca, threads, err_buf, err_cap):
        self.last_proxy = (proxy_host, int(proxy_port))
        if self.fail_new:
            err_buf.value = b"synthetic feed_new error"
            return 0
        return 0xBEEF

    def _feed_keep(self, h, bytes_req, name):
        self.kept_bytes = int(bytes_req)
        return self.kept_bytes

    def _feed_get(
        self, h, n, how, keys_arr,
        a_ptr, b_ptr, first_ptr, parts_ptr, off_ptr, ln_ptr, size_ptr,
        to_ptr, got_ptr, err_buf, err_cap,
    ) -> int:
        if self.fail_get:
            err_buf.value = b"synthetic feed_get error"
            return 1
        n_i = int(n)
        how_i = int(how)
        a = (ctypes.c_int64 * n_i).from_address(int(a_ptr))
        b = (ctypes.c_int64 * n_i).from_address(int(b_ptr))
        first = (ctypes.c_int64 * n_i).from_address(int(first_ptr))
        parts = (ctypes.c_int64 * n_i).from_address(int(parts_ptr))
        got = (ctypes.c_int64 * n_i).from_address(int(got_ptr))

        total_parts = sum(int(parts[i]) for i in range(n_i))
        max_idx = max([total_parts] + [int(first[i]) + int(parts[i]) for i in range(n_i)])
        off = (ctypes.c_int64 * max_idx).from_address(int(off_ptr))
        ln = (ctypes.c_int64 * max_idx).from_address(int(ln_ptr))
        size = (ctypes.c_int64 * max_idx).from_address(int(size_ptr))
        to = (ctypes.c_uint64 * max_idx).from_address(int(to_ptr))

        keys = [keys_arr[i].decode("utf-8") for i in range(n_i)]
        self.get_calls.append((how_i, keys))

        for i, key in enumerate(keys):
            k = key.strip("/")
            blob = self.store.get(k)
            if blob is None:
                got[i] = -1
                continue
            ai, bi = int(a[i]), int(b[i])
            if how_i in (0, 2):
                if ai == 0 and bi == 0:
                    sl = blob
                elif ai < 0 and bi == 0:
                    sl = blob[ai:]
                else:
                    sl = blob[ai:bi]
                if self.short_read_delta and len(sl) > self.short_read_delta:
                    sl = sl[: len(sl) - self.short_read_delta]
                p = int(first[i])
                cap = int(size[p])
                wlen = min(len(sl), cap)
                ctypes.memmove(int(to[p]), sl, wlen)
                got[i] = wlen
            elif how_i == 1:
                p0 = int(first[i])
                cnt = int(parts[i])
                for r in range(p0, p0 + cnt):
                    r_off = ai + int(off[r])
                    r_len = int(ln[r])
                    comp = blob[r_off : r_off + r_len]
                    dec = zlib.decompress(comp)
                    ctypes.memmove(int(to[r]), dec, int(size[r]))
                got[i] = cnt
        return 0

    def _feed_count(self, h, out_ptr):
        arr = (ctypes.c_int64 * 6).from_address(int(out_ptr))
        for idx, val in enumerate((1024, 2, 4, 150, 75, 1)):
            arr[idx] = val

    def _feed_kept(self, h, out_ptr):
        arr = (ctypes.c_int64 * 2).from_address(int(out_ptr))
        arr[0] = 3
        arr[1] = self.kept_bytes

    def _feed_end(self, h):
        self.ended = True


def _make_v3_zarr_json(shape=(128, 128, 128), shard=128, chunk=64) -> bytes:
    return json.dumps(
        {
            "zarr_format": 3,
            "node_type": "array",
            "shape": list(shape),
            "data_type": "uint8",
            "fill_value": 0,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [shard, shard, shard]}},
            "codecs": [
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [chunk, chunk, chunk],
                        "index_location": "end",
                        "codecs": [
                            {"name": "bytes"},
                            {"name": "vc-delta3d"},
                        ],
                    },
                }
            ],
        }
    ).encode("utf-8")


def _build_synthetic_shard(r: int, chunk_payloads: dict[tuple[int, int, int], bytes]) -> tuple[bytes, bytes]:
    """Build (full_shard_bytes, trailing_index_bytes) for an r^3 vcd3d shard."""
    table = np.full((r, r, r, 2), scp.NONE_U64, dtype="<u8")
    table[..., 1] = 0
    body = bytearray()
    for (iz, iy, ix), raw_chunk in sorted(chunk_payloads.items()):
        comp = zlib.compress(raw_chunk, level=1)
        off = len(body)
        body.extend(comp)
        table[iz, iy, ix, 0] = off
        table[iz, iy, ix, 1] = len(comp)
    crc_tail = struct.pack("<I", zlib.crc32(table.tobytes()) & 0xFFFFFFFF)
    index_bytes = table.tobytes() + crc_tail
    return bytes(body) + index_bytes, index_bytes


# ===========================================================================
# Part 1: Tests for prefetch.shared_ct_prefetch
# ===========================================================================


def test_find_ca_cert_and_so_resolvers(tmp_path, monkeypatch):
    ca_file = tmp_path / "custom_ca.pem"
    ca_file.write_text("CERT", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    assert scp._find_ca_cert() == str(ca_file)

    # Fallback via certifi module in sys.modules
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    fake_certifi = types.ModuleType("certifi")
    fake_certifi.where = lambda: str(ca_file)
    monkeypatch.setitem(sys.modules, "certifi", fake_certifi)
    orig_exists = os.path.exists
    monkeypatch.setattr(os.path, "exists", lambda p: False if p == "/etc/ssl/certs/ca-certificates.crt" else orig_exists(p))
    assert scp._find_ca_cert() == str(ca_file)

    # certifi.where() raising exception + no candidates found -> FileNotFoundError
    def _boom():
        raise RuntimeError("certifi broken")

    fake_certifi.where = _boom
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    with pytest.raises(FileNotFoundError, match="No CA certificate"):
        scp._find_ca_cert()
    monkeypatch.setattr(os.path, "exists", orig_exists)

    # resolve_feed_so & resolve_vcd_decompress branches
    bad_so = tmp_path / "bad.so"
    bad_so.write_bytes(b"not_an_elf")
    incomplete_so = tmp_path / "incomplete.so"
    incomplete_so.write_bytes(b"fake")
    good_so = tmp_path / "good.so"
    good_so.write_bytes(b"good")

    feed_lib = FakeFeedLib()
    vcd_lib = FakeVcdLib()

    def _fake_cdll(path: str):
        if path == str(bad_so):
            raise OSError("bad ELF header")
        if path == str(incomplete_so):
            return types.SimpleNamespace(only_one=1)
        if path == str(good_so):
            return types.SimpleNamespace(
                feed_new=feed_lib.feed_new,
                feed_get=feed_lib.feed_get,
                feed_count=feed_lib.feed_count,
                feed_end=feed_lib.feed_end,
                feed_keep=feed_lib.feed_keep,
                feed_kept=feed_lib.feed_kept,
                vc_decompress=vcd_lib.vc_decompress,
            )
        raise OSError("missing")

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)
    monkeypatch.setattr(scp, "DEFAULT_FEED_SO_CANDIDATES", (str(tmp_path / "nonexistent.so"),))
    monkeypatch.setattr(scp, "DEFAULT_VCD_SO_CANDIDATES", (str(tmp_path / "nonexistent.so"),))

    monkeypatch.setenv("FEED_SO", str(incomplete_so))
    with pytest.raises(FileNotFoundError, match="No compatible feed .so"):
        scp.resolve_feed_so(str(bad_so))

    monkeypatch.setenv("FEED_SO", str(good_so))
    assert scp.resolve_feed_so(str(bad_so)) == str(good_so)

    monkeypatch.setenv("VCD_SO", str(incomplete_so))
    with pytest.raises(FileNotFoundError, match="No library exporting vc_decompress"):
        scp.resolve_vcd_decompress(str(bad_so))

    monkeypatch.setenv("VCD_SO", str(good_so))
    lib, resolved_p = scp.resolve_vcd_decompress(str(bad_so))
    assert resolved_p == str(good_so)
    assert hasattr(lib, "vc_decompress")


def test_path_helpers_and_atomic_writes(tmp_path, monkeypatch):
    assert scp.vol_cache_id("").startswith("vol__0_")
    assert scp.vol_cache_id("only_head").startswith("only_head__0_")
    vid = scp.vol_cache_id("ScrollA/volumes/scan@1.vcd3d.zarr/0")
    assert vid.startswith("ScrollA__0_")

    assert scp.shard_cache_dir("/cache", "ScrollA/0/zarr.json") is None
    assert scp.shard_cache_dir("/cache", "ScrollA/0/c/1/2") is None
    sdir = scp.shard_cache_dir("/cache", "/ScrollA/0/c/1/2/3/")
    assert sdir is not None and sdir.endswith("/c/1/2/3")

    assert scp.raw_v2_cache_path("/cache", "bare_key") is None
    rp = scp.raw_v2_cache_path("/cache", "ScrollA/0/1:2:3")
    assert rp is not None and rp.endswith("/raw/1_2_3.bin")

    # Partial os.write loop + fsync=True
    dst = tmp_path / "sub" / "out.bin"
    real_write = os.write
    calls = [0]

    def _chunked_write(fd: int, buf):
        calls[0] += 1
        mv = memoryview(buf)
        if calls[0] == 1 and len(mv) > 3:
            return real_write(fd, mv[:3])
        return real_write(fd, mv)

    monkeypatch.setattr(os, "write", _chunked_write)
    scp.atomic_write_bytes(str(dst), b"hello_world", fsync=True)
    assert dst.read_bytes() == b"hello_world"
    assert calls[0] == 2

    # Short write returning 0 + OSError on close/unlink during cleanup
    monkeypatch.setattr(os, "write", lambda _fd, _buf: 0)
    real_close = os.close
    real_unlink = os.unlink

    def _close_then_raise(fd: int):
        real_close(fd)
        raise OSError("simulated close error")

    def _unlink_then_raise(p: str):
        real_unlink(p)
        raise OSError("simulated unlink error")

    monkeypatch.setattr(os, "close", _close_then_raise)
    monkeypatch.setattr(os, "unlink", _unlink_then_raise)
    with pytest.raises(OSError, match="Short write"):
        scp.atomic_write_bytes(str(tmp_path / "fail.bin"), b"abcd")

    monkeypatch.setattr(os, "write", real_write)
    monkeypatch.setattr(os, "close", real_close)
    monkeypatch.setattr(os, "unlink", real_unlink)

    jpath = tmp_path / "meta.json"
    scp.atomic_write_json(str(jpath), {"b": 2, "a": 1})
    assert json.loads(jpath.read_text(encoding="utf-8")) == {"a": 1, "b": 2}


def test_raw_s3_feed_lifecycle(tmp_path, monkeypatch):
    ca = tmp_path / "ca.pem"
    ca.write_text("CA", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca))
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")

    fake_so = str(tmp_path / "feed.so")
    Path(fake_so).write_bytes(b"so")

    # 1) feed_new failure
    fail_new_lib = FakeFeedLib(fail_new=True)
    monkeypatch.setattr(scp, "resolve_feed_so", lambda _ov=None: fake_so)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: fail_new_lib)
    with pytest.raises(OSError, match="feed_new failed"):
        scp._RawS3Feed(threads=8, feed_so=fake_so)

    # 2) Normal operations + keep_gb > 0 + error branch
    lib = FakeFeedLib(store={"vol/a": b"0123456789"})
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: lib)
    feed = scp._RawS3Feed(threads=16, feed_so=fake_so, keep_gb=0.001, keep_name="/dev/shm/test_keep")
    assert lib.last_proxy == (b"127.0.0.1", 8888)
    assert feed.memory_bytes == 1_000_000

    assert len(feed.get([], [], [], 0, [], [], [], [], [], [])) == 0
    assert feed.raw([], 16) == []
    assert len(feed.raw_ranges_into([], [], [])) == 0

    res = feed.raw([("vol/a", 2, 7), ("vol/missing", 0, 4)], room=16)
    assert res == [b"23456", None]

    # Byte-encoded key + raw_ranges_into
    dst = np.zeros(4, dtype=np.uint8)
    got = feed.raw_ranges_into([("vol/a", 0, 4)], [4], [dst.ctypes.data])
    assert int(got[0]) == 4
    assert dst.tobytes() == b"0123"

    # Byte key directly to feed.get
    got_b = feed.get([b"vol/a"], [0], [3], 0, [0], [1], [0], [0], [4], [dst.ctypes.data])
    assert int(got_b[0]) == 3

    stats = feed.count()
    assert stats["bytes"] == 1024
    assert stats["keep_hits"] == 3
    assert stats["keep_bytes"] == 1_000_000

    lib.fail_get = True
    with pytest.raises(OSError, match="feed_get"):
        feed.raw([("vol/a", 0, 2)], room=8)

    feed.close()
    assert lib.ended
    feed.close()  # idempotent second close


def test_fd_cache_concurrency_and_edge_cases(tmp_path, monkeypatch):
    f1 = tmp_path / "f1.seg"
    f2 = tmp_path / "f2.seg"
    f1.write_bytes(b"0123456789abcdef")
    f2.write_bytes(b"fedcba9876543210")

    cache = scp._FdCache(max_fds=1)

    # Multi-chunk short pread loop
    real_pread = os.pread
    pread_calls = [0]

    def _short_pread(fd: int, rem: int, pos: int) -> bytes:
        pread_calls[0] += 1
        return real_pread(fd, min(3, rem), pos)

    monkeypatch.setattr(os, "pread", _short_pread)
    assert cache.pread(str(f1), 8, 2) == b"23456789"
    assert pread_calls[0] == 3
    # Second pread hits cached fd in _acquire
    assert cache.pread(str(f1), 4, 0) == b"0123"
    monkeypatch.setattr(os, "pread", real_pread)

    # Truncated read past EOF -> complete=False evicts fd from cache
    short_data = cache.pread(str(f1), 32, 10)
    assert short_data == b"abcdef"
    assert str(f1) not in cache._fds

    # Populate f1, then evict by opening f2 when f1 is idle
    assert cache.pread(str(f1), 4, 0) == b"0123"
    assert cache.pread(str(f2), 4, 0) == b"fedc"
    assert str(f1) not in cache._fds and str(f2) in cache._fds

    # Active reader on f2 while f1 evicts f2 + drop() on missing/busy/idle
    cache.drop(str(tmp_path / "missing.seg"))
    fd2 = cache._acquire(str(f2))
    fd2_dup = cache._acquire(str(f2))  # two active readers on fd2
    assert fd2 == fd2_dup
    cache._release(str(f2), fd2_dup, True)  # _readers[fd2] still 1 -> early return
    assert cache.pread(str(f1), 2, 0) == b"01"  # evicts busy fd2 without closing it yet
    cache._release(str(f2), fd2, True)  # last reader closes retired fd2

    # drop() when busy vs idle
    fd1 = cache._acquire(str(f1))
    cache.drop(str(f1))  # busy: removed from _fds, closed on release
    cache._release(str(f1), fd1, True)

    assert cache.pread(str(f1), 2, 0) == b"01"
    cache.drop(str(f1))  # idle: closed immediately

    # Concurrent open race: another thread populates cache._fds[path] during os.open
    real_open = os.open

    def _racing_open(path: str, flags: int):
        winner_fd = real_open(path, flags)
        cache._fds[path] = winner_fd
        return real_open(path, flags)

    monkeypatch.setattr(os, "open", _racing_open)
    assert cache.pread(str(f1), 4, 0) == b"0123"
    monkeypatch.setattr(os, "open", real_open)

    # Close-during-open race
    cache2 = scp._FdCache(max_fds=2)

    def _close_mid_open(path: str, flags: int):
        fd = real_open(path, flags)
        cache2.close()
        return fd

    monkeypatch.setattr(os, "open", _close_mid_open)
    assert cache2.pread(str(f1), 4, 0) == b"0123"
    assert len(cache2._fds) == 0
    monkeypatch.setattr(os, "open", real_open)

    cache.close()
    with pytest.raises(ValueError, match="closed descriptor cache"):
        cache.pread(str(f1), 2, 0)

    # _close_fd ignores OSError on invalid fd
    scp._FdCache._close_fd(-999)


def test_shard_seg_index_and_shared_disk_feed_modes(tmp_path, monkeypatch):
    vcd_lib = FakeVcdLib()
    monkeypatch.setattr(scp, "resolve_vcd_decompress", lambda _ov=None: (vcd_lib, "/mock/libvcd.so"))

    # _ShardSegIndex missing dir + invalid filenames + TTL hit + invalidate
    sidx = scp._ShardSegIndex(ttl_s=60.0)
    assert sidx.lookup_range(str(tmp_path / "no_such_dir"), 0, 10) is None

    vol = "ScrollX/volumes/scan.vcd3d.zarr/0"
    vdir = Path(scp.vol_cache_dir(str(tmp_path), vol))
    sdir0 = Path(scp.shard_cache_dir(str(tmp_path), f"{vol}/c/0/0/0"))
    sdir1 = Path(scp.shard_cache_dir(str(tmp_path), f"{vol}/c/0/0/1"))
    sdir0.mkdir(parents=True, exist_ok=True)
    sdir1.mkdir(parents=True, exist_ok=True)
    (sdir0 / "ignore.txt").write_bytes(b"x")
    (sdir0 / "badname.seg").write_bytes(b"x")

    # Build 10 compressed chunks in shard 0/0/0 (with a >64KB gap before chunk 9)
    # and 2 compressed chunks in shard 0/0/1 so multi-group & multi-batch paths execute.
    chunk_sz = 32
    chunks_s0 = [bytes([(i * 17 + k) % 251 for k in range(chunk_sz)]) for i in range(10)]
    comp_s0 = [zlib.compress(c, level=1) for c in chunks_s0]

    seg_body0 = bytearray()
    offs_s0: list[tuple[int, int]] = []
    for i in range(9):
        o = len(seg_body0)
        seg_body0.extend(comp_s0[i])
        offs_s0.append((o, len(comp_s0[i])))
    # Add 70,000-byte padding so chunk 9 starts a separate >64 KiB pread run in _read_group
    seg_body0.extend(b"\x00" * 70000)
    o9 = len(seg_body0)
    seg_body0.extend(comp_s0[9])
    offs_s0.append((o9, len(comp_s0[9])))

    seg0_path = sdir0 / f"{0:012d}_{len(seg_body0):012d}.seg"
    seg0_path.write_bytes(bytes(seg_body0))

    chunks_s1 = [bytes([(100 + i + k) % 251 for k in range(chunk_sz)]) for i in range(2)]
    comp_s1 = [zlib.compress(c, level=1) for c in chunks_s1]
    seg_body1 = comp_s1[0] + comp_s1[1]
    offs_s1 = [(0, len(comp_s1[0])), (len(comp_s1[0]), len(comp_s1[1]))]
    seg1_path = sdir1 / f"{0:012d}_{len(seg_body1):012d}.seg"
    seg1_path.write_bytes(seg_body1)

    # Cached metadata & shard index tail on disk
    (vdir / "zarr.json").write_bytes(b'{"zarr_format":3}')
    (sdir0 / "index.bin").write_bytes(b"HEADER_TAIL16BYTES!!")

    # Fallback S3 store covering misses (including 18 contiguous chunks in shard 0/0/2 + 1 in 0/0/3)
    miss_chunks_2 = [bytes([(200 + i) % 251]) * chunk_sz for i in range(18)]
    comp_m2 = [zlib.compress(c, level=1) for c in miss_chunks_2]
    shard2_bytes = b"".join(comp_m2)
    m2_offs = []
    pos = 0
    for c in comp_m2:
        m2_offs.append((pos, len(c)))
        pos += len(c)

    comp_m3 = zlib.compress(b"\x77" * chunk_sz, level=1)

    v2_vol = "ScrollV2/0"
    v2_raw_hit = b"A" * 64
    v2_raw_miss = b"B" * 64
    v2_hit_path = Path(scp.raw_v2_cache_path(str(tmp_path), f"{v2_vol}/0.0.0"))
    v2_hit_path.parent.mkdir(parents=True, exist_ok=True)
    v2_hit_path.write_bytes(v2_raw_hit)

    s3_store = {
        f"{vol}/.zarray": b'{"zarr_format":2}',
        f"{vol}/c/0/0/2": shard2_bytes,
        f"{vol}/c/0/0/3": comp_m3,
        f"{v2_vol}/0.0.1": v2_raw_miss,
    }
    fb_lib = FakeFeedLib(store=s3_store)
    fake_so = str(tmp_path / "feed.so")
    Path(fake_so).write_bytes(b"so")
    monkeypatch.setattr(scp, "resolve_feed_so", lambda _ov=None: fake_so)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: fb_lib)

    # 1) Test offline_only=True raising FileNotFoundError on miss
    offline_feed = scp.SharedDiskFeed(cache_dir=str(tmp_path), offline_only=True, unpack_threads=1)
    assert offline_feed.raw([], 32) == []
    assert len(offline_feed.get([], [], [], 0, [], [], [], [], [], [])) == 0
    assert offline_feed.raw([(f"{vol}/zarr.json", 0, 0)], 64) == [b'{"zarr_format":3}']
    with pytest.raises(FileNotFoundError, match="offline_only=True"):
        offline_feed.raw([(f"{vol}/not_cached", 0, 4)], 64)
    with pytest.raises(ValueError, match="Unsupported how=9"):
        offline_feed.get(["k"], [0], [0], 9, [0], [1], [0], [0], [4], [0])
    offline_feed.close()

    # 2) Full SharedDiskFeed with lazy _RawS3Feed fallback & write_through=True
    sdf = scp.SharedDiskFeed(cache_dir=str(tmp_path), unpack_threads=4, write_through=True)

    # how=0: zarr.json hit, index.bin tail hit, .seg range hit, raw v2 hit, index too-short miss, S3 miss
    raw_res = sdf.raw(
        [
            (f"{vol}/zarr.json", 0, 0),
            (f"{vol}/c/0/0/0", -13, 0),
            (f"{vol}/c/0/0/0", offs_s0[0][0], offs_s0[0][0] + offs_s0[0][1]),
            (f"{v2_vol}/0.0.0", 0, 0),
            (f"{vol}/c/0/0/0", -999, 0),  # index.bin shorter than 999 -> miss -> S3 404 -> None
            (f"{vol}/.zarray", 0, 0),     # disk miss -> S3 hit
        ],
        room=128,
    )
    assert raw_res[0] == b'{"zarr_format":3}'
    assert raw_res[1] == b"TAIL16BYTES!!"
    assert raw_res[2] == comp_s0[0]
    assert raw_res[3] == v2_raw_hit
    assert raw_res[4] is None
    assert raw_res[5] == b'{"zarr_format":2}'

    # how=0 when cached item exceeds room -> falls back to S3
    small_buf = np.zeros(4, dtype=np.uint8)
    sdf.get([f"{vol}/zarr.json"], [0], [0], 0, [0], [1], [0], [0], [4], [small_buf.ctypes.data])

    # how=2: raw v2 hit (0.0.0) + miss (0.0.1) with write_through=True
    out_v2 = np.zeros((2, 64), dtype=np.uint8)
    ptrs_v2 = [out_v2[0].ctypes.data, out_v2[1].ctypes.data]
    got_v2 = sdf.get(
        [f"{v2_vol}/0.0.0", f"{v2_vol}/0.0.1"],
        [0, 0], [0, 0], 2,
        [0, 1], [1, 1], [0, 0], [0, 0],
        [64, 64], ptrs_v2,
    )
    assert got_v2.tolist() == [64, 64]
    assert out_v2[0].tobytes() == v2_raw_hit
    assert out_v2[1].tobytes() == v2_raw_miss
    # Verify write_through persisted 0.0.1 to disk!
    assert Path(scp.raw_v2_cache_path(str(tmp_path), f"{v2_vol}/0.0.1")).read_bytes() == v2_raw_miss

    # how=1: 10 hits in sdir0 (reverse-ordered to test sorting + gap splitting) +
    #        2 hits in sdir1 (>=12 total hits -> parallel _read_group AND parallel _dec_batch!) +
    #        18 contiguous misses in 0/0/2 (tests m>1 & run%16==0 split!) + 1 miss in 0/0/3
    n_total_parts = 10 + 2 + 18 + 1
    dst_all = np.zeros((n_total_parts, chunk_sz), dtype=np.uint8)
    dst_ptrs = [dst_all[k].ctypes.data for k in range(n_total_parts)]
    dst_sizes = [chunk_sz] * n_total_parts

    # Key 0: sdir0 (10 parts, reversed order)
    s0_rev = list(reversed(range(10)))
    offs_vec = [offs_s0[i][0] for i in s0_rev]
    lns_vec = [offs_s0[i][1] for i in s0_rev]
    # Key 1: sdir1 (2 parts)
    offs_vec.extend([offs_s1[0][0], offs_s1[1][0]])
    lns_vec.extend([offs_s1[0][1], offs_s1[1][1]])
    # Key 2: 0/0/2 (18 misses)
    offs_vec.extend([o for o, _l in m2_offs])
    lns_vec.extend([l for _o, l in m2_offs])
    # Key 3: 0/0/3 (1 miss)
    offs_vec.append(0)
    lns_vec.append(len(comp_m3))

    sdf.get(
        [f"{vol}/c/0/0/0", f"{vol}/c/0/0/1", f"{vol}/c/0/0/2", f"{vol}/c/0/0/3"],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        1,
        [0, 10, 12, 30],
        [10, 2, 18, 1],
        offs_vec,
        lns_vec,
        dst_sizes,
        dst_ptrs,
    )

    for idx_part, orig_idx in enumerate(s0_rev):
        assert dst_all[idx_part].tobytes() == chunks_s0[orig_idx]
    assert dst_all[10].tobytes() == chunks_s1[0]
    assert dst_all[11].tobytes() == chunks_s1[1]
    for m_i in range(18):
        assert dst_all[12 + m_i].tobytes() == miss_chunks_2[m_i]
    assert dst_all[30].tobytes() == b"\x77" * chunk_sz

    st = sdf.stats_ext()
    assert st["disk_hits"] >= 16
    assert st["s3_fallback_calls"] >= 2

    # Truncated .seg file during _read_seg_bytes and during how=1 _read_group -> demotes to miss_reqs
    sdir3 = Path(scp.shard_cache_dir(str(tmp_path), f"{vol}/c/0/0/3"))
    sdir3.mkdir(parents=True, exist_ok=True)
    trunc_seg = sdir3 / f"{0:012d}_{len(comp_m3):012d}.seg"
    trunc_seg.write_bytes(comp_m3[:2])  # shorter than advertised filename!
    sdf._seg_idx.invalidate(str(sdir3))
    assert sdf._read_seg_bytes(str(sdir3), 0, len(comp_m3)) is None

    # Prime _seg_idx then truncate file so how=1 _read_group hits short blob -> local_fail -> S3 fallback!
    trunc_seg.write_bytes(comp_m3)
    sdf._seg_idx.invalidate(str(sdir3))
    assert sdf._seg_idx.lookup_range(str(sdir3), 0, len(comp_m3)) is not None
    sdf._fds.drop(str(trunc_seg))
    trunc_seg.unlink()  # pread raises OSError inside _read_group -> local_fail -> S3 fallback succeeds!
    out_single = np.zeros(chunk_sz, dtype=np.uint8)
    sdf.get(
        [f"{vol}/c/0/0/3"], [0], [len(comp_m3)], 1,
        [0], [1], [0], [len(comp_m3)], [chunk_sz], [out_single.ctypes.data],
    )
    assert out_single.tobytes() == b"\x77" * chunk_sz

    # Corrupt cached .seg chunk -> vc_decompress returns 0 -> raises IOError
    sdir_bad = Path(scp.shard_cache_dir(str(tmp_path), f"{vol}/c/9/9/9"))
    sdir_bad.mkdir(parents=True, exist_ok=True)
    bad_payload = b"CORRUPT_CHUNK_BYTES"
    (sdir_bad / f"{0:012d}_{len(bad_payload):012d}.seg").write_bytes(bad_payload)
    with pytest.raises(IOError, match="failed vc_decompress"):
        sdf.get(
            [f"{vol}/c/9/9/9"], [0], [len(bad_payload)], 1,
            [0], [1], [0], [len(bad_payload)], [chunk_sz], [out_single.ctypes.data],
        )

    sdf.close()
    assert fb_lib.ended
    # Verify __del__ suppresses any unexpected close() error cleanly
    sdf.close = lambda: (_ for _ in ()).throw(RuntimeError("ignore in del"))
    sdf.__del__()


def test_read_raw_disk_oserror_and_injected_fallback(tmp_path, monkeypatch):
    vcd_lib = FakeVcdLib()
    monkeypatch.setattr(scp, "resolve_vcd_decompress", lambda _ov=None: (vcd_lib, "/mock/libvcd.so"))

    vol = "ErrVol/0"
    vdir = Path(scp.vol_cache_dir(str(tmp_path), vol))
    sdir = Path(scp.shard_cache_dir(str(tmp_path), f"{vol}/c/0/0/0"))
    sdir.mkdir(parents=True, exist_ok=True)
    (vdir / "zarr.json").write_bytes(b"{}")
    (sdir / "index.bin").write_bytes(b"0123456789")
    rp = Path(scp.raw_v2_cache_path(str(tmp_path), f"{vol}/0.0.0"))
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_bytes(b"raw")
    seg_p = sdir / f"{0:012d}_{10:012d}.seg"
    seg_p.write_bytes(b"0123456789")

    ext_fb = types.SimpleNamespace(closed=False, count=lambda: {"bytes": 7})
    sdf = scp.SharedDiskFeed(cache_dir=str(tmp_path), unpack_threads=1, fallback_feed=ext_fb)
    assert sdf._get_fallback() is ext_fb
    assert sdf.count()["bytes"] == 7

    # Simulate OSError on open() and _fds.pread()
    def _fail_open(*_a, **_kw):
        raise OSError("io err")

    monkeypatch.setattr("builtins.open", _fail_open)
    assert sdf._read_raw_disk(f"{vol}/zarr.json", 0, 0) is None
    assert sdf._read_raw_disk(f"{vol}/c/0/0/0", -4, 0) is None
    assert sdf._read_raw_disk(f"{vol}/0.0.0", 0, 0) is None

    assert sdf._seg_idx.lookup_range(str(sdir), 0, 10) is not None
    monkeypatch.setattr(sdf._fds, "pread", _fail_open)
    assert sdf._read_raw_disk(f"{vol}/c/0/0/0", 0, 5) is None
    assert sdf._read_raw_disk("no_slash_key", 0, 0) is None

    sdf.close()
    assert not ext_fb.closed  # external fallback_feed is not owned


def test_box_shard_parsers_and_cached_volume_meta(tmp_path):
    assert scp.parse_box("0:64, 64:128, 10:20") == (slice(0, 64), slice(64, 128), slice(10, 20))
    with pytest.raises(ValueError, match="--box must be"):
        scp.parse_box("0:64,0:64")
    with pytest.raises(ValueError, match="Invalid range"):
        scp.parse_box("0:64:2,0:64,0:64")
    with pytest.raises(ValueError, match="Empty/inverted"):
        scp.parse_box("64:64,0:64,0:64")

    assert scp.chunks_for_box((128, 128, 128), 64, (slice(0, 65), slice(0, 64), slice(0, 64))) == [
        (0, 0, 0),
        (1, 0, 0),
    ]
    assert scp.chunks_for_box((128, 128, 128), 64, (slice(200, 260), slice(0, 64), slice(0, 64))) == []

    assert scp.parse_shard_spec(None) == (0, 1)
    assert scp.parse_shard_spec("2/4") == (2, 4)
    with pytest.raises(ValueError, match="must be i/N"):
        scp.parse_shard_spec("2")
    with pytest.raises(ValueError, match="Invalid --shard-idx"):
        scp.parse_shard_spec("4/4")

    # CachedVolumeMeta cases:
    # 1) S3 v3 fetch -> persists zarr.json, then second init loads directly from disk
    v3_meta = _make_v3_zarr_json(shape=(128, 128, 128), shard=128, chunk=64)
    c00 = b"X" * (64**3)
    shard_bytes, idx_bytes = _build_synthetic_shard(2, {(0, 0, 0): c00, (0, 0, 1): c00})

    v2_meta_raw = json.dumps(
        {"zarr_format": 2, "shape": [128, 128, 128], "chunks": [64, 64, 64], "compressor": None, "filters": None}
    ).encode("utf-8")
    v2_meta_comp = json.dumps(
        {"zarr_format": 2, "shape": [128, 128, 128], "chunks": [64, 64, 64], "compressor": {"id": "zstd"}}
    ).encode("utf-8")

    class _DictRawFeed:
        def __init__(self, d: dict[str, bytes]):
            self.d = d

        def raw(self, reqs, room):
            out = []
            for key, a, b in reqs:
                blob = self.d.get(key.strip("/"))
                if blob is None:
                    out.append(None)
                elif a < 0 and b == 0:
                    out.append(blob[a:])
                elif a == 0 and b == 0:
                    out.append(blob)
                else:
                    out.append(blob[a:b])
            return out

        def raw_ranges_into(self, reqs, rooms, ptrs):
            got = np.zeros(len(reqs), dtype="i8")
            for i, ((key, a, b), room, ptr) in enumerate(zip(reqs, rooms, ptrs)):
                blob = self.d.get(key.strip("/"))
                if blob is None:
                    got[i] = -1
                    continue
                sl = blob if (a == 0 and b == 0) else blob[a:b]
                n = min(len(sl), int(room))
                ctypes.memmove(int(ptr), sl, n)
                got[i] = n
            return got

    store = {
        "ScrollA/vol.vcd3d.zarr/0/zarr.json": v3_meta,
        "ScrollA/vol.vcd3d.zarr/0/c/0/0/0": shard_bytes,
        "ScrollA/vol.vcd3d.zarr/0/c/0/0/2": b"truncated_idx",
        "ScrollB/scan-masked.zarr/0/.zarray": v2_meta_raw,
        "ScrollB/scan-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json": v3_meta,
        "ScrollC/raw_v2.zarr/0/.zarray": v2_meta_raw,
        "ScrollD/comp_v2.zarr/0/.zarray": v2_meta_comp,
    }
    dfeed = _DictRawFeed(store)

    vm1 = scp.CachedVolumeMeta("ScrollA/vol.vcd3d.zarr/0", dfeed, str(tmp_path))
    assert vm1.v3 and vm1.r == 2
    # Reload from persisted disk zarr.json without S3
    vm1_disk = scp.CachedVolumeMeta("ScrollA/vol.vcd3d.zarr/0", _DictRawFeed({}), str(tmp_path))
    assert vm1_disk.v3 and vm1_disk.sh == (128, 128, 128)

    # Missing both zarr.json and .zarray
    with pytest.raises(FileNotFoundError, match="Neither zarr.json nor .zarray"):
        scp.CachedVolumeMeta("Missing/0", dfeed, str(tmp_path))

    # Auto-upgrade -masked.zarr/0 -> sibling .vcd3d.zarr/0
    vm_upg = scp.CachedVolumeMeta("ScrollB/scan-masked.zarr/0", dfeed, str(tmp_path))
    assert vm_upg.v3 and "vcd3d.zarr" in vm_upg.path

    # Plain raw v2 and compressed v2
    vm_v2 = scp.CachedVolumeMeta("ScrollC/raw_v2.zarr/0", dfeed, str(tmp_path))
    assert not vm_v2.v3 and vm_v2.raw_v2
    vm_v2.ensure_indices([(0, 0, 0)])  # early no-op on v2

    vm_comp = scp.CachedVolumeMeta("ScrollD/comp_v2.zarr/0", dfeed, str(tmp_path))
    assert not vm_comp.v3 and not vm_comp.raw_v2

    # ensure_indices: corrupt on-disk index falls through to S3; missing shard -> None; truncated S3 -> IOError
    vm1.ensure_indices([])  # empty no-op
    bad_idx_p = Path(scp.vol_cache_dir(str(tmp_path), vm1.path)) / "c" / "0" / "0" / "0" / "index.bin"
    bad_idx_p.parent.mkdir(parents=True, exist_ok=True)
    bad_idx_p.write_bytes(b"wrong_len")
    # Remove file before ensure_indices writes atomic index, after testing corrupt length fallback
    vm1.ensure_indices([(0, 0, 0), (0, 0, 1)])
    assert vm1.ix[(0, 0, 0)] is not None
    assert vm1.ix[(0, 0, 1)] is None
    # Overwrite index.bin with exact valid bytes and load in fresh instance (hits disk index.bin branch!)
    bad_idx_p.write_bytes(idx_bytes)
    vm1_disk.ensure_indices([(0, 0, 0)])
    assert vm1_disk.ix[(0, 0, 0)] is not None
    # Repeat call hits `q in self.ix`
    vm1_disk.ensure_indices([(0, 0, 0)])

    with pytest.raises(IOError, match="Truncated shard index"):
        vm1.ensure_indices([(0, 0, 2)])


def test_prefetch_to_shared_eviction_and_cli(tmp_path, monkeypatch, capsys):
    # Prepare synthetic v3 volume with 2 disjoint spans (> max_gap_bytes apart) + 1 coalesced span + empty chunks
    v3_meta = _make_v3_zarr_json(shape=(128, 256, 128), shard=128, chunk=64)
    small_chunk = b"Z" * 128
    comp_a = zlib.compress(b"A" * 128, level=1)
    comp_b = zlib.compress(b"B" * 128, level=1)
    comp_c = zlib.compress(b"C" * 128, level=1)

    # Shard (0, 0, 0): chunk (0,0,0) at 0, chunk (0,0,1) right after it (coalesced!),
    # chunk (0,1,0) after a 100,000-byte gap (separate segment!)
    table0 = np.full((2, 2, 2, 2), scp.NONE_U64, dtype="<u8")
    table0[..., 1] = 0
    body0 = bytearray()
    table0[0, 0, 0] = [len(body0), len(comp_a)]
    body0.extend(comp_a)
    table0[0, 0, 1] = [len(body0), len(comp_b)]
    body0.extend(comp_b)
    body0.extend(b"\x00" * 100000)
    table0[0, 1, 0] = [len(body0), len(comp_c)]
    body0.extend(comp_c)
    idx0 = table0.tobytes() + struct.pack("<I", 0)
    shard0 = bytes(body0) + idx0

    # Shard (0, 1, 0): 1 chunk so multi-worker ThreadPoolExecutor (len(todo) >= 2) runs!
    shard1, _idx1 = _build_synthetic_shard(2, {(0, 0, 0): small_chunk})

    # Raw Zarr v2 volume with tiny chunk=4 (4^3 = 64 bytes)
    v2_raw_meta = json.dumps(
        {"zarr_format": 2, "shape": [8, 8, 8], "chunks": [4, 4, 4], "compressor": None, "filters": None}
    ).encode("utf-8")
    v2_comp_meta = json.dumps(
        {"zarr_format": 2, "shape": [8, 8, 8], "chunks": [4, 4, 4], "compressor": {"id": "lz4"}}
    ).encode("utf-8")

    store = {
        "V3Vol/0/zarr.json": v3_meta,
        "V3Vol/0/c/0/0/0": shard0,
        "V3Vol/0/c/0/1/0": shard1,
        "V2Raw/0/.zarray": v2_raw_meta,
        "V2Raw/0/0.0.0": b"R" * 64,
        "V2Raw/0/0.0.1": b"S" * 64,
        "V2Comp/0/.zarray": v2_comp_meta,
    }

    ca = tmp_path / "ca.pem"
    ca.write_text("CA", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca))
    fake_so = str(tmp_path / "feed.so")
    Path(fake_so).write_bytes(b"so")
    monkeypatch.setattr(scp, "resolve_feed_so", lambda _ov=None: fake_so)

    feed_lib = FakeFeedLib(store=store)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: feed_lib)

    cache_dir = str(tmp_path / "shared_ct")
    raw_feed = scp._RawS3Feed(threads=4, feed_so=fake_so)
    vm_v3 = scp.CachedVolumeMeta("V3Vol/0", raw_feed, cache_dir)

    # Empty coords early return
    st_empty = scp.prefetch_to_shared(vm_v3, [], cache_dir=cache_dir)
    assert st_empty["chunks_requested"] == 0

    coords_v3 = [
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 1, 1),  # shard (0,0,0): 3 present, 1 NONE_U64 empty
        (0, 2, 0),                                    # shard (0,1,0): 1 present
        (0, 3, 1),                                    # shard (0,1,0): empty
        (1, 3, 1),                                    # shard (0,1,0): empty
    ]
    # Also include a missing shard (1, 0, 0)
    coords_v3.append((2, 0, 0))

    # Dry-run first
    st_dry = scp.prefetch_to_shared(vm_v3, coords_v3, cache_dir=cache_dir, dry_run=True)
    assert st_dry["segments_planned"] == 3
    assert st_dry["segments_written"] == 0

    # Shard 0/2 (multi-worker ahead=4 -> writes 2 segments) then Shard 1/2 (ahead=1 -> single-worker writes 1 segment)
    st_s0 = scp.prefetch_to_shared(vm_v3, coords_v3, cache_dir=cache_dir, shard_idx=0, shard_total=2, ahead=4)
    assert st_s0["segments_written"] == 2
    st_s1 = scp.prefetch_to_shared(vm_v3, coords_v3, cache_dir=cache_dir, shard_idx=1, shard_total=2, ahead=1)
    assert st_s1["segments_written"] == 1

    # Re-run with skip_cached=True -> skips all 3 segments!
    st_skip = scp.prefetch_to_shared(vm_v3, coords_v3, cache_dir=cache_dir, skip_cached=True)
    assert st_skip["segments_skipped_cached"] == 3
    assert st_skip["segments_written"] == 0

    # Short S3 read in v3 prefetch -> raises IOError
    feed_lib.short_read_delta = 2
    with pytest.raises(IOError, match="Short S3 read"):
        scp.prefetch_to_shared(vm_v3, [(0, 0, 0)], cache_dir=cache_dir, skip_cached=False, ahead=1)
    feed_lib.short_read_delta = 0

    # Compressed Zarr v2 raises ValueError
    vm_comp = scp.CachedVolumeMeta("V2Comp/0", raw_feed, cache_dir)
    with pytest.raises(ValueError, match="compressed Zarr v2"):
        scp.prefetch_to_shared(vm_comp, [(0, 0, 0)], cache_dir=cache_dir)

    # Uncompressed Zarr v2: dry_run, write, skip_cached, and short read IOError
    vm_v2 = scp.CachedVolumeMeta("V2Raw/0", raw_feed, cache_dir)
    assert scp.prefetch_to_shared(vm_v2, [(0, 0, 0), (0, 0, 1)], cache_dir=cache_dir, dry_run=True)["segments_written"] == 0
    st_v2 = scp.prefetch_to_shared(vm_v2, [(0, 0, 0), (0, 0, 1)], cache_dir=cache_dir, ahead=2)
    assert st_v2["segments_written"] == 2
    st_v2_skip = scp.prefetch_to_shared(vm_v2, [(0, 0, 0), (0, 0, 1)], cache_dir=cache_dir, skip_cached=True)
    assert st_v2_skip["segments_skipped_cached"] == 2

    feed_lib.short_read_delta = 5
    with pytest.raises(IOError, match="Short v2 read"):
        scp.prefetch_to_shared(vm_v2, [(0, 0, 0)], cache_dir=cache_dir, skip_cached=False)
    feed_lib.short_read_delta = 0
    raw_feed.close()

    # cache_stats & evict_cache
    assert scp.cache_stats(str(tmp_path / "empty_cache"))["total_bytes"] == 0
    # Add a stray file and a .tmp. file to verify both are skipped cleanly
    v1_root = Path(cache_dir) / "v1"
    (v1_root / "stray_file.txt").write_text("hi", encoding="utf-8")
    v3_vdir = Path(scp.vol_cache_dir(cache_dir, "V3Vol/0"))
    (v3_vdir / ".tmp.active_writer").write_bytes(b"in_flight")

    cs = scp.cache_stats(cache_dir)
    assert cs["total_bytes"] > 0 and len(cs["volumes"]) >= 2

    # Noop eviction & under-budget LRU eviction
    assert scp.evict_cache(cache_dir)["mode"] == "noop"
    assert scp.evict_cache(cache_dir, max_gb=10.0)["removed_files"] == 0

    # Over-budget LRU eviction: first partial (hits mid-loop break!), then full (dry_run and real)
    ev_dry = scp.evict_cache(cache_dir, max_gb=0.0, dry_run=True)
    assert ev_dry["removed_files"] >= 3
    partial_gb = (int(ev_dry["total_bytes_before"]) - 10) / 1e9
    ev_part = scp.evict_cache(cache_dir, max_gb=partial_gb, dry_run=True)
    assert 1 <= ev_part["removed_files"] < ev_dry["removed_files"]
    ev_real = scp.evict_cache(cache_dir, max_gb=0.0, dry_run=False)
    assert ev_real["removed_files"] == ev_dry["removed_files"]
    # Active .tmp. file and zarr.json must still exist!
    assert (v3_vdir / ".tmp.active_writer").exists()
    assert (v3_vdir / "zarr.json").exists()

    # Explicit volume eviction (dry_run and real)
    ev_vol_dry = scp.evict_cache(cache_dir, evict_volume="V2Raw/0", dry_run=True)
    assert ev_vol_dry["mode"] == "explicit_volume"
    ev_vol_real = scp.evict_cache(cache_dir, evict_volume="V2Raw/0", dry_run=False)
    assert not Path(scp.vol_cache_dir(cache_dir, "V2Raw/0")).exists()
    assert ev_vol_real["mode"] == "explicit_volume"

    # CLI main() paths: --stats, --evict-*, missing args, --volume/--box, --requests dir
    assert scp.main(["--cache-dir", cache_dir, "--stats"]) == 0
    assert "total_bytes" in capsys.readouterr().out

    assert scp.main(["--cache-dir", cache_dir, "--evict-max-gb", "5.0", "--dry-run"]) == 0
    capsys.readouterr()

    with pytest.raises(SystemExit):
        scp.main(["--cache-dir", cache_dir])

    assert scp.main(
        [
            "--cache-dir", cache_dir,
            "--volume", "V3Vol/0",
            "--box", "0:64,0:128,0:128",
            "--no-skip-cached",
        ]
    ) == 0
    out_cli = json.loads(capsys.readouterr().out)
    assert out_cli["total_bytes_written"] > 0

    req_dir = tmp_path / "reqs"
    req_dir.mkdir()
    (req_dir / "01_dict.json").write_text(
        json.dumps({"volume": "V3Vol/0", "box": "0:64,0:64,0:64"}), encoding="utf-8"
    )
    (req_dir / "02_list.json").write_text(
        json.dumps([{"volume": "V3Vol/0", "boxes": ["0:64,64:128,0:64"]}]), encoding="utf-8"
    )
    assert len(scp.load_requests(str(req_dir / "01_dict.json"))) == 1
    assert len(scp.load_requests(str(req_dir))) == 2

    assert scp.main(["--cache-dir", cache_dir, "--requests", str(req_dir), "--dry-run"]) == 0
    out_reqs = json.loads(capsys.readouterr().out)
    assert len(out_reqs["jobs"]) == 2


# ===========================================================================
# Part 2: Tests for multidepth.multidepth_cut37
# ===========================================================================


def test_find_nvcc_and_load_exact_lib(tmp_path, monkeypatch):
    monkeypatch.setattr(md, "_EXACT_LIBS", {})

    # _find_nvcc branches
    fake_nvcc = tmp_path / "nvcc"
    fake_nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("NVCC", str(fake_nvcc))
    assert md._find_nvcc() == str(fake_nvcc)

    monkeypatch.delenv("NVCC", raising=False)
    orig_exists = os.path.exists
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda p: False if p == "/usr/local/cuda/bin/nvcc" else orig_exists(p),
    )
    import shutil

    monkeypatch.setattr(shutil, "which", lambda _name: "/opt/cuda/bin/nvcc")
    assert md._find_nvcc() == "/opt/cuda/bin/nvcc"

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="nvcc not found"):
        md._find_nvcc()
    monkeypatch.setattr(os.path, "exists", orig_exists)

    # load_exact_lib error branches
    monkeypatch.setattr(md, "torch", None)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        md.load_exact_lib(str(tmp_path))

    monkeypatch.setattr(md, "torch", make_fake_torch(cuda_available=False))
    with pytest.raises(RuntimeError, match="CUDA is required"):
        md.load_exact_lib(str(tmp_path))

    monkeypatch.setattr(md, "torch", make_fake_torch(cuda_available=True, capability=(10, 0)))
    with pytest.raises(FileNotFoundError, match="cut.h not found"):
        md.load_exact_lib(str(tmp_path))

    # Write cut.h and test nvcc compile failure + finally cleanup OSError resilience
    (tmp_path / "cut.h").write_text("// fake cut.h\n", encoding="utf-8")
    monkeypatch.setenv("NVCC", str(fake_nvcc))
    cache_dir = tmp_path / "md_cache"

    def _fail_nvcc(cmd, capture_output=True, text=True):
        # Create tmp_so as well so finally loop tests removing both cu_path and tmp_so
        Path(cmd[-1]).write_bytes(b"partial")
        return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="syntax error in kernel")

    monkeypatch.setattr(subprocess, "run", _fail_nvcc)
    real_remove = os.remove

    def _flaky_remove(p: str):
        real_remove(p)
        raise OSError("simulated cleanup warning")

    monkeypatch.setattr(os, "remove", _flaky_remove)
    with pytest.raises(RuntimeError, match="nvcc failed compiling"):
        md.load_exact_lib(str(tmp_path), cache_dir=str(cache_dir))
    monkeypatch.setattr(os, "remove", real_remove)

    # Successful compile -> atomic .so creation -> CDLL load -> _EXACT_LIBS cache hit
    fake_lib = FakeExactLib()

    def _ok_nvcc(cmd, capture_output=True, text=True):
        Path(cmd[-1]).write_bytes(b"compiled_so")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _ok_nvcc)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: fake_lib)

    loaded1 = md.load_exact_lib(str(tmp_path), cache_dir=str(cache_dir))
    assert loaded1 is fake_lib
    # Second call hits in-memory _EXACT_LIBS dictionary immediately
    assert md.load_exact_lib(str(tmp_path), cache_dir=str(cache_dir)) is fake_lib

    # Clear _EXACT_LIBS while keeping .so on disk -> skips nvcc and loads cached .so
    md._EXACT_LIBS.clear()
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not recompile")))
    assert md.load_exact_lib(str(tmp_path), cache_dir=str(cache_dir)) is fake_lib


def test_validate_depths_and_multidepth_cutter_view_and_exact(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="non-empty"):
        md.validate_depths(())
    with pytest.raises(ValueError, match="duplicate"):
        md.validate_depths((-4, 0, -4))
    with pytest.raises(ValueError, match="outside supported"):
        md.validate_depths((0, 9))
    with pytest.raises(ValueError, match="at most 4 non-zero"):
        md.validate_depths((-8, -6, -4, 4, 8))

    fake_torch = make_fake_torch(cuda_available=True)
    monkeypatch.setattr(md, "torch", fake_torch)
    cc_mod = make_fake_cardcut(tmp_path)
    monkeypatch.setitem(sys.modules, "fake_cardcut_mod", cc_mod)

    with pytest.raises(ValueError, match="mode must be"):
        md.MultiDepthCutter(cc_mod.FakeCutter(card=True), mode="invalid")
    with pytest.raises(ValueError, match="requires a CUDA"):
        md.MultiDepthCutter(cc_mod.FakeCutter(card=False), mode="exact")

    # Test _cardcut_mod() fallback __import__ when module is temporarily absent from sys.modules
    ext_pkg = tmp_path / "transient_cc_mod.py"
    ext_pkg.write_text("class C:\n    card = False\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    import transient_cc_mod

    c_trans = md.MultiDepthCutter(transient_cc_mod.C(), mode="view")
    del sys.modules["transient_cc_mod"]
    assert hasattr(c_trans._cardcut_mod(), "C")

    # 1) mode="view" on CPU cutter (including V is None empty window) + GPU cutter
    cpu_empty = md.MultiDepthCutter(cc_mod.FakeCutter(card=False, empty_vol=True), mode="view")
    empty_out = cpu_empty.cut_all_depths(cc_mod.Sheet("s"), 0, 0, h=8, w=8)
    assert all(v.shape == (21, 8, 8) and not np.any(v) for v in empty_out.values())

    gpu_empty = md.MultiDepthCutter(cc_mod.FakeCutter(card=True, empty_vol=True), mode="view")
    empty_gpu_out = gpu_empty.cut_all_depths(cc_mod.Sheet("s"), 0, 0, h=8, w=8)
    assert all(v.shape == (21, 8, 8) and not np.any(v.numpy()) for v in empty_gpu_out.values())

    gpu_view = md.MultiDepthCutter(cc_mod.FakeCutter(card=True), mode="view")
    S = cc_mod.Sheet("s")
    p = gpu_view.plan_window(S, 0, 0, h=6, w=10)
    slab, patches = gpu_view.cut_slab(p)
    assert patches is None
    with pytest.raises(ValueError, match="out of bounds"):
        gpu_view.slice_depth(slab, patches, depth=12)
    for d in md.DEFAULT_DEPTHS:
        v = gpu_view.slice_depth(slab, patches, d)
        s0 = d + 8
        assert v.data_ptr() == slab.data_ptr() + s0 * 6 * 10
    assert gpu_view.stats.snapshot()["zero_copy_views"] == 5

    # 2) mode="exact": sparse fixup patching, zero-patch shortcut, <4 shifts, overflow retry, and uint32 OverflowError
    # Shift -4 has 2 sparse fixups: offset 0 -> 222, offset 15 -> 251; Shift +4 has 0 fixups (cnt == 0 zero-copy shortcut!)
    exact_lib = FakeExactLib(
        patches_per_shift={-4: [(0, 222), (15, 251)], 4: []},
        force_overflow_once=128,
    )
    monkeypatch.setattr(md, "load_exact_lib", lambda *_a, **_kw: exact_lib)

    exact_cutter = md.MultiDepthCutter(cc_mod.FakeCutter(card=True), mode="exact", depths=(-4, 0, 4))

    # uint32 index overflow guard (21 * 20000 * 20000 >= 2^32)
    big_plan = (FakeVol(1), FakeWin(20000, 20000), FakeTensor(md.E37.copy()), S, FakeEvent())
    with pytest.raises(OverflowError, match="exceeds uint32"):
        exact_cutter.cut_slab(big_plan)

    res = exact_cutter.cut_all_depths(S, 16, 32, h=8, w=8)
    assert set(res.keys()) == {-4, 0, 4}
    snap = exact_cutter.stats.snapshot()
    assert snap["patch_overflow_retries"] == 1
    assert snap["total_patch_entries"] == 2
    assert snap["zero_copy_views"] == 2  # d=0 and d=+4 (cnt == 0)
    assert snap["patched_views"] == 1    # d=-4 (cnt == 2)

    # Verify d=0 is unpatched base slice [8:29] (values 18..38)
    assert int(res[0].numpy()[0, 0, 0]) == 18
    # Verify d=-4 (base slice [4:25], base value 14 at slice 0) has sparse fixups applied at flat offsets 0 and 15!
    arr_m4 = res[-4].numpy().reshape(-1)
    assert int(arr_m4[0]) == 222
    assert int(arr_m4[15]) == 251
    assert int(arr_m4[1]) == 14  # untouched voxel preserves base slab value!


def test_make_depth_jobs_and_multidepth_ahead(tmp_path, monkeypatch):
    fake_torch = make_fake_torch(cuda_available=True)
    monkeypatch.setattr(md, "torch", fake_torch)
    cc_mod = make_fake_cardcut(tmp_path)
    monkeypatch.setitem(sys.modules, "fake_cardcut_mod", cc_mod)

    exact_lib = FakeExactLib(patches_per_shift={-8: [(3, 99)], 8: [(5, 77)]})
    monkeypatch.setattr(md, "load_exact_lib", lambda *_a, **_kw: exact_lib)

    # make_depth_jobs default and custom naming
    base = {"winA": ("sheet_path_a", 0, 0, 8, 8)}
    expanded = md.make_depth_jobs(base)
    assert set(expanded.keys()) == {"winA__dm8", "winA__dm4", "winA", "winA__dp4", "winA__dp8"}
    custom = md.make_depth_jobs(base, depths=(-4, 0, 4), name_fn=lambda n, d: f"{n}:{d}")
    assert set(custom.keys()) == {"winA:-4", "winA:0", "winA:4"}

    # Validation errors in MultiDepthAhead
    with pytest.raises(ValueError, match="expected .* got len=5"):
        md.MultiDepthAhead(cc_mod.FakeCutter(card=True), {"bad": ("s", 0, 0, 8, 8)}, mode="view")
    with pytest.raises(ValueError, match="outside"):
        md.MultiDepthAhead(cc_mod.FakeCutter(card=True), {"bad": ("s", 0, 0, 8, 8, 12)}, mode="view")

    # MultiDepthAhead in exact GPU mode with n=1 (so 1 worker reuses self.own.q across 2 windows!)
    # Window 1 & 2 share string src "sheet_str" (tests _sheet cache hit & self.sheets pop on completion);
    # Window 3 uses a Sheet instance (tests isinstance(src, cc.Sheet) & setattr(src, "on", None) on completion!)
    sheet_obj = cc_mod.Sheet("direct_obj")
    jobs = {}
    jobs.update(md.make_depth_jobs({"w1": ("sheet_str", 0, 0, 8, 8), "w2": ("sheet_str", 8, 0, 8, 8)}))
    jobs.update(md.make_depth_jobs({"w3": (sheet_obj, 0, 8, 8, 8)}, depths=(-8, 0, 8)))

    ahead = md.MultiDepthAhead(cc_mod.FakeCutter(card=True), jobs, n=1, mode="exact")
    # Exercise _sheet cache hit when called again on an already-created string sheet
    s_first = ahead._sheet("sheet_str")
    assert ahead._sheet("sheet_str") is s_first

    for jname, spec in jobs.items():
        t = ahead.layers(jname)
        assert t.shape == (21, 8, 8)
        if spec[5] == -8:
            assert int(t.numpy().reshape(-1)[3]) == 99

    assert "sheet_str" not in ahead.sheets
    assert sheet_obj.on is None
    st = ahead.stats()
    assert st["windows_cut"] == 3
    assert st["depth_views_served"] == len(jobs)
    ahead.close()

    # MultiDepthAhead in CPU view mode (card=False) AND n=-1 synchronous plan fallback (fut is None)
    cpu_jobs = md.make_depth_jobs({"c1": ("cpu_sheet", 0, 0, 6, 6)}, depths=(-4, 0, 4))
    ahead_sync = md.MultiDepthAhead(cc_mod.FakeCutter(card=False), cpu_jobs, n=-1, mode="view")
    # Also run one with n=1 on CPU to cover `if not self.C.card:` inside `_plan`!
    ahead_cpu_bg = md.MultiDepthAhead(cc_mod.FakeCutter(card=False), cpu_jobs, n=1, mode="view")
    for name in cpu_jobs:
        assert ahead_sync.layers(name).shape == (21, 6, 6)
        assert ahead_cpu_bg.layers(name).shape == (21, 6, 6)
    ahead_sync.close()
    ahead_cpu_bg.close()
