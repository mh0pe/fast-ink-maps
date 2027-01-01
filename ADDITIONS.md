# Additive Multi-Architecture, Prefetch, Screening, and Proof Modules

All baseline files from `baseline-pre-refactor` remain **byte-for-byte unchanged** except the
documented dual-arch B200/B300 compatibility updates to `cut_on_card/build.sh` and `ten/b200/`,
so that `ten/run/sheet10.py` `state()` CRC32 digests (`466401ed` for B200 packs carrying both
`sm_100`/`sm_100a` and `sm_103`/`sm_103a`, historical single-arch `d2d01b1a`, and `77fe66e6` for
B300-only `INK_SM=103` packs) and `cut_on_card` source SHA-256 digests remain strictly locked by
[`tests/test_additions_and_invariants.py`](tests/test_additions_and_invariants.py).

## Additive Directories

- [`ten/a100/`](ten/a100/README.md) — Ampere (`sm_80` / NVIDIA A100) kernel suite (`build80.sh`,
  `maps80.py`). Note: `flat80.cu:224` retains `108u` deliberately as the A100 108-SM L2
  weight-load stagger offset matching `known80.json`.
- [`prefetch/shared_ct_prefetch.py`](prefetch/shared_ct_prefetch.py) — Multi-node sparse
  `.vcd3d.zarr` shard prefetcher and local-first `SharedDiskFeed` with refcounted `_FdCache`
  file-descriptor ownership.
- [`multidepth/multidepth_cut37.py`](multidepth/multidepth_cut37.py) — Fused 37-slice multi-depth
  cutter (`MultiDepthCutter`, `MultiDepthAhead`, `validate_depths`) for
  `depths=(-8, -4, 0, 4, 8)`. Defaults to `mode="exact"` (bit-exact vs five separate stock
  `cardcut.Cutter.window(shift=d)` calls; `mode="view"` returns five zero-copy 21-slice views
  over one 37-slice slab).
- `draw_opt/` — [`coarse_to_fine_screen.py`](draw_opt/coarse_to_fine_screen.py) (with
  `assert_not_sealed` seal controls), [`tile_screen.py`](draw_opt/tile_screen.py) (standalone
  portable Stage-2 tile screening planner with exact quarter-resolution edge-aligned overlap
  halos and `direct20` preset), `dirty_draw_splice.py`, `closegaps_dirty_windows.py`,
  `both10_single_reader.py`, `sm120_ten_tune.py`, and [`ram_budget.py`](draw_opt/ram_budget.py).
- [`proof/CountStats.lean`](proof/CountStats.lean) — Lean 4 proof of exact 256-bin `uint8`
  histogram percentile equivalence to sorting.
- [`ten/proof/`](ten/proof/PROOFS.md) — `PROOFS.md`, Lean 4.37.1 proofs (`Rewrite.lean`,
  `Second.lean`, `Third.lean`, `Fourth.lean`, `Fifth.lean`), negative controls (`Wrong.lean`,
  `Wrong4.lean`, `Wrong5.lean`), and `proofs.tlpack` / `proofs.sha256`.

Portable CPU helpers (`tile_screen.py`, `ram_budget.py`, and `shared_ct_prefetch.py`)
align with the standalone shared-core package
[`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators).

## Runnable Python Examples

Run these examples from the repository root (`PYTHONPATH=.`). Neither requires a GPU or
network access.

### 1. Fused 37-slice multi-depth cutter (`multidepth.multidepth_cut37`)

`MultiDepthCutter` wraps a cutter instance without mutating it, reducing five 21-slice depth
dispatches (`105` slices) to one 37-slice dispatch (`37` slices). On CUDA GPUs, `mode="exact"`
(the default) applies compact sparse float32-shift and center-mask patches so all five depths
match stock `cardcut.Cutter.window(shift=d)` byte for byte; `mode="view"` works on both CPU and
CUDA and slices five zero-copy `(21, H, W)` views directly out of the 37-slice slab:

```python
import sys
import types
import numpy as np

sys.path.insert(0, ".")
from multidepth.multidepth_cut37 import MultiDepthCutter, validate_depths


class DemoCpuCutter:
    card = False

    def plan(self, S, y0, x0, h, w, shift=0, E=None, turn=None):
        return ("vol", types.SimpleNamespace(h=h, w=w), E, S, None)

    def cut(self, planned):
        _, W, _, _, _ = planned
        return np.arange(37, dtype=np.uint8)[:, None, None] * np.ones((37, W.h, W.w), dtype=np.uint8)


depths = validate_depths((-8, -4, 0, 4, 8))
cutter = MultiDepthCutter(DemoCpuCutter(), mode="view", depths=depths)
slabs = cutter.cut_all_depths(S=None, y0=0, x0=0, h=64, w=64)

print("depths:", depths)
for d in (-8, 0, 8):
    print(f"d={d:+d}: shape={slabs[d].shape}, first_slice_val={int(slabs[d][0, 0, 0])}")
print("dispatches:", cutter.stats.dispatches, "slices_cut:", cutter.stats.slices_cut)
```

Expected output:

```text
depths: (-8, -4, 0, 4, 8)
d=-8: shape=(21, 64, 64), first_slice_val=0
d=+0: shape=(21, 64, 64), first_slice_val=8
d=+8: shape=(21, 64, 64), first_slice_val=16
dispatches: 1 slices_cut: 37
```

### 2. Stage-2 coarse-to-fine tile screening (`draw_opt.tile_screen`)

`plan_tiles` takes quarter-resolution (`Q_SCALE = 4`, i.e., `96×96` per `384×384` full-res tile
at stride `192`) Stage-1 maps — `Reader V3` across `(-8, -4, 0, 4, 8)` plus `Reader V5` at
depth `0` — and selects which off-depth `Reader V5` tiles to evaluate. Skipped coordinates are
explicitly flagged `SCREENED-NEGATIVE` (unmeasured, never dense negative evidence):

```python
import sys
import numpy as np

sys.path.insert(0, ".")
from draw_opt.tile_screen import DEFAULT_DEPTHS, plan_tiles

v3_maps = {d: np.zeros((288, 288), dtype=np.float32) for d in DEFAULT_DEPTHS}
v5_d0 = np.zeros((288, 288), dtype=np.float32)
support_mask = np.ones((288, 288), dtype=bool)
v5_d0[10, 10] = 0.9  # single ink hit inside the top-left tile

keys = ("grid_hw", "total_tiles", "core_active_tiles", "active_tiles", "skipped_nonempty_tiles")
for preset in ("safe", "direct20"):
    plan = plan_tiles(v3_maps, v5_d0, support_mask, target_depth=4, preset=preset)
    print(preset, {k: plan[k] for k in keys})
```

Expected output:

```text
safe {'grid_hw': [5, 5], 'total_tiles': 25, 'core_active_tiles': 1, 'active_tiles': 4, 'skipped_nonempty_tiles': 21}
direct20 {'grid_hw': [5, 5], 'total_tiles': 25, 'core_active_tiles': 1, 'active_tiles': 1, 'skipped_nonempty_tiles': 24}
```
