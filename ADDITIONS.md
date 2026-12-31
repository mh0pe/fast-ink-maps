# Local Refactor Additions (`refactor/multi-arch-and-prefetch`)

All files from `baseline-pre-refactor` remain **byte-for-byte unchanged** so that
`sheet10.py` `state()` CRC32 digests (`d2d01b1a` / `77fe66e6`), `build100.sh`
checksums, and `cut_on_card` hashes are strictly preserved.

## Additive Directories
- `ten/a100/` — Ampere (SM80/A100) kernel suite. Note: `flat80.cu:224` retains `108u`
  deliberately as the A100 108-SM L2 weight-load stagger offset matching `known80.json`.
- `prefetch/shared_ct_prefetch.py` — Multi-node sparse `.vcd3d.zarr` shard prefetcher
  with PR #616 refcounted `_FdCache` descriptor ownership (env-driven library defaults).
- `multidepth/multidepth_cut37.py` — Fused 37-slice multi-depth cutter for
  `depths=(-8, -4, 0, 4, 8)`. Default changed to `mode="exact"` (bit-exact vs 5 stock
  `cardcut.window(shift=d)` calls).
- `draw_opt/` — `coarse_to_fine_screen.py` (with `assert_not_sealed` seal controls),
  `tile_screen.py` (standalone portable Stage-2 tile screening planner with exact
  quarter-resolution edge-aligned overlap halos and `direct20` preset),
  `dirty_draw_splice.py`, `closegaps_dirty_windows.py`, `both10_single_reader.py`,
  `sm120_ten_tune.py`, and `ram_budget.py`.
- `proof/` — `CountStats.lean` proving exact 256-bin uint8 histogram equivalence to sorting.
- `ten/proof/` — `PROOFS.md`, Lean proofs (`Rewrite`, `Second`, `Third`, `Fourth`, `Fifth`),
  negative controls (`Wrong`, `Wrong4`, `Wrong5`), and `proofs.tlpack` / `proofs.sha256`.

Portable CPU helpers (`tile_screen.py`, `ram_budget.py`, and `shared_ct_prefetch.py`)
align with the standalone shared-core package [`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators).
