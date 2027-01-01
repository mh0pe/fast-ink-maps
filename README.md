# Ink maps of a scroll seven times faster, from traced sheets, on one card

*Part of my **Vesuvius Challenge** open-source portfolio: [vesuvius-worklog](https://github.com/mh0pe/vesuvius-worklog) · [**fast-ink-maps**](https://github.com/mh0pe/fast-ink-maps) · [vesuvius-accelerators](https://github.com/mh0pe/vesuvius-accelerators) · [vesuvius-hunt-skill](https://github.com/mh0pe/vesuvius-hunt-skill) · [marks-between-scans](https://github.com/mh0pe/marks-between-scans) · [cut-and-rejoin](https://github.com/mh0pe/cut-and-rejoin) · [faster-herculex](https://github.com/mh0pe/faster-herculex) · [awesome-project-vesuvius](https://github.com/mh0pe/awesome-project-vesuvius) · [Research Preprints](https://github.com/mh0pe/vesuvius-worklog/tree/main/papers)*

[![CI](https://github.com/mh0pe/fast-ink-maps/actions/workflows/ci.yml/badge.svg)](https://github.com/mh0pe/fast-ink-maps/actions/workflows/ci.yml)
[![Coverage](assets/coverage.svg)](https://github.com/mh0pe/fast-ink-maps/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![CUDA: B200 | B300 | A100](https://img.shields.io/badge/CUDA-B200%20%7C%20B300%20%7C%20A100-76B900.svg)](#prerequisites)
[![PantheonSim: B200 CUDA CI](https://img.shields.io/badge/PantheonSim-B200%20CUDA%20CI-76B900.svg)](#simulated-b200-cuda-verification-pantheonsim)

> **Companion research preprints:**
> - **13** — [Numerical reproducibility of papyrus ink maps](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/13-numerical-reproducibility-of-papyrus-ink-maps.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/13-numerical-reproducibility-of-papyrus-ink-maps.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/13-numerical-reproducibility-of-papyrus-ink-maps.tex))
> - **20** — [TPU transposed-convolution precision loss](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/20-tpu-transposed-convolution-precision-loss.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/20-tpu-transposed-convolution-precision-loss.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/20-tpu-transposed-convolution-precision-loss.tex))
> - **22** — [Formal equivalence and bit-exact acceleration](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/22-formal-equivalence-and-exact-acceleration-in-virtual-unrolling.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/22-formal-equivalence-and-exact-acceleration-in-virtual-unrolling.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/22-formal-equivalence-and-exact-acceleration-in-virtual-unrolling.tex))
> - **11** — [Physical signs and blank-face controls (ink vs. fibre)](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/11-physical-signs-and-blank-face-controls-ink-vs-fibre.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/11-physical-signs-and-blank-face-controls-ink-vs-fibre.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/11-physical-signs-and-blank-face-controls-ink-vs-fibre.tex))
> - **00** — [Reassessment of 1,109 methods set aside](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/00-reassessment-of-methods-set-aside.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/00-reassessment-of-methods-set-aside.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/00-reassessment-of-methods-set-aside.tex))

To look for ink in a carbonized Herculaneum papyrus scroll, traced 3D sheet surfaces (`tifxyz` coordinate meshes storing `(X, Y, Z)` positions on an 8-voxel grid) are sliced out of 3D X-ray micro-CT scroll volumes (`OME-Zarr` pyramids and `vc-delta3d`-compressed `.vcd3d.zarr` block archives) and evaluated with 3D ink-detection neural networks, usually across several surface-normal depth offsets. With the two public ink readers this is slow. Make the readers faster, and the GPU waits for the CT scan download instead.

The host streams and unpacks only the touched CT blocks. The GPU cuts the 3D surface slabs directly on the card and draws both front and back sides of each sheet with **Reader V5** ([`DomRusso2/reader-v5`](https://github.com/DomRusso2/reader-v5)) and **Reader V3** ([`ScrollPrize/villa`](https://github.com/ScrollPrize/villa)). The primary build targets NVIDIA Blackwell **B200 (`sm_100`) and B300 (`sm_103`)** CUDA compute capabilities, with an additive Ampere **A100 (`sm_80`)** kernel suite in [`ten/a100/README.md`](ten/a100/README.md). On one B200 it draws 36 sheets of PHerc. 1545 at five depths in **255 and 236 seconds**, for **$1.74 and $1.62** of card time per 1,000 cm². The older program ran the released readers together and reproduced their maps exactly. We timed it at one depth and multiplied by five for the comparison below.

## Table of Contents

- [Pipeline Architecture](#pipeline-architecture)
- [Matched Five-Depth Benchmark](#matched-five-depth-benchmark)
- [Are the maps the same?](#are-the-maps-the-same)
- [What made it faster](#what-made-it-faster)
- [What the whole workflow cost](#what-the-whole-workflow-cost)
- [Prerequisites](#prerequisites)
- [Quick Start & Installation](#quick-start--installation)
  - [1. Run offline unit and invariant tests](#1-run-offline-unit-and-invariant-tests)
  - [2. Build and self-check on B200 or B300](#2-build-and-self-check-on-b200-or-b300)
  - [3. Render your own traced sheets](#3-render-your-own-traced-sheets)
  - [4. Drawing independent jobs on one GPU](#4-drawing-independent-jobs-on-one-gpu)
  - [5. Custom network steps, Ampere A100, additive modules, and proofs](#5-custom-network-steps-ampere-a100-additive-modules-and-proofs)
- [Formal Verification (Lean 4 Proofs)](#formal-verification-lean-4-proofs)
- [Docker](#docker)
- [Simulated B200 CUDA Verification (PantheonSim)](#simulated-b200-cuda-verification-pantheonsim)
- [Limits](#limits)
  - [When not to use this](#when-not-to-use-this)
- [Related Upstream Pull Requests](#related-upstream-pull-requests)
- [Contributing & Support](#contributing--support)
- [Credit, Citations & License](#credit-citations--license)
- [How it was made](#how-it-was-made)

## Pipeline Architecture

```mermaid
flowchart LR
    subgraph Host["Host Preparation"]
        Sheets["Traced Sheets (tifxyz meshes, 8-voxel grid)"]
        Manifest["Grouped 5-Depth Manifest (shifts -8, -4, 0, +4, +8)"]
        Fetch["Grouped .vcd3d.zarr Fetch (touched blocks once, 11.7 GB)"]
        Sheets --> Manifest --> Fetch
    end

    subgraph Card["On-Card Execution (Single GPU)"]
        Cut["On-Card Slab Cut (cut_on_card/cut.cu, zero layer files)"]
        Infer["Dual-Face Reader V5 + V3 (ten/ sm_100, sm_103, sm_80; integer sums)"]
        Cut --> Infer
    end

    subgraph Gate["Verification & Output"]
        Check["Known-Sheet Check (PHerc. 841, 27 of 27 files)"]
        Out["Published Maps & prof/ (d+*/, v3/d+*/, prof/*.json)"]
        Quarantine["Quarantined Run (discarded or .partial)"]
        Check -->|"exact byte match"| Out
        Check -->|"mismatch or error"| Quarantine
    end

    Fetch --> Cut
    Infer --> Check
```

## Matched Five-Depth Benchmark

![Five depths on a B200 across all seven matched 36-sheet runs, from the 1,825 s projected baseline down to 255 s / 236 s grouped from S3 and 264 s / 234 s from pre-staged disk.](results/five-depths.png)

| One B200, 152.6 cm² of papyrus in the windows drawn, five depths, both readers, both sides | Start to last map | Times faster | Live S3 download | Card time for 1,000 cm² |
|---|---:|---:|---:|---:|
| An older program: the released readers joined into one | 1,825 s (one depth timed, 365 s, times five) | 1× | 48.7 GB (9.7, times five) | $12.49 |
| This program, five separate starts (one per depth) | 319 s | 5.7× | 48.6 GB | $2.18 |
| This program, each depth by itself (one start) | 308 s | 5.9× | 48.4 GB | $2.11 |
| **This program, a sheet's depths together (run 1 and run 2)** | **255 s and 236 s** | **7.2× and 7.7×** | **11.7 GB** | **$1.74 and $1.62** |
| Pre-staged shared disk + 37-layer five-depth cut (historical¹) | 264 s and 234 s | 6.9× and 7.8× | 0.0 GB live (7.7 GB disk) | $1.81 and $1.60 |

Timed on 27 December 2026 at $3.76 an hour for a B200 on spot. A test script drove the same readers and cutter across every row; all six new-program runs produced byte-identical outputs across all 1,480 files. Counting the older program's ~17 s startup once instead of five times gives **6.9× and 7.4×** for the grouped-depths S3 runs (**7.5×** for run 2 from pre-staged disk). ¹ The shared-disk prefetch daemon and 37-layer cutter are historical production components outside the baseline B200 standalone runner; additive ports live in [`ADDITIONS.md`](ADDITIONS.md).

**What the older program is.** It runs both released readers in one go and gives their exact maps, so it was already faster than running the two one after the other. In the timing above it also held an averaging step of ours for Reader V3 that isn't in this folder. The version here ([`fast_kit/both5.py`](fast_kit/both5.py)) uses PyTorch's own normalization in its place. On one piece of PHerc. 841 that made no difference we could measure: 35 to 37 ms a pair of image squares in four runs, against 35.0 before, on a clock that moves in steps of 1 ms. The 36 sheets weren't drawn again with it. The new program never used that step.

## Are the maps the same?

- **From run to run, yes.** All 1,480 files were the same bytes across every five-depth setup (separate starts, single start, grouped depths, and pre-staged disk). A B200 and a B300 gave the same bytes on 27 of 27 PHerc. 841 files.
- **Against the released readers, nearly.** Compared on the middle depth of these 36 PHerc. 1545 sheets (20.6 million pixels). The rewritten readers add numbers in another order. Reader V5 differs by one step of 254 in 8.5% of pixels; all but 24 pixels are within two steps, and the largest difference is 55. Reader V3 differs by one step in 1.0% of pixels, never by more.
- **Closer to 32-bit float (`FP32`) than the released bfloat16 (`BF16`) V5.** On three published PHerc. 841 surfaces, rewritten float16-input + float32-accumulator (`FP16`+`FP32`-sum) V5 has mean absolute error **0.0000183** (max 0.00025) vs **0.00064** (max 0.0040) for released `BF16` V5 — **18× to 35× closer to true `FP32`**. Across 12 PHerc. 841 windows (440,605 px, T4), `FP16` vs `FP32` changed **8** binary decisions at 0.50 compared with **5,072** from shifting the tile grid by 96 px (median AUROC change 0.0000).
- **Every run checks itself.** It first draws a small known sheet of PHerc. 841, which must come out byte for byte. Otherwise nothing of the run is kept.

![Reader V5 and Reader V3 pixel flip counts across five thresholds (64, 102, 127, 152, 191 of 254) on 20.6 million pixels of PHerc. 1545.](results/cutoffs.png)

The figures use the [run timings and downloads](results/speed.csv), [card and workflow costs](results/cost.csv), [map and FP32 comparisons](results/same_maps.csv), [reader-only timings](results/readers_alone.csv), and [cutting, worker, and fetch metrics](results/throughput.csv). To rebuild all figures, install Pillow and the DejaVu Sans fonts, then run [`python3 results/charts.py`](results/charts.py).

## What made it faster

| Optimization | Component | Measured Effect & Mechanism |
|---|---|---|
| **Blackwell tensor-core readers (`tcgen05`)** | `ten/` (`sm_100` B200, `sm_103` B300) | **3.46 ms** on B300 (V5 3.00 ms + V3 0.457 ms, **8.2×** vs 28.4 ms; 3.55 ms in 2-line replay) and **3.76 ms** on B200 (**9.3×** vs 35.0 ms) per front/back square pair with no scan fetch. `tcgen05` runs on `sm_100`/`sm_103` only; layers are fused so intermediates stay on chip. |
| **Ampere / workstation variants** | [`ten/a100/`](ten/a100/README.md) (`sm_80`), [`results/readers_alone.csv`](results/readers_alone.csv) | Separate builds outside the primary Blackwell kernels — A100 40GB (`sm_80`): **16.1 ms** (**4.6×**); RTX PRO 6000 (`sm_120`): **18.82 ms** split-FP16 (V5 alone 5.15× slower than B200). |
| **On-card 3D surface cutting** | [`cut_on_card/`](cut_on_card/cut.cu) | Host unpacks scan blocks while the GPU cuts layers and draws, with no layer files written. On B300 across 117 windows (210 cm²): **319 MB and 4.3 CPU-s/cm²** → **10.2–15 MB and 0.16–0.24 CPU-s/cm²** (6.5 s total = **32.3 cm²/s**, 0.55–0.60 ms/cm² GPU), **70/70** drawn files byte-identical. |
| **Fixed-scale integer reductions** | [`ten/base.h`](ten/base.h) | Each channel average and spread uses fixed-scale integer sums so additions are order-independent, can be spread across the GPU, fuse with the preceding multiply, and stay independent of batch slot. |
| **Grouped depths & neighbor ordering** | [`ten/b200/maps100.py`](ten/b200/maps100.py) | Full 403-sheet PHerc. 1545 (5 depths): **619.3 GB** (separate depths) → **144.3 GB** (**4.3×** less, grouped depths) → **69.5 GB** (**8.9×** less, neighbor sheet order + 5-depth cut) → **49.5 GB** (**12.5×** less, shared disk once). |

## What the whole workflow cost

Drawing at five depths, with idle time, machine starts, fetching and disks in the price:

| Date · setup (card) | Area | All-in / 1,000 cm² | Notes |
|---|---:|---:|---|
| 24 Dec · two released programs (Modal B300) | 76 cm² | $48.70 | small job, start counted; 1 depth ×5; second half of V3 assumed equal to first |
| 24 Dec · older single-pass `both5.py` (Modal B300) | 76 cm² | $19.70 | same 38 surfaces, 1 depth (116 s, $0.30) ×5 |
| 25 Dec · this program, live S3 (Nebius B300 spot, $7.26/h) | 26,778 cm² | $4.26 | 1-depth runs ×5 ($1.88/1,000 cm² card time only) |
| 25 Dec · this program, live S3 (Verda B200 spot, $3.76/h) | 23,265 cm² | $3.19 | 10 whole scrolls, start to stop incl. idle & starts |
| 26 Dec · shared disk + 37-layer cut, day avg (Verda B200 spot) | 21,447 cm² | $2.11 | 11 whole scrolls (1,843 cm²/card-h), incl. fetchers & disk |
| 26 Dec · shared disk + 37-layer cut, 4-B200 peak (Verda B200 spot) | 13,189 cm² | $1.73 | first 6 whole scrolls (2,246 cm²/card-h; $1.17 card time only) |
| 28 Dec · multi-scroll queue batch (Verda B200 spot) | 7,957 cm² | $1.40 | 26 draw jobs (17,665 windows, 66,420 maps, $11.13 balance delta) |

![All-in workflow cost per 1,000 cm² at five depths across B300 and B200 runs, paired reader latency by GPU, and 1- vs 2-worker live-S3 throughput.](results/workflow-and-cards.png)

- These are different scrolls, cards and job sizes, and a small job pays more for its start. The first table is the matched comparison.
- **With the readers this fast, the public store became the bottleneck.** On PHerc. 1545 the card waited ~43% of drawing time on 25 December (derived from square counts). With each block fetched once to a shared disk and five-depth cutting on 26 December, wait dropped to ~3% (1,334,169 disk hits / 1 miss). In three live-S3 grouped-depth runs on 26 December the card still worked only 31–51% of the time.
- **Two workers & streaming dispatch:** running two independent jobs on one GPU reading live from S3 raised throughput from **2.57 to 4.08 cm²/s** on B200 (**1.59×**, 336/336 files byte-identical; 6.88 cm²/s pre-staged in RAM) and **3.8 to 7.9 cm²/s** on B300 (**2.08×**, GPU busy 57% → 98%). Across nine 26 December scrolls (18,686 cm²), a 4-B200 streaming-queue replay finished in **2.31 h vs 3.61 h** for wave barriers (**1.56×**, saving **$0.56/1,000 cm²**).
- **Shared-disk results are historical.** The Verda shared-disk cache was used for the December 26 runs. Its portable descriptor-lifetime fix is released and stress-tested in [`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators) (formerly `verda-offload`). Live shared-disk validation remains separate from the in-memory cache in this package. See [`ADDITIONS.md`](ADDITIONS.md) for additive multi-arch A100, prefetch, multidepth, and Lean proof modules.

## Prerequisites

- **GPU (full rendering pipeline):** One NVIDIA Blackwell **B200 (`sm_100`)** or **B300 (`sm_103`)** GPU with more than **65 GiB** free VRAM per active worker (80+ GiB recommended; large `4224×4224` sheets can peak around 96.7 GiB VRAM). For NVIDIA Ampere **A100 (`sm_80`)**, use the dedicated build in [`ten/a100/README.md`](ten/a100/README.md).
- **Operating system & C++/CUDA toolchain:** Ubuntu 22.04 or newer (or compatible Linux) with `g++` (C++17 + OpenMP). `nvcc` 13.2 is picked up automatically if installed locally, or fetched into the work folder by `ten/b200/server.sh`.
- **Python runtime:** Python 3.12 or newer with `torch` (`2.16.0+cu132`) and `numpy` for GPU rendering (`server.sh` installs any missing helper wheels into `<WORK>/extra` without touching system Python). CPU-only unit tests and chart generation require only `python3 >= 3.12`, `numpy`, `pytest`, `Pillow` (with DejaVu Sans fonts), and `opencv-python-headless`.
- **Network access:** Outbound HTTPS access to fetch public model weights, upstream reader code, and Vesuvius Challenge open-data `.vcd3d.zarr` / `OME-Zarr` blocks. No API key or credentials are needed; downloaded setup files are verified by SHA-256.

## Quick Start & Installation

Clone the repository:

```bash
git clone https://github.com/mh0pe/fast-ink-maps.git && cd fast-ink-maps
```

### 1. Run offline unit and invariant tests

Run the CPU unit, baseline-invariant, and host-module test suite (`tests/`) with `pytest`:

```bash
python3 -m pytest -q tests
```

Expected output:

```text
....................................................                     [100%]
52 passed in 11.40s
```

*Coverage scope note:* The [coverage badge](assets/coverage.svg) (**99.2%**, gated at `>= 95%` in CI via [`.coveragerc`](.coveragerc)) measures the 12 portable host, queue-orchestration, Stage-2 screening, incremental-splice, RAM-budget, multi-depth, shard-prefetch, and chart Python modules (`draw_opt/`, `multidepth/`, `prefetch/`, `results/`, `ten/b200/{draw_queue,same100}.py`). Hardware-locked B200/B300 `tcgen05` CUDA wrappers in `ten/` are verified byte-for-byte on physical cards via `ten/b200/server.sh` (`27 of 27 files have the approved bytes`), while `cut_on_card/cut.cu` and `ten/base.h` are compiled and tested on a simulated NVIDIA B200 in CI (see [Simulated B200 CUDA Verification](#simulated-b200-cuda-verification-pantheonsim)).

### 2. Build and self-check on B200 or B300

The one-command launcher builds the CUDA kernels for the detected card, downloads upstream reader code and weights into `/tmp/ink/base` (without modifying the host Python installation), renders three published pieces of PHerc. 841, and verifies all 27 output files against stored B300 reference digests (`2 minutes 26 seconds` end-to-end on our rented B200, including compiler and 23 Python packages):

```bash
bash ten/b200/server.sh /tmp/ink
```

Expected verification output:

```text
ANSWER: 27 of 27 files have the approved bytes, 27 the approved numbers
files with other numbers: []
```

The B300 supplied the reference maps (`ten/b200/run/approved15.json`). To cross-compile offline without a GPU present, run `INK_SM=100 bash ten/b200/build100.sh /tmp/ink-build run` (the default offline target; state `466401ed`, historical single-arch `d2d01b1a`), which includes both `sm_100`/`sm_100a` and `sm_103`/`sm_103a` binaries and runs directly on both B200 and B300. Use `INK_SM=103` to build a B300-only pack (state `77fe66e6`). On hosts with fewer CPU cores, set `INK_BUILD_TIMEOUT=1800` to allow 30 minutes for kernel compilation.

### 3. Render your own traced sheets

Create a `sheets.json` manifest listing the sheet meshes and depth shifts to draw. `src` points to a `tifxyz` mesh directory (sampled every 8 voxels with `(X, Y, Z)` coordinates in the chosen pyramid level), `volume` names the scan and pyramid level in the public open-data store (its `.vcd3d.zarr` packed archive is resolved automatically), and `shift` offsets the 21-slice slab along the surface normal (`-8, -4, 0, 4, 8` gives five depths). `out` must begin with `/vol/in/<folder>`, where `<folder>` names the output subdirectory:

```json
[
  {
    "scroll": "PHerc1545",
    "volume": "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0",
    "src": "/data/sheet1.tifxyz",
    "name": "sheet1",
    "out": "/vol/in/d+0",
    "shift": 0
  },
  {
    "scroll": "PHerc1545",
    "volume": "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0",
    "src": "/data/sheet1.tifxyz",
    "name": "sheet1",
    "out": "/vol/in/d+4",
    "shift": 4
  }
]
```

Run `maps100.py` using the same Python interpreter as `server.sh` (the completed kernel-pack path is recorded in `/tmp/ink/work/active-pack`):

```bash
PYTHONPATH=/tmp/ink/extra python3 "$(cat /tmp/ink/work/active-pack)/maps100.py" \
    /tmp/ink/base sheets.json first-run maps
```

Expected output directory layout under `maps/`:

```text
maps/
├── d+0/                         # Reader V5 front/back PNGs + <tag>dz.npz for shift 0
├── d+4/                         # Reader V5 front/back PNGs + <tag>dz.npz for shift +4
├── v3/
│   ├── d+0/                     # Reader V3 front/back PNGs for shift 0
│   └── d+4/                     # Reader V3 front/back PNGs for shift +4
└── prof/
    └── first-run.json           # Run timing, memory, network, and self-check record
```

To resume an interrupted run without redrawing completed windows, append `skip` to the command. Set `REFUSE="NAME ..."` in the environment to refuse any scroll IDs you do not want drawn.

### 4. Drawing independent jobs on one GPU

When the readers spend time waiting for remote scan blocks, two independent jobs can share one GPU. Use the same Python as `server.sh` and pass two or more `sheets.json` manifests (keeping all depths of a given sheet together in the same manifest). A free worker slot claims the next manifest as jobs finish, launching a fresh reader process per manifest:

```bash
python3 ten/b200/draw_queue.py /tmp/ink new-maps a.json b.json c.json \
    --workers 2 --gpu-gib 80 --host-gib 48
```

Both memory budgets are examples **per worker** in GiB. Measure a comparable job alone first, then leave headroom for the largest sheet. Large sheets can exceed 80 GiB (a 3,075-window `4224×4224` B200 job peaked at 96.7 GiB VRAM and 39.8 GiB host RAM; see [`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators)). Use `--workers 1` if two workers do not fit. `draw_queue.py` checks free VRAM and host RAM before launching the first batch and re-checks before spawning each subsequent job while a sibling worker is running. By default it allocates a shared in-memory scan cache of `clamp(host_gib // 3, 4, 16)` GB; override with `SCAN_MEMORY` (in GB).

Always pass a fresh destination directory. Job 1 publishes to `new-maps/0001`, job 2 to `new-maps/0002`, and so on, each containing its input manifest, `run.log`, and `prof/` record. A job is moved into place only after it exits cleanly and passes the PHerc. 841 known-sheet byte check; failed runs remain quarantined in hidden directories such as `new-maps/.0001.partial` while remaining jobs continue, and `draw_queue.py` exits nonzero if any job failed.

### 5. Custom network steps, Ampere A100, additive modules, and proofs

- **Rewriting a step of your own network:** each step in `ten/` is a pair of files — the CUDA kernel (`.cu`) and its Python caller (`.py`). Build with an override folder via:

  ```bash
  NEW=folder bash ten/b200/build100.sh WORK run
  NEW=folder bash ten/b200/server.sh /tmp/ink2
  ```

  `same100.py` accepts both `_100` (B200) and `_103` (B300) reader pack suffixes when checking map parity.
- **Ampere (`sm_80` / NVIDIA A100):** see [`ten/a100/README.md`](ten/a100/README.md) for the dedicated 108-SM Ampere kernel suite (`build80.sh`, `maps80.py`, **16.1 ms** per front/back square pair at batch 32, **4.6×** speedup).
- **Additive multi-depth, prefetch, and Stage-2 screening helpers:** see [`ADDITIONS.md`](ADDITIONS.md) for runnable documentation and CPU examples covering [`multidepth/multidepth_cut37.py`](multidepth/multidepth_cut37.py) (fused 37-slice five-depth cutter), [`prefetch/shared_ct_prefetch.py`](prefetch/shared_ct_prefetch.py) (multi-node `.vcd3d.zarr` shard prefetcher and local-first `SharedDiskFeed`), and [`draw_opt/tile_screen.py`](draw_opt/tile_screen.py) (Stage-2 coarse-to-fine tile screening planner).
- **Formal Lean 4 proofs:** see [Formal Verification (Lean 4 Proofs)](#formal-verification-lean-4-proofs) below and [`ten/proof/PROOFS.md`](ten/proof/PROOFS.md).

## Formal Verification (Lean 4 Proofs)

Machine-checked in **Lean 4.37.1** (and TurboLean; zero `sorry`, zero `native_decide`, standard Lean axioms only: `propext`, `Classical.choice`, `Quot.sound`). Full statement-by-statement notes live in [`ten/proof/PROOFS.md`](ten/proof/PROOFS.md).

| File | Statements | What is proven |
|---|---:|---|
| [`ten/proof/lean/Second.lean`](ten/proof/lean/Second.lean) | 202 | Exact convolution equivalence, neighbor indexing, 96-bit carry-safe sums, order-independent integer averages, `near16` rounding, and barrier deadlock freedom (`Flow`, `Start`, `Alone`) |
| [`ten/proof/lean/Third.lean`](ten/proof/lean/Third.lean) | 84 | Current planar-net start (`two` and `alone` in `start.cu`), window disjointness, overlap waits, parity checks, and ring-buffer safety |
| [`ten/proof/lean/Fourth.lean`](ten/proof/lean/Fourth.lean) | 27 | A100 wide 3D step (`flown` in [`ten/a100/flow80.cu`](ten/a100/flow80.cu)): row reuse (18 vs 36 loads), copy-before-barrier race theorem (`copies_there` vs `copies_late`), and truncation error bound (`81*M/2^23`) |
| [`ten/proof/lean/Fifth.lean`](ten/proof/lean/Fifth.lean) | 10 | Fused planar upsample-plus-3×3 step (`climb` in [`ten/a100/climb80.cu`](ten/a100/climb80.cu)): exact algebraic equivalence and multiply-count reduction (17 C vs 20 C; 14 C vs 19.25 C) |
| [`ten/proof/lean/Rewrite.lean`](ten/proof/lean/Rewrite.lean) | 43 | Core first-writing theorems still applying to the second writing: overflow bounds, exact spread identity (`N*sum(q^2) - sum(q)^2`), softmax shift, blending, and empty-region counting |
| `ten/proof/lean/Wrong*.lean` | — | Planted-bug negative controls ([`Wrong.lean`](ten/proof/lean/Wrong.lean), [`Wrong4.lean`](ten/proof/lean/Wrong4.lean), [`Wrong5.lean`](ten/proof/lean/Wrong5.lean)) rejected by Lean and TurboLean |
| [`proof/CountStats.lean`](proof/CountStats.lean) | — | Exact 256-bin `uint8` histogram percentile equivalence to sorting |

**Exact-arithmetic caveat:** All theorems above hold in exact arithmetic (integers or abstract ring values). Floating-point rounding effects and hardware instruction semantics are measured empirically rather than formally proven.

## Docker

A multi-stage [`Dockerfile`](Dockerfile) builds and runs the portable C++17 OpenMP cutter (`cut_on_card/cut_cpu.cpp`) and full `pytest` verification suite in a lightweight `python:3.12-slim` container:

```bash
docker build -t fast-ink-maps:ci .
docker run --rm fast-ink-maps:ci
```

To build the optional CUDA Toolkit stage (compiling both `cut_on_card/cut_cpu.cpp` and `cut_on_card/cut.cu` with `nvcc -cudart shared`):

```bash
docker build --target cuda -t fast-ink-maps:cuda .
```

## Simulated B200 CUDA Verification (PantheonSim)

On every pull request and push to `main`, [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`pantheonsim-cuda` job) provisions a simulated NVIDIA B200 GPU using [`pantheongpu/pantheonsim`](https://github.com/pantheongpu/pantheonsim) and CUDA 13.0 to run three hardware-independent GPU checks without physical datacenter cards:

1. **Live device & VRAM telemetry:** verifies `nvidia-smi` enumerates the simulated `NVIDIA B200` and exercises live unmocked `ten/b200/draw_queue.py` `free_gib()`.
2. **GPU vs. CPU byte-exact surface cutter parity (`cut_on_card/`):** compiles `cut_on_card/cut.cu` (`nvcc -O2 -std=c++17 -fmad=false -cudart shared`) alongside `cut_on_card/cut_cpu.cpp` (`g++ -O2 -std=c++17 -ffp-contract=off -fopenmp`), executes `mark_sheet` and `cut_sheet` on a synthetic 3D scroll block pool and surface mesh on the simulated B200, and asserts **0-byte difference** across every marked block and cut voxel.
3. **Reader arithmetic & rounding primitives (`ten/base.h`):** compiles and executes a CUDA C++ kernel testing round-to-nearest-even `near16` and packed bfloat16 conversions (`pack<BF>`, `lo<BF>`, `hi<BF>`).

## Limits

- **GPU requirements.** The primary `ten/b200/` pipeline requires compute capability `10.0` (B200) or `10.3` (B300) and more than 65 GB of free VRAM per active worker (or `8.0` via [`ten/a100/`](ten/a100/README.md) on A100). B200 packs (`INK_SM=100`, state `466401ed`, historical single-arch `d2d01b1a`) include both `sm_100`/`sm_100a` and `sm_103`/`sm_103a` binaries and run directly on both B200 and B300; `INK_SM=103` (state `77fe66e6`) builds a B300-only pack.
- **This folder is cut down from our working copy** to the files that this path needs. The source files of its readers have the same checksum as those timed above. The cut-down folder ran as a whole on a rented B200 on 28 December 2026, twice, the second time after the averaging step named above was taken out: all 27 files had the stored bytes both times. The timing above was driven by a test script, not by `maps100.py`.
- **One scroll, one card, two runs** for the like-for-like test. The older program was timed at one depth and scaled to five.
- **This is about time and cost only.** It doesn't show that the maps can be read better. No ink map is in this folder.
- **The square centimeters that `maps100.py` prints** assume voxels of 9.596 microns and count each requested depth. The areas on this page use each scan's own voxel size.
- The code is dense, because it was tuned step by step on the card. The comments say what each part does. Some name folders of the machines we worked on.

### When not to use this

- **Consumer or workstation GPUs without `sm_100`, `sm_103`, or `sm_80` kernels** (such as GeForce/Ada `sm_89`, Hopper `sm_90`, Blackwell workstation `sm_120`, or cards below the VRAM requirement): run upstream [`DomRusso2/reader-v5`](https://github.com/DomRusso2/reader-v5) and [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) directly instead.
- **3D Ink Detection Prize model training where Reader V5 `CC BY-NC 4.0` outputs are restricted:** Reader V5 weights are distributed under `CC BY-NC 4.0`, and the model author restricts using Reader V5 output maps directly as training data for the Vesuvius Challenge 3D Ink Detection Prize (see [`NOTICE.md`](NOTICE.md)).
- **Experiments requiring byte-exact reproduction of stock `BF16` Reader V5 numerics:** the rewritten `ten/` kernels evaluate in `FP16` with `FP32` / fixed-scale integer reductions, which is 18× to 35× closer to true `FP32` than stock `BF16` Reader V5 (`0.0000183` vs `0.00064` MAE) but differs by 1/254 in 8.5% of pixels. Use [`fast_kit/both5.py`](fast_kit/both5.py) or stock `DomRusso2/reader-v5` when exact `BF16` parity is required.

## Related Upstream Pull Requests

Companion upstream pull requests from this Vesuvius Challenge portfolio (not benchmarked in the matched timing table above):

| Upstream PR | Scope |
|---|---|
| [`ScrollPrize/villa#3246`](https://github.com/ScrollPrize/villa/pull/3246) | Chunk-grouped Zarr intensity sampling and exact `uint8` histogram statistics |
| [`ScrollPrize/villa#3249`](https://github.com/ScrollPrize/villa/pull/3249) | Load WSM checkpoints with `weights_only=True` and `mmap=True` (`3.68×` lower peak RAM) |
| [`ScrollPrize/villa#3250`](https://github.com/ScrollPrize/villa/pull/3250) | WSM residue-aware Goldstein phase unwrapping and winding/UV geometry QA |
| [`DomRusso2/reader-v5#4`](https://github.com/DomRusso2/reader-v5/pull/4) | Exact 256-bin `uint8` histogram / `cv2.LUT` normalization for Reader V5 (backed by [Paper 13](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/13-numerical-reproducibility-of-papyrus-ink-maps.md)) |
| [`pytorch/xla#9779`](https://github.com/pytorch/xla/pull/9779) | Propagate `mat_mul_precision()` to transposed and backward convolutions |

## Contributing & Support

- See [`CONTRIBUTING.md`](CONTRIBUTING.md) for local test, `>= 95%` coverage, Docker, and simulated B200 CUDA verification workflows, or open issues and pull requests on [`mh0pe/fast-ink-maps`](https://github.com/mh0pe/fast-ink-maps/issues).
- **Preserve locked baseline digests:** Do not modify baseline kernel or cutter sources (`ten/` baseline files, `cut_on_card/`, `fast_kit/`, `rewrite/`, `results/`, `DATA.md`, `NOTICE.md`, `LICENSE`) unless intentionally re-baselining `ten/run/sheet10.py` `state()` CRC32 digests (`466401ed` for B200 dual-arch `sm_100`/`sm_103` packs, historical single-arch `d2d01b1a`, and `77fe66e6` for B300-only `INK_SM=103` packs). Run `python3 -m pytest -q tests` locally before opening a pull request.
- **Synthetic fixtures & open-data hygiene:** Use **synthetic fixtures only** in tests, issues, and pull requests. Never include unpublished papyrus readings, coordinates or crops from sealed or reserved scrolls (see [`DATA.md`](DATA.md)), downloaded CT volumes, or raw `CC BY-NC 4.0` ink maps or model weights.

## Credit, Citations & License

The code of our own is under the MIT license ([`LICENSE`](LICENSE)). The readers are by **Domenico Russo** (**Reader V5**, [`DomRusso2/reader-v5`](https://github.com/DomRusso2/reader-v5)) and the **Vesuvius Challenge** (**Reader V3**, [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa)), and the scan format by the makers of **vc-delta3d**, all MIT. Some averages follow PyTorch's source (BSD 3-Clause). Their notices are in [`NOTICE.md`](NOTICE.md). **Reader V5's weights are `CC BY-NC 4.0`**, are downloaded from its author and aren't here. The authors haven't reviewed this. The small known sheet is made from the Vesuvius Challenge's open data and keeps its license, **`CC BY-NC 4.0`** — see [`DATA.md`](DATA.md).

**Open-data & dataset citations:**

- **EduceLab-Scrolls** (`arXiv:2304.02084`): Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Volumetric Computed Tomography Data of Unopened Herculaneum Papyri*. [arXiv:2304.02084](https://arxiv.org/abs/2304.02084).
- **Vesuvius Challenge Open Data** (`CC BY-NC 4.0`): Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. [scrollprize.org/data](https://scrollprize.org/data)

**Related prior public tools:** Related fast-reader and single-fetch tools include [`inkrs`](https://github.com/praveenperera/inkrs) by praveenperera (November 2026, Rust multi-GPU Reader V3), [`sheetstream`](https://github.com/ricardokraft11/sheetstream) by Ricardo Macêdo (single-fetch scan blocks for Reader V5), [`reader-v5-fast`](https://github.com/Ammar-S-Malik/reader-v5-fast) by Ammar S. Malik, and [`DomRusso2/reader-v5#3`](https://github.com/DomRusso2/reader-v5/pull/3). We did not benchmark those implementations alongside ours.

## How it was made

AI agents wrote the code and ran the tests under my direction. No outside expert has checked it.
