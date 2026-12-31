# Ink maps of a scroll seven times faster, from traced sheets, on one card

*Part of my [Vesuvius Challenge work log](https://github.com/mh0pe/vesuvius-worklog).*

To look for ink in a scroll, its traced sheets are cut out of the scan and drawn with an ink reader, usually at several depths. With the two public readers this is slow. Make the readers faster, and the card waits for the scan instead.

The host fetches and unpacks the scan's blocks. The GPU cuts the layers and draws both sides of each sheet with **Reader V5 and Reader V3**. The build supports **NVIDIA B200 (`sm_100`) and B300 (`sm_103`)**. On one B200 it draws 36 sheets of PHerc. 1545 at five depths in 255 and 236 seconds, for $1.74 and $1.62 of card time per 1,000 cm². The older program ran the released readers together and reproduced their maps exactly. We timed it at one depth and multiplied by five for the comparison below.

![Five depths on a B200 across all seven matched 36-sheet runs, from the 1,825 s projected baseline down to 255 s / 236 s grouped from S3 and 264 s / 234 s from pre-staged disk.](results/five-depths.png)

| One B200, 152.6 cm² of papyrus in the windows drawn, five depths, both readers, both sides | Start to last map | Times faster | Live S3 download | Card time for 1,000 cm² |
|---|---:|---:|---:|---:|
| An older program: the released readers joined into one | 1,825 s (one depth timed, 365 s, times five) | 1 | 48.7 GB (9.7, times five) | $12.49 |
| This program, five separate starts (one per depth) | 319 s | 5.7 | 48.6 GB | $2.18 |
| This program, each depth by itself (one start) | 308 s | 5.9 | 48.4 GB | $2.11 |
| **This program, a sheet's depths together (run 1 and run 2)** | **255 s and 236 s** | **7.2 and 7.7** | **11.7 GB** | **$1.74 and $1.62** |
| Pre-staged shared disk + 37-layer five-depth cut (historical¹) | 264 s and 234 s | 6.9 and 7.8 | 0.0 GB live (7.7 GB disk) | $1.81 and $1.60 |

Timed on 27 December 2026 at $3.76 an hour for a B200 on spot. A test script drove the same readers and cutter across every row; all six new-program runs produced byte-identical outputs across all 1,480 files. Counting the older program's ~17 s startup once instead of five times gives **6.9× and 7.4×** for the grouped-depths S3 runs (**7.5×** for run 2 from pre-staged disk). ¹ The shared-disk prefetch daemon and 37-layer cutter are historical production components outside this standalone package.

**What the older program is.** It runs both released readers in one go and gives their exact maps, so it was already faster than running the two one after the other. In the timing above it also held an averaging step of ours for Reader V3 that isn't in this folder. The version here (`fast_kit/both5.py`) uses PyTorch's own normalization in its place. On one piece of PHerc. 841 that made no difference we could measure: 35 to 37 ms a pair of image squares in four runs, against 35.0 before, on a clock that moves in steps of 1 ms. The 36 sheets weren't drawn again with it. The new program never used that step.

## Are the maps the same?

- **From run to run, yes.** All 1,480 files were the same bytes across every five-depth setup (separate starts, single start, grouped depths, and pre-staged disk). A B200 and a B300 gave the same bytes on 27 of 27 PHerc. 841 files.
- **Against the released readers, nearly.** Compared on the middle depth of these 36 PHerc. 1545 sheets (20.6 million pixels). The rewritten readers add numbers in another order. Reader V5 differs by one step of 254 in 8.5% of pixels; all but 24 pixels are within two steps, and the largest difference is 55. Reader V3 differs by one step in 1.0% of pixels, never by more.
- **Closer to 32-bit float than the released BF16 V5.** On three published PHerc. 841 surfaces, rewritten FP16+FP32-sum V5 has mean absolute error **0.0000183** (max 0.00025) vs **0.00064** (max 0.0040) for released BF16 V5 — **18× to 35× closer to true FP32**. Across 12 PHerc. 841 windows (440,605 px, T4), float16 vs float32 changed **8** binary decisions at 0.50 compared with **5,072** from shifting the tile grid by 96 px (median AUROC change 0.0000).
- **Every run checks itself.** It first draws a small known sheet of PHerc. 841, which must come out byte for byte. Otherwise nothing of the run is kept.

![Reader V5 and Reader V3 pixel flip counts across five thresholds (64, 102, 127, 152, 191 of 254) on 20.6 million pixels of PHerc. 1545.](results/cutoffs.png)

The figures use the [run timings and downloads](results/speed.csv), [card and workflow costs](results/cost.csv), [map and FP32 comparisons](results/same_maps.csv), [reader-only timings](results/readers_alone.csv), and [cutting, worker, and fetch metrics](results/throughput.csv). To rebuild all figures, install Pillow and the DejaVu Sans fonts, then run [`python3 results/charts.py`](results/charts.py).

## What made it faster

1. **The two readers, step by step for Blackwell (`ten/`):** **3.46 ms** on a B300 (V5 3.00 ms + V3 0.457 ms, **8.2×** faster than 28.4 ms; 3.55 ms in 2-line replay) and **3.76 ms** on a B200 (**9.3×** faster than 35.0 ms) for a pair of image squares, front and back, when neither has a scan to fetch. Matrix steps (`tcgen05`) run on `sm_100` (B200) and `sm_103` (B300) only; layers are fused so intermediates stay on chip. Separate builds for A100 40GB (`sm_80`: 16.1 ms, 4.6×) and RTX PRO 6000 (`sm_120`: 18.82 ms split-FP16, V5 alone 5.15× slower than B200) are summarized in `results/readers_alone.csv`.
2. **Cutting on the card (`cut_on_card/`):** the host unpacks the scan's blocks while the GPU cuts layers and draws, with no layer files written. On a B300 across 117 windows (210 cm²), cutting dropped from **319 MB and 4.3 CPU-s/cm²** to **10.2–15 MB and 0.16–0.24 CPU-s/cm²** (6.5 s total = **32.3 cm²/s**, 0.55–0.60 ms/cm² GPU), with **70/70** drawn files byte-identical.
3. **Averages as whole numbers (`ten/base.h`):** each channel average and spread uses fixed-scale integer sums so additions give the same result in any order, can be spread across the GPU and fused with the preceding multiply, and stay independent of batch slot.
4. **A sheet's depths together, neighbors one after the other (`maps100.py`):** on the full 403-sheet PHerc. 1545 scroll at five depths, block downloads drop from **619.3 GB** (separate depths) → **144.3 GB** (4.3× less, grouped depths) → **69.5 GB** (8.9× less, neighbor sheet order + five-depth cut) → **49.5 GB** (12.5× less, shared disk once).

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

## Use it

Needs one NVIDIA B200 or B300, Ubuntu 22.04 or newer with g++, Python 3.12 or newer with torch 2.16 for CUDA 13.2 and numpy, and internet access. No key.

**First the test: 2 minutes 26 seconds on the B200 we rented, with the compiler and 23 Python packages fetched.** It builds the readers, downloads their weights and code from their authors' pages, draws three published pieces of PHerc. 841 and compares the 27 files with stored sums of this program's own maps:

```bash
bash ten/b200/server.sh /tmp/ink
```

The launcher detects the GPU and builds its libraries. Look for `ANSWER: 27 of 27 files have the approved bytes`. The B300 supplied the reference maps. To build for B300 without a GPU, use `INK_SM=103 bash ten/b200/build100.sh /tmp/ink-build run`. The default offline target is B200. On a host with fewer CPU cores, set `INK_BUILD_TIMEOUT=1800` to allow 30 minutes for the launcher to compile the kernels.

**Then your own sheets:**

```bash
PYTHONPATH=/tmp/ink/extra python3 "$(cat /tmp/ink/work/active-pack)/maps100.py" /tmp/ink/base sheets.json first-run maps
```

Use the same Python as the test. The completed build path is recorded in `/tmp/ink/work/active-pack`.

`sheets.json` lists the sheets. `src` is a folder with a tifxyz mesh, sampled every eight voxels with XYZ values in the chosen volume level, `volume` the scan in the public store with its level (its packed copy is found by itself), and `shift` moves the layers along the sheet's normal, so five entries with -8, -4, 0, 4 and 8 give five depths. `out` has to begin with `/vol/in/`, and the last part names the folder: `/vol/in/d+0` puts the maps into `maps/d+0` and `maps/v3/d+0`:

```json
[{"scroll": "PHerc1545", "volume": "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0", "src": "/data/sheet1.tifxyz", "name": "sheet1", "out": "/vol/in/d+0", "shift": 0},
 {"scroll": "PHerc1545", "volume": "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0", "src": "/data/sheet1.tifxyz", "name": "sheet1", "out": "/vol/in/d+4", "shift": 4}]
```

A run that broke off goes on with the word `skip` at the end. `REFUSE="NAME ..."` makes the program refuse scrolls that you don't want drawn.

**To rewrite a step of your own network:** each step in `ten/` is a pair of files, the card's part (`.cu`) and its caller (`.py`). `NEW=folder bash ten/b200/build100.sh WORK run` builds with yours in their place, and `NEW=folder bash ten/b200/server.sh /tmp/ink2` tells whether the maps changed. `same100.py` accepts both `_100` (B200) and `_103` (B300) reader packs.

### Drawing independent jobs on one GPU

When the readers spend time waiting for scan blocks, two jobs can share a card. Use the same Python as `server.sh` and give the launcher two or more ordinary sheet lists. Keep the depths of each sheet together in one list. A free slot takes the next list as jobs finish. Each list starts a fresh reader process.

```bash
python3 ten/b200/draw_queue.py /tmp/ink new-maps a.json b.json c.json \
    --workers 2 --gpu-gib 80 --host-gib 48
```

Both memory amounts are examples **per worker** in GiB. First measure a comparable job alone, then allow headroom for the largest job. Large sheets can require more than 80 GiB (a 3,075-window `4224×4224` B200 job peaked at 96.7 GiB VRAM and 39.8 GiB host RAM; see [`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators)). Use `--workers 1` if two do not fit. The launcher checks free memory before launching the first batch and re-checks before spawning each subsequent job while a sibling is running. By default it allocates a shared scan cache of `clamp(host_gib // 3, 4, 16)` GB; override with `SCAN_MEMORY` (in GB).

Use a fresh output directory. The first job writes to `new-maps/0001`, the second to `new-maps/0002`, and so on. Each directory includes the input list, log and run record. A job moves into place only after it succeeds and the known sheet passes. Failures stay in hidden directories such as `new-maps/.0001.partial`. Other jobs continue and the command exits nonzero if any failed.

Run the queue and `same100` tests with `python3 -m unittest discover -s tests -v`.

## Limits

- **GPU requirements.** B200 uses compute capability 10.0 and B300 uses 10.3. Free more than 65 GB of VRAM per active worker. Each build loads libraries for its own GPU.
- **This folder is cut down from our working copy** to the files that this path needs. The source files of its readers have the same checksum as those timed above. The cut-down folder ran as a whole on a rented B200 on 28 December 2026, twice, the second time after the averaging step named above was taken out: all 27 files had the stored bytes both times. The timing above was driven by a test script, not by `maps100.py`.
- **One scroll, one card, two runs** for the like-for-like test. The older program was timed at one depth and scaled to five.
- **This is about time and cost only.** It doesn't show that the maps can be read better. No ink map is in this folder.
- **The square centimeters that `maps100.py` prints** assume voxels of 9.596 microns and count each requested depth. The areas on this page use each scan's own voxel size.
- The code is dense, because it was tuned step by step on the card. The comments say what each part does. Some name folders of the machines we worked on.

## Credit and license

The code of our own is under the MIT license (`LICENSE`). The readers are by Domenico Russo and the Vesuvius Challenge, the scan format by the makers of vc-delta3d, all MIT. Some averages follow PyTorch's source (BSD 3-Clause). Their notices are in `NOTICE.md`. **Reader V5's weights are CC BY-NC 4.0**, are downloaded from its author and aren't here. The authors haven't reviewed this. The small known sheet is made from the Vesuvius Challenge's open data and keeps its license, CC BY-NC 4.0, see `DATA.md`.

Related public fast-reader and single-fetch tools include [`inkrs`](https://github.com/praveenperera/inkrs) by praveenperera (November 2026, Rust multi-GPU Reader V3), [`sheetstream`](https://github.com/ricardokraft11/sheetstream) by Ricardo Macêdo (single-fetch scan blocks for Reader V5), [`reader-v5-fast`](https://github.com/Ammar-S-Malik/reader-v5-fast) by Ammar S. Malik, and [`DomRusso2/reader-v5#3`](https://github.com/DomRusso2/reader-v5/pull/3). We did not benchmark those implementations alongside ours.

## How it was made

AI agents wrote the code and ran the tests under my direction. No outside expert has checked it.
