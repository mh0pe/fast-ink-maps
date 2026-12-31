# Ink maps of a scroll seven times faster, from traced sheets, on one card

To look for ink in a scroll, its traced sheets are cut out of the scan and drawn with an ink reader, usually at several depths. With the two public readers this is slow. Make the readers faster, and the card waits for the scan instead.

The host fetches and unpacks the scan's blocks. The GPU cuts the layers and draws both sides of each sheet with **Reader V5 and Reader V3**. The build supports NVIDIA B200 and B300. It draws 36 sheets of PHerc. 1545 at five depths in 255 and 236 seconds, for $1.74 and $1.62 of card time per 1,000 cm2. The older program ran the released readers together and reproduced their maps exactly. We timed it at one depth and multiplied by five for the comparison below.

![Five depths on a B200. The older estimate is 1,825 seconds. Measured runs took 308 seconds with separate depths and 255 or 236 seconds together. Grouping depths reduced downloads from 48.4 to 11.7 GB.](results/five-depths.png)

| One B200, 152.6 cm2 of papyrus in the windows drawn, five depths, both readers, both sides | Start to last map | Times faster | Download | Card time for 1,000 cm2 |
|---|---:|---:|---:|---:|
| An older program: the released readers joined into one | 1,825 s (one depth timed, 365 s, times five) | 1 | 48.7 GB (9.7, times five) | $12.49 |
| This program, each depth by itself | 308 s | 5.9 | 48.4 GB | $2.11 |
| **This program, a sheet's depths together** | **255 s and 236 s** | **7.2 and 7.7** | **11.7 GB** | **$1.74 and $1.62** |

Two runs of the last row, 27 December 2026, at $3.76 an hour for a B200 on spot. A test script drove the same readers and the same cutter in every row. The older program's start of about 17 s is counted five times that way. Counted once, the last row is 6.9 and 7.4 times faster.

**What the older program is.** It runs both released readers in one go and gives their exact maps, so it was already faster than running the two one after the other. In the timing above it also held an averaging step of ours for Reader V3 that isn't in this folder. The version here (`fast_kit/both5.py`) uses PyTorch's own normalization in its place. On one piece of PHerc. 841 that made no difference we could measure: 35 to 37 ms a pair of image squares in four runs, against 35.0 before, on a clock that moves in steps of 1 ms. The 36 sheets weren't drawn again with it. The new program never used that step.

## Are the maps the same?

- **From run to run, yes.** All 1,480 files were the same bytes, whichever way the scan was fetched. A B200 and a B300 gave the same bytes on 27 of 27 files.
- **Against the released readers, nearly.** Compared on the middle depth of these 36 sheets. The rewritten readers add numbers in another order. Reader V5's maps differ by one step of 254 in 8.5% of 20.6 million pixels. All but 24 pixels are within two steps, and the largest difference is 55. If a map is cut into ink and no ink at 102, 0.014% of the pixels change side. At 64 it is 0.66%. Reader V3 differs by one step at most.
- **Every run checks itself.** It first draws a small known sheet of PHerc. 841, which must come out byte for byte. Otherwise nothing of the run is kept.

![Reader V5 pixel classifications differ between the released and rewritten versions at 136,166 pixels (0.66%) with cutoff 64 and 2,846 pixels (0.014%) with cutoff 102.](results/cutoffs.png)

The figures use the [run timings and downloads](results/speed.csv), [card costs](results/cost.csv) and [map comparisons](results/same_maps.csv). [Reader-only timings](results/readers_alone.csv) exclude scan fetching. To rebuild the figures, install Pillow and the DejaVu Sans fonts, then run [`python3 results/charts.py`](results/charts.py).

## What made it faster

1. **The two readers, step by step for this card** (`ten/`): 3.76 ms for a pair of image squares, front and back, 9.3 times faster than the older program as timed (35.0 ms) when neither has a scan to fetch, with the B200's own matrix steps, and layers of the network joined so that numbers stay on the chip. That alone gives most of the gain.
2. **Cutting on the card** (`cut_on_card/`): the host unpacks the scan's blocks while the GPU cuts layers and draws. No layer files are written.
3. **Averages as whole numbers** (`ten/base.h`): the networks take the average and the spread of every channel over a whole square, again and again. Here each number, or a small sum that always holds the same numbers, becomes a whole number at a fixed scale. Whole numbers give the same sum in any order. So the adding can be spread over the whole card and done in the same step as the multiplication before it, and a square gives the same bytes wherever it stands in a batch. It is one reason for the small differences named above.
4. **A sheet's depths together, neighbors one after the other** (`maps100.py` does this by itself): they share nearly all blocks of the scan, so 11.7 GB are fetched instead of 48.4.

## What the whole workflow cost

Drawing at five depths, with idle time, machine starts, fetching and disks in the price. The first row is a small job, the other two are whole scrolls:

| | For 1,000 cm2 of sheet |
|---|---:|
| 24 December, the released readers on a rented B300, 76 cm2 with the start counted (one depth, times five, and the second half of the older reader taken to be as long as the first) | $48.70 |
| 25 December, this program, read live from the public store (23,265 cm2) | $3.19 |
| 26 December, this program with a shared fast disk (21,447 cm2) | $2.11 |

- These are different scrolls, cards and job sizes, and a small job pays more for its start. The table on top is the like-for-like test.
- **With the readers this fast, the public store became the bottleneck.** On PHerc. 1545 the card waited 43% of the time on 25 December (from the log). With each block fetched once to a disk that all cards read, it waited about 3% (worked out from the squares drawn, not logged).
- Fetching depths together helped much on some scrolls and less on others: in three runs of 26 December the card still worked only 31 to 51% of the time.
- **Shared-disk results are historical.** The Verda shared-disk cache was used for the December 26 runs. Its descriptor-lifetime fix passed local concurrency tests. Live shared-disk validation remains separate from the in-memory cache in this package.

## Use it

Needs one NVIDIA B200 or B300, Ubuntu 22.04 or newer with g++, Python 3.12 or newer with torch 2.16 for CUDA 13.2 and numpy, and internet access. No key.

**First the test: 2 minutes 26 seconds on the B200 we rented, with the compiler and 23 Python packages fetched.** It builds the readers, downloads their weights and code from their authors' pages, draws three published pieces of PHerc. 841 and compares the 27 files with stored sums of this program's own maps. So it shows that your build gives our maps. The comparison with the released readers isn't repeated by it:

```
bash ten/b200/server.sh /tmp/ink
```

The launcher detects the GPU and builds its libraries. Look for `ANSWER: 27 of 27 files have the approved bytes`. The B300 supplied the reference maps. The 2 minute 26 second timing above is from the B200 run. To build for B300 without a GPU, use `INK_SM=103 bash ten/b200/build100.sh /tmp/ink-build run`. The default offline target is B200. On a host with fewer CPU cores, set `INK_BUILD_TIMEOUT=1800` to allow 30 minutes for the launcher to compile the kernels.

**Then your own sheets:**

```
PYTHONPATH=/tmp/ink/extra python3 /tmp/ink/pack/run/maps100.py /tmp/ink/base sheets.json first-run maps
```

Use the same Python as the test. If the test used the fallback compiler, the programs are in `/tmp/ink/again/run`. The completed build path is recorded in `/tmp/ink/work/active-pack`.

`sheets.json` lists the sheets. `src` is a folder with a tifxyz mesh, sampled every eight voxels with XYZ values in the chosen volume level, `volume` the scan in the public store with its level (its packed copy is found by itself), and `shift` moves the layers along the sheet's normal, so five entries with -8, -4, 0, 4 and 8 give five depths. `out` has to begin with `/vol/in/`, and the last part names the folder: `/vol/in/d+0` puts the maps into `maps/d+0` and `maps/v3/d+0`:

```
[{"scroll": "PHerc1545", "volume": "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0", "src": "/data/sheet1.tifxyz", "name": "sheet1", "out": "/vol/in/d+0", "shift": 0},
 {"scroll": "PHerc1545", "volume": "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0", "src": "/data/sheet1.tifxyz", "name": "sheet1", "out": "/vol/in/d+4", "shift": 4}]
```

A run that broke off goes on with the word `skip` at the end. `REFUSE="NAME ..."` makes the program refuse scrolls that you don't want drawn.

**To rewrite a step of your own network:** each step in `ten/` is a pair of files, the card's part (`.cu`) and its caller (`.py`). `NEW=folder bash ten/b200/build100.sh WORK run` builds with yours in their place, and `NEW=folder bash ten/b200/server.sh /tmp/ink2` tells whether the maps changed. If they should change, the word `store` in the next run makes the new known sheet the stored one.

### Drawing independent jobs on one GPU

When the readers spend time waiting for scan blocks, two jobs can share a card. Use the same Python as `server.sh` and give the launcher two or more ordinary sheet lists. Keep the depths of each sheet together in one list. A free slot takes the next list as jobs finish. Each list starts a fresh reader process.

```bash
python3 ten/b200/draw_queue.py /tmp/ink new-maps a.json b.json c.json \
    --workers 2 --gpu-gib 80 --host-gib 48
```

Both memory amounts are examples **per worker** in GiB. First measure a comparable job alone, then allow headroom for the largest job. Large sheets can require more than 80 GiB. Use `--workers 1` if two do not fit. The launcher checks free memory once at startup on a machine with one GPU visible to `nvidia-smi`. It cannot reserve RAM or predict peak use. The workers share a 4 GB scan cache by default. Set `SCAN_MEMORY` in GB to change it.

Use a fresh output directory. The first job writes to `new-maps/0001`, the second to `new-maps/0002`, and so on. Each directory includes the input list, log and run record. A job moves into place only after it succeeds and the known sheet passes. Failures stay in hidden directories such as `new-maps/.0001.partial`. Other jobs continue and the command exits nonzero if any failed.

The launcher adapts the two-worker approach used in previous drawing runs. It has been tested with simulated jobs on a CPU. The performance figures above do not measure this launcher.

Run the queue tests with `python3 tests/test_draw_queue.py`.

## Limits

- **GPU requirements.** B200 uses compute capability 10.0 and B300 uses 10.3. Free more than 65 GB of VRAM. Each build loads libraries for its own GPU.
- **This folder is cut down from our working copy** to the files that this path needs. The source files of its readers have the same checksum as those timed above. The cut-down folder ran as a whole on a rented B200 on 28 December 2026, twice, the second time after the averaging step named above was taken out: all 27 files had the stored bytes both times. The second machine had only what is named under "Use it". In the first run the command for your own sheets also drew a small sheet of PHerc. 841 at two depths. The timing above was driven by a test script, not by `maps100.py`.
- **One scroll, one card, two runs** for the like-for-like test. The older program was timed at one depth and scaled to five.
- **This is about time and cost only.** It doesn't show that the maps can be read better. No ink map is in this folder.
- **The square centimeters that `maps100.py` prints** assume voxels of 9.596 microns and count each requested depth. The areas on this page use each scan's own voxel size.
- The code is dense, because it was tuned step by step on the card. The comments say what each part does. Some name folders of the machines we worked on.

## Credit and license

The code of our own is under the MIT license (`LICENSE`). The readers are by Domenico Russo and the Vesuvius Challenge, the scan format by the makers of vc-delta3d, all MIT. Some averages follow PyTorch's source (BSD 3-Clause). Their notices are in `NOTICE.md`. **Reader V5's weights are CC BY-NC 4.0**, are downloaded from its author and aren't here. The authors haven't reviewed this. The small known sheet is made from the Vesuvius Challenge's open data and keeps its license, CC BY-NC 4.0, see `DATA.md`.

## How it was made

AI agents wrote the code and ran the tests under my direction. No outside expert has checked it.
