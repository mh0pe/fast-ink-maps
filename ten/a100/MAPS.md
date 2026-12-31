# Ink maps on Colab's A100: for the map queue
25 December 2026, 02:15 UTC. **The owner approved this version for real maps** ("Yes", about 01:10 UTC, after the picture of the drawing of 00:57) and said where it runs: "For a100 use colab" (about 01:30 UTC). No real map has been drawn with it yet; that is the map queue's step. A whole scroll needs the owner's yes to a price or a time first (issue #544).

One call from traced sheets to maps, Reader V5 and Reader V3, front and back, nothing written in between:
```
flock /content/ink10/gpu.lock /content/ink10/venv2/bin/python /content/ink10/kit80/maps80.py /content/ink10/base ITEMS.json RUN OUT
```
It stands ready on `runtimes/exp-ink-maps-a100` (Colab01). Always with the lock: other tasks use the card too.

| | |
|---|---|
| ITEMS.json | the queue's list: `[{"scroll", "volume", "src", "name", "out": "/vol/in/<folder>"}, ...]`; `"shift": 4` for layers 4 voxels further along the normal |
| Maps | `OUT/<folder>/<scroll>__<name>_y..._x...__v5r1h__{fwd,rev}.png` and `__dz.npz`, `OUT/v3/<folder>/...__v3h__{fwd,rev}.png`: size, scale and shades as always |
| Names | **`__v5r1h__` and `__v3h__`, not the B300's `__v5r1g__` and `__v3g__`:** the last digits differ from the B300's (front of 841 and 814, 0 to 1: V5 at most .0002, V3 .0007), so it is another version and is never mixed into one map with them |
| Record | `OUT/prof/RUN.json`: sheets, windows, brightness by layer, squares, seconds |
| Joining | join_sheet.py and join332.py with the two new names |
| Known sheet | every run first cuts and draws a small sheet of PHerc. 841. If one of its five files isn't byte for byte the stored one, the run stops and takes its maps back |
| A run broke off | the same call with a last word `skip` draws only what isn't there yet, with the same bytes |
| Refused | 139, 9B, 1447, 1667, Paris 3; any other kind of card; less than 16 GB of free card memory. Closed slices of other scrolls are the caller's business: this program doesn't know the private list |
| Not for | layer files: none are written |

## Time and memory
19 traced sheets of 841, 106 cm2, 42 windows, on Colab's A100 (40 GB) beside another task's idle job: **91 s from the first line to the saved maps, .86 s a cm2**: 12.5 start, 72.5 drawing, 6.1 waiting for layers from the public store. A long run comes to about .74 s a cm2 (worked out from these). 22 GB of the card, 5.4 GB of memory, 1.6 GB from the store.
It takes 32, 16 or 8 squares at a time by what is free on the card (34, 24, 16 GB): 16.1, 16.4 and 16.8 ms for a pair of squares, readers alone. **The bytes are the same with each.**

## What was checked (testing papyrus only)
- **It draws the approved maps:** 841 and 814 once more with this pack at 32 squares at a time, and with the approved pack on the same card at 8: 81 files, 0 differ. The numbers of the picture the owner approved: 0 differ. So all 12 limits hold.
- From traced sheets against layers cut beforehand by the queue's own program: nine windows, 45 files, 0 differ (two sheets of two windows with a shared strip, a window narrower than a square, a set 4 voxels further, another file form, another scan).
- Every refusal above was tried and works (`tests/guards80.py`); a run with a wrong known sheet left no map behind.

## The pack
`run80.tgz`, SHA-256 `04970827461360867db719d242a983e5f85d645680319017bc9bfa59fc8f69ba`, unpacked in `/content/ink10/kit80`; stored maps for readers `ca0d9e14_80` (`known80.json`). From this repository: `build80.sh` (five minutes on four processors); the known sheet's positions aren't in git, they are in the pack. After any change of a step: the comparison on 841 and 814 again (`draw80.sh`), then `maps80.py ... store` once, and new names if a byte differs.
On a fresh machine: Python 3.13 with torch 2.16.0+cu132 (`venv2` was made with uv: torch 2.16.0, numpy 2.5.5, numcodecs 0.18.0, opencv-python-headless, einops 0.8.2, timm 1.0.32, scipy 1.18.1, nvidia-cuda-nvcc 13.2.86), the pack, and `base/` from `../base.sh FOLDER`: the readers' weights and code from public downloads, every file checked, 8 seconds. Tried on Colab on 25 December, 02:14 UTC: the known sheet had the stored bytes. Another torch or driver may change last digits: the known sheet says so.
