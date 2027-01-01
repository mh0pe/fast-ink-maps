# Contributing to `fast-ink-maps`

Thank you for contributing to `fast-ink-maps`. Because this repository houses both
hardware-locked CUDA kernels (`ten/`, `cut_on_card/`) with pinned reference digests and
portable host orchestration / screening / prefetch modules, please follow the checks below
before opening a pull request.

## 1. Locked Baseline Invariant

All baseline kernel, cutter, benchmark, and license files (`ten/**` baseline files,
`cut_on_card/**`, `fast_kit/**`, `rewrite/**`, `results/**`, `DATA.md`, `NOTICE.md`, `LICENSE`)
are locked byte-for-byte against `origin/main` by
[`tests/test_additions_and_invariants.py`](tests/test_additions_and_invariants.py).

- Do **not** modify or delete baseline files unless intentionally performing a full re-baseline of
  `ten/run/sheet10.py` `state()` CRC32 digests (`466401ed` for B200 dual-arch `sm_100`/`sm_103`
  packs, historical single-arch `d2d01b1a`, and `77fe66e6` for B300-only `INK_SM=103` packs) and
  `cut_on_card` SHA-256 digests.
- Strictly additive modules and tests belong under [`draw_opt/`](ADDITIONS.md),
  [`multidepth/`](multidepth/multidepth_cut37.py), [`prefetch/`](prefetch/shared_ct_prefetch.py),
  [`ten/a100/`](ten/a100/README.md), [`ten/proof/`](ten/proof/PROOFS.md), and `tests/`.

## 2. Running Unit Tests and Coverage Locally

Install the lightweight CPU test dependencies (Python 3.12+):

```bash
pip install numpy pytest pytest-cov Pillow opencv-python-headless
```

Compile the portable C++17 / OpenMP surface cutter check and run the test suite with coverage
enforced at `>= 95%` across the 12 host, orchestration, optimization, prefetch, multidepth, and
chart modules configured in [`.coveragerc`](.coveragerc):

```bash
g++ -O2 -std=c++17 -ffp-contract=off -fopenmp -fPIC -shared \
    cut_on_card/cut_cpu.cpp -o /tmp/libcut_cpu.so

PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
    --cov=draw_opt --cov=multidepth --cov=prefetch --cov=results --cov=ten/b200 \
    --cov-config=.coveragerc --cov-report=term-missing --cov-fail-under=95 tests
```

If your changes shift statement coverage by more than `1.0` percentage point, regenerate
[`assets/coverage.svg`](assets/coverage.svg) from the `coverage.py` JSON report so CI's badge
consistency check passes.

## 3. Docker Verification

Verify the default lightweight CPU container image locally:

```bash
docker build -t fast-ink-maps:ci .
docker run --rm fast-ink-maps:ci
```

To build the optional CUDA Toolkit stage (which also compiles `cut_on_card/cut.cu` with
`nvcc -cudart shared`):

```bash
docker build --target cuda -t fast-ink-maps:cuda .
```

## 4. Simulated B200 (PantheonSim) and Hardware GPU Verification

- **GitHub Actions simulated NVIDIA B200 (`pantheonsim-cuda` job):** Every pull request boots a
  simulated NVIDIA B200 via [`pantheongpu/pantheonsim`](https://github.com/pantheongpu/pantheonsim),
  verifies live `nvidia-smi` / `draw_queue.free_gib()` reporting, compiles both
  `cut_on_card/cut.cu` (`nvcc -fmad=false -cudart shared`) and `cut_on_card/cut_cpu.cpp`
  (`g++ -ffp-contract=off`), asserts **0-byte difference** between GPU and CPU slab cuts on a
  synthetic 3D scroll volume and surface mesh, and runs a CUDA C++ kernel test against
  `ten/base.h` (`near16`, `pack<BF>`, `lo<BF>`, `hi<BF>`).
- **Real B200 (`sm_100`) / B300 (`sm_103`) hardware verification:** Changes to Blackwell
  `tcgen05` kernels require running `bash ten/b200/server.sh /tmp/ink` on physical hardware and
  confirming `ANSWER: 27 of 27 files have the approved bytes, 27 the approved numbers`.

## 5. Open-Data and License Hygiene

- **Synthetic fixtures only:** All unit tests, issue attachments, and pull request fixtures must
  use small synthetic arrays generated in memory or `tmp_path`.
- **Never include restricted or unpublished data:** Never commit or post unpublished papyrus
  readings, coordinates or crops from `PHerc. Paris 4` or `PHerc. 1447`, downloaded CT volumes,
  or raw `CC BY-NC 4.0` ink maps or Reader V5 model weights (see [`DATA.md`](DATA.md) and
  [`NOTICE.md`](NOTICE.md)).
