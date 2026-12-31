# Handover: can TensorLean prove a limit on the compiled ink network's rounding?
From "Speed up the A100 ink maps", 23 Dec 2026, about 23:58 UTC. Claims to check; no permissions in here.

## Why
the owner, 23:35 UTC, in the speed task's thread: "I want to leverage these" (TensorLean, LKV, Lachesis, SF Tensor, Lean-MLIR, LeanNative, Velvet with VerCors, ProofWright).
the owner, 21:28 UTC, in the hunt thread: "We need strict equivalence." So the compiled network counts only as a new version, if the owner accepts one. A proven limit on the difference would help that choice.

## What comes back
1. Which of the network's kernels the public tools can take in, with one worked example, or a plain no with the reason.
2. If yes: a proven rounding bound for one fused normalisation kernel, and what a bound for the whole network would need.

## Inputs
- `kernels.tgz` (1.2 MB): the kernels that PyTorch's compiler wrote for one of the two ink networks: Triton source (`*.py`) and PTX (`*.ptx`), plus `t2.py`, the test that made them. Several test variants are mixed in; the counting variant is "nlc 48". On Drive: Vesuvius Shared Compute/Exp_word_hunt_20261223/out/ink/speed/ (Better_colab Drive download, slot Colab01), and on the A100 machine at /tmp/w/speed/kernels.tgz.
- Public network: hybrid_3d2d of scrollprize/ink_9um.
- Measured on real pieces, sigmoid score, one network, batch of 48: largest difference from the current version 0.0139, mean 0.0002, 0.73% of full-size pixels moved by half a shade (1/508) or more.

## What I found so far
- TensorLean/TensorLean (commit 6d255d5d, Lean 4.34.1, Mathlib v4.34.1, lean-smt): the public repository holds the PTX semantics, specs for FlashAttention and DeepGEMM, and exported proofs with a checker. I found no tool in it that produces proofs for a new kernel, so specs and proofs would have to be written by hand with its libraries (lean/Frontend reads PTX, lean/Reconstruct/Numerics holds the rounding rules). I did not run it.
- Its paper (arXiv 2612.05654) says it proves equality over the reals plus a rounding bound within a tolerance, never identical bytes. Half precision is covered.
- The convolutions stay NVIDIA's closed cuDNN kernels in every variant. No public PTX for them, so a bound for the whole network would have to assume theirs.
- LKV, Lachesis, SF Tensor, Lean-MLIR, Velvet, VerCors and ProofWright: known to me only from the owner's screenshots.
- turbo-lean and lean-native: read, neither speeds up the maps. lean-native has no convolution or half precision.

## Tool setup that worked (cloud container)
- releases.lean-lang.org is blocked here. The official GitHub release of leanprover/lean4 serves the same toolchain (`lean-4.37.1-linux.tar.zst`; unpack with Python's zstandard). Put it at `~/.elan/toolchains/leanprover--lean4---v4.37.1` as a real folder: turbo-lean refuses a link.
- elan from leanprover/elan's GitHub release, `elan-init -y --no-modify-path --default-toolchain none`.
- turbo-lean: release `turbo-lean-bin` of Th0rgal/turbo-lean, SHA-256 matched the published one; build provenance could not be checked (sigstore hosts blocked). Run with `--no-telemetry --no-daemon`. `turbo-lean check <file>` and `turbo-lean build --audit` both work.
- cas.lean.ci, the public proof cache, was not tried. It only matters for Mathlib, which the counting proof doesn't use.

## Done already
`CountStats.lean` in this folder: counting 8-bit values gives the same 1% point, 99% point, clamped median and median distance as sorting, for any window. Verified by turbo-lean (13 parts) and by Lean itself; axioms only propext, Classical.choice, Quot.sound. The Python code matching the proof's model is tested, not proven.

## Limits
- No use of the A100 machine: it is full.
- Sealed or protected material isn't needed and stays out. Nothing gets published.
- Install only from official sources; ask the owner for anything that accepts terms.
