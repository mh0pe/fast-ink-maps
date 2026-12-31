"""Draw independent sheet lists on one GPU, sharing the queue and scan cache.

Run server.sh first. Each input is a regular maps100.py list of sheets.
Group all depths of one sheet in the same list for scan reuse. Each child runs
the regular known-sheet check. Only a verified job gets a finished directory.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time


def free_gib():
    """Available GPU and host memory on a single-GPU machine, without torch."""
    report = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip().splitlines()
    if len(report) != 1:
        raise ValueError("Run on a machine with one GPU visible to nvidia-smi.")
    host = next(int(line.split()[1]) << 10 for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:"))
    cg = Path("/sys/fs/cgroup")
    for limit, usage in (("memory.max", "memory.current"),
                         ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        try:
            left = int((cg / limit).read_text()) - int((cg / usage).read_text())
        except (OSError, ValueError):
            continue
        host = min(host, left)
    return int(report[0]) / 1024, max(host, 0) / (1 << 30)


def validate(path):
    items = json.loads(path.read_text())
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} needs a nonempty list of sheets")
    for row in items:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k]
                                           for k in ("scroll", "volume", "src", "name", "out")):
            raise ValueError(f"{path} needs scroll, volume, src, name and out for each sheet")
        prefix = "/vol/in/"
        parts = [row["scroll"], row["name"], *row["out"][len(prefix):].split("/")]
        if not row["out"].startswith(prefix) or any(p in ("", ".", "..") or "/" in p for p in parts):
            raise ValueError(f"Invalid sheet name, scroll or output path in {path}")
    return items


def start(work, program, dest, scratch, index, path, items, *, host_gib=12):
    tag = f"{index:04d}"
    pending = dest / f".{tag}.partial"
    pending.mkdir()
    # Separate known-sheet output and scan comparison scratch. sheet10 writes
    # same_<volume>.json.t non-exclusively in BASE/scans on its first run.
    base = scratch / tag
    base.mkdir()
    for name in ("reader-v5.pt", "v3kit", "opt", "speed2", "free"):
        if (work / "base" / name).exists():
            (base / name).symlink_to(work / "base" / name)
    manifest = pending / "sheets.json"
    manifest.write_text(json.dumps(items, indent=2) + "\n")
    env = dict(os.environ, PYTHONPATH=str(work / "extra"), PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", SCAN_MEMORY_NAME=str(scratch / "scan-cache"))
    env.pop("PYTHONOPTIMIZE", None)  # Keep the reader's validation assertions.
    env.setdefault("SCAN_MEMORY", str(max(4, min(16, host_gib // 3))))
    print(f"{tag} starting {path}", flush=True)
    with (pending / "run.log").open("w") as log:
        child = subprocess.Popen(
            [sys.executable, str(program), str(base), str(manifest), tag, str(pending)],
            stdout=log, stderr=subprocess.STDOUT, env=env,
        )
    return child, pending, tag


def draw(work, dest, manifests, workers, gpu_gib, host_gib):
    work, dest = work.resolve(), dest.absolute()
    program = Path((work / "work/active-pack").read_text().strip()) / "maps100.py"
    if not program.is_file() or not (work / "base").is_dir():
        raise ValueError("No completed build here. Run server.sh first.")
    if workers not in (1, 2) or gpu_gib < 61 or host_gib < 1:
        raise ValueError("Use 1 or 2 workers, at least 61 GiB per GPU worker and a host RAM budget.")
    jobs = deque((i, p, validate(p)) for i, p in enumerate(manifests, 1))
    slots = min(workers, len(jobs))
    gpu, host = free_gib()
    if gpu < slots * gpu_gib or host < slots * host_gib:
        raise ValueError(f"Need {slots * gpu_gib} GiB GPU and {slots * host_gib} GiB host RAM. "
                         f"Available {gpu:.1f} and {host:.1f} GiB.")
    dest.mkdir(parents=True, exist_ok=False)
    live, failed = [], []
    with tempfile.TemporaryDirectory(prefix="ink-queue-") as tmp:
        try:
            while jobs or live:
                while jobs and len(live) < slots:
                    if live:
                        gpu_now, host_now = free_gib()
                        if gpu_now < gpu_gib or host_now < host_gib:
                            break
                    elif failed:
                        gpu_now, host_now = free_gib()
                        if gpu_now < gpu_gib or host_now < host_gib:
                            raise RuntimeError(
                                f"Need {gpu_gib} GiB GPU and {host_gib} GiB host RAM to start next job. "
                                f"Available {gpu_now:.1f} and {host_now:.1f} GiB."
                            )
                    live.append(start(work, program, dest, Path(tmp), *jobs.popleft(), host_gib=host_gib))
                for task in list(live):
                    child, pending, tag = task
                    if child.poll() is None:
                        continue
                    live.remove(task)
                    shutil.rmtree(Path(tmp) / tag)
                    try:
                        record = json.loads((pending / "prof" / f"{tag}.json").read_text())
                        valid = record.get("check") == {"PHerc0841__check10": 0} and record.get("files")
                    except (OSError, ValueError, AttributeError):
                        valid = False
                    if child.returncode or not valid:
                        failed.append(tag)
                        print(f"{tag} failed. See {pending / 'run.log'}", file=sys.stderr)
                    else:
                        pending.rename(dest / tag)
                        print(f"{tag} finished", flush=True)
                if live:
                    time.sleep(0.2)
        finally:
            for child, *_ in live:
                if child.poll() is None:
                    child.terminate()
            for child, *_ in live:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="server.sh working directory")
    parser.add_argument("dest", type=Path, help="new output directory")
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--workers", choices=(1, 2), type=int, default=1)
    parser.add_argument("--gpu-gib", type=int, required=True, help="GPU budget per worker in GiB")
    parser.add_argument("--host-gib", type=int, required=True, help="host RAM per worker including scan cache")
    args = parser.parse_args()
    try:
        return draw(**vars(args))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(128 + sig))
    sys.exit(main())
