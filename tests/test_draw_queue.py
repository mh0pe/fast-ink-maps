"""Exercise the real queue with a small CPU-only stand-in for the renderer."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ten/b200"))
import draw_queue


FAKE_RENDERER = """
import json, os, sys, time
from pathlib import Path
base, manifest, tag, out = sys.argv[1:]
assert (Path(base) / 'reader-v5.pt').is_file()
assert os.environ['REFUSE'] == 'excluded-example'
job = json.loads(Path(manifest).read_text())[0]['name']
out = Path(out)
assert not (out / 'prof').exists()
(out / 'prof').mkdir()
if job == 'crash':
    sys.exit(3)
if job == 'slow':
    deadline = time.monotonic() + 8
    while not (out.parent / '0003').exists():
        assert time.monotonic() < deadline, 'job 3 should finish before slow job 1'
        time.sleep(0.05)
if job != 'no-record':
    record = dict(check={'PHerc0841__check10': int(job == 'bad-check')}, files=['one.vol'],
                  cache=os.environ['SCAN_MEMORY_NAME'], base=base)
    (out / 'prof' / (tag + '.json')).write_text(json.dumps(record))
"""


class TestQueue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = w = Path(tmp.name)
        self.dest = w / "maps"
        for name in ("base", "work", "again/run"):
            (w / name).mkdir(parents=True)
        (w / "base/reader-v5.pt").touch()
        (w / "work/active-pack").write_text(str(w / "again/run") + "\n")
        (w / "again/run/maps100.py").write_text(FAKE_RENDERER)
        self.enterContext(patch.dict("os.environ", REFUSE="excluded-example"))

    def run_jobs(self, names, available=(200, 128)):
        jobs = []
        for name in names:
            row = dict(scroll="demo", volume="scan", name=name, src="mesh", out="/vol/in/a")
            path = self.work / f"{name}.json"
            path.write_text(json.dumps([row]))
            jobs.append(path)
        with patch.object(draw_queue, "free_gib", return_value=available):
            return draw_queue.draw(self.work, self.dest, jobs, 2, 80, 40)

    def test_independent_workers(self):
        self.assertEqual(self.run_jobs(["slow", "fast", "later"]), 0)
        reports = [json.loads(p.read_text()) for p in self.dest.glob("*/prof/*.json")]
        self.assertEqual(len({r["base"] for r in reports}), 3)
        self.assertEqual(len({r["cache"] for r in reports}), 1)

    def test_failures_do_not_publish_or_block_next_job(self):
        self.assertEqual(self.run_jobs(["crash", "bad-check", "no-record", "ok"]), 1)
        for tag in ("0001", "0002", "0003"):
            self.assertFalse((self.dest / tag).exists())
            self.assertTrue((self.dest / f".{tag}.partial/run.log").exists())
        self.assertTrue((self.dest / "0004").is_dir())

    def test_budgets(self):
        for available in [(159, 200), (200, 79)]:
            with self.assertRaises(ValueError):
                self.run_jobs(["a", "b"], available)
            self.assertFalse(self.dest.exists())

    def test_fresh_destination(self):
        self.dest.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_jobs(["a"])

    def test_invalid_manifest(self):
        path = self.work / "bad.json"
        path.write_text(json.dumps([dict(scroll="demo", volume="scan", src="mesh",
                                         name="item", out="/vol/in/../escape")]))
        with self.assertRaises(ValueError):
            draw_queue.validate(path)


if __name__ == "__main__":
    unittest.main()
