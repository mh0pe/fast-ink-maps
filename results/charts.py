"""Rebuild the README figures from this directory with Python and Pillow."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
NAVY, MUTED, BLUE, TEAL, SLATE, GRID = "#142e45", "#40596d", "#49789f", "#00766c", "#5d6f7e", "#ced9e1"
S = 3
W = 940


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Chart:
    def __init__(self, height, title, details):
        self.im = Image.new("RGB", (W * S, height * S), "#f6f8fa")
        self.draw = ImageDraw.Draw(self.im)
        self.text(25, 39, title, 24, bold=True)
        self.text(25, 70, details, 16, MUTED)

    def text(self, x, y, value, size=16, color=NAVY, bold=False, right=False):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        self.draw.text((S * x, S * y), value, fill=color, font=ImageFont.truetype(face, size * S),
                       anchor="rs" if right else "ls")

    def bar(self, x, y, length, color, h=22):
        if length <= 0:
            return
        xx, yy = S * x, S * y
        width, height = max(1, round(S * length)), S * h
        self.draw.rectangle((xx, yy, xx + width - 1, yy + height - 1), fill=color or "#fae7ce")
        if color is None:
            for i in range(0, width + height, S * 7):
                a, b = max(i - height, 0), min(i, width)
                self.draw.line((xx + a, yy + i - a, xx + b, yy + i - b), fill="#a66322", width=2 * S)

    def save(self, name):
        self.im.save(ROOT / name, optimize=True)


def benchmark():
    runs, costs = rows("speed.csv"), rows("cost.csv")[:7]
    assert [r["depths"] for r in runs] == ["1", "5", "5", "5", "5", "5", "5"]
    assert all(r["sheets"] == "36" for r in runs)
    assert all(r["sheet_cm2"] == "152.6" for r in costs)
    times = [float(r["start_to_last_map_s"]) * 5 / int(r["depths"]) for r in runs]
    gb = [Decimal(r["downloaded_GB"]) * 5 / int(r["depths"]) for r in runs]
    dollars = [r["dollars_for_1000_cm2_at_five_depths"] for r in costs]
    names = [
        "Older · estimated",
        "Five starts · separate",
        "One start · separate",
        "Together · run 1",
        "Together · run 2",
        "Shared disk · run 1²",
        "Shared disk · run 2²",
    ]
    colors = [None, SLATE, BLUE, TEAL, TEAL, "#1f6f50", "#1f6f50"]
    fig = Chart(525, "Five depths on one NVIDIA B200",
                "PHerc. 1545    /    36 sheets    /    152.6 cm²    /    both faces    /    Readers V3 and V5")
    for x, title in [(25, "Run"), (251, "Elapsed time"), (585, "Live S3 download"), (915, "Cost¹")]:
        fig.text(x, 114, title, bold=True, right=x == 915)
    for i, color in enumerate(colors):
        y = 133 + 44 * i
        data = gb[i].quantize(Decimal(".1"), rounding=ROUND_HALF_UP)
        fig.text(25, y + 17, names[i], 16)
        fig.bar(251, y, 208 * times[i] / max(times), color)
        fig.text(552, y + 17, f"{times[i]:,.0f} s", bold=True, right=True)
        if data > 0:
            fig.bar(585, y, 148 * float(gb[i] / max(gb)), color)
            label = f"{data} GB"
        else:
            label = "0.0 GB live"
        fig.text(828, y + 17, label, bold=True, right=True)
        fig.text(915, y + 17, "$" + dollars[i], 16, bold=True, right=True)
    fig.bar(25, 444, 890, GRID, 1)
    fig.text(25, 470, "Hatched bar scales one depth (365 s, incl. unshipped V3 averaging step) by five; startup-once: 6.9×–7.5×.", 14, MUTED)
    fig.text(25, 493, "¹ B200 card time per 1,000 cm² at $3.76/hour. All six new runs match on all 1,480 files.", 14, MUTED)
    fig.text(25, 514, "² Pre-staged shared disk (7.7 GB read from disk) plus 37-layer five-depth cut; outside standalone package.", 14, MUTED)
    fig.save("five-depths.png")


def cutoffs():
    v5_changes = [r for r in rows("same_maps.csv") if r["compared"].startswith("Reader V5, pixels that change side")]
    v3_changes = [r for r in rows("same_maps.csv") if r["compared"].startswith("Reader V3, pixels that change side")]
    assert len(v5_changes) == 5 and len(v3_changes) == 5

    def parse(items):
        out = {}
        for test in items:
            count, percent = re.fullmatch(r"(\d+) \(([\d.]+%)\)", test["result"]).groups()
            out[int(test["compared"].split()[-1])] = (int(count), percent)
        return out

    v5, v3 = parse(v5_changes), parse(v3_changes)
    thresholds = sorted(v5)
    max_count = max(v5[t][0] for t in thresholds)
    fig = Chart(440, "How often do rewritten and released maps disagree?",
                "PHerc. 1545    /    middle depth    /    20.6 million pixels    /    five thresholds (of 254)")
    fig.text(25, 114, "Cutoff", bold=True)
    fig.text(145, 114, "Pixels flipping side  (top: Reader V5 · bottom: Reader V3)", bold=True)
    fig.text(815, 114, "V5 / V3 count", bold=True, right=True)
    fig.text(915, 114, "V5 %", bold=True, right=True)
    for i, t in enumerate(thresholds):
        y = 134 + 48 * i
        c5, p5 = v5[t]
        c3, p3 = v3[t]
        fig.text(25, y + 19, f"{t}  ({t/254:.2f})", 15, bold=True)
        fig.bar(145, y + 3, 470 * c5 / max_count, BLUE, 13)
        fig.bar(145, y + 19, 470 * c3 / max_count, TEAL, 11)
        fig.text(815, y + 19, f"{c5:,} / {c3:,}", 14, right=True)
        fig.text(915, y + 19, p5, 15, bold=True, right=True)
    fig.bar(25, 378, 890, GRID, 1)
    fig.text(25, 404, "Against a 32-bit float reference on PHerc. 841, rewritten FP16 V5 is 18×–35× closer than released BF16 V5.", 14, MUTED)
    fig.text(25, 426, "Mean abs diff: 0.0000183 vs 0.00064. Bars compare implementations; neither reader supplies ground truth.", 14, MUTED)
    fig.save("cutoffs.png")


def workflow_and_cards():
    costs = rows("cost.csv")[7:]
    assert len(costs) == 7
    short_labels = [
        "Dec 24 · 2 released progs (Modal B300)",
        "Dec 24 · older combined (Modal B300)",
        "Dec 25 · new, live S3 (Nebius B300 spot)",
        "Dec 25 · new, live S3 (Verda B200 spot)",
        "Dec 26 · shared disk day avg (B200 spot)",
        "Dec 26 · 4-B200 shared disk peak",
        "Dec 28 · queue batch, 26 jobs (B200 spot)",
    ]
    w_colors = [None, SLATE, "#3b6b94", BLUE, TEAL, "#1f6f50", "#1f6f50"]
    vals = [float(r["dollars_for_1000_cm2_at_five_depths"]) for r in costs]
    areas = [f"{int(float(r['sheet_cm2'])):,} cm²" for r in costs]
    fig = Chart(640, "All-in workflow cost and multi-GPU reader scaling",
                "Top: total cost per 1,000 cm² at five depths    /    Bottom: reader pair latency & 1- vs 2-worker live S3")
    fig.text(25, 112, "Workflow (different scrolls, cards & job sizes)", bold=True)
    fig.text(685, 112, "Area", bold=True, right=True)
    fig.text(915, 112, "$ / 1,000 cm²", bold=True, right=True)
    for i, val in enumerate(vals):
        y = 128 + 38 * i
        fig.text(25, y + 15, short_labels[i], 14)
        fig.bar(365, y + 2, 230 * val / max(vals), w_colors[i], 19)
        fig.text(685, y + 15, areas[i], 13, MUTED, right=True)
        fig.text(915, y + 15, f"${val:.2f}", 15, bold=True, right=True)
    fig.bar(25, 401, 890, GRID, 1)

    fig.text(25, 430, "Reader pair latency (V5 + V3, no fetch)", bold=True)
    fig.text(500, 430, "1 vs 2 workers on one GPU (live S3)", bold=True)
    gpu_rows = [
        ("B300 (sm_103, this repo)", 3.46, TEAL, "8.2× vs 28.4 ms"),
        ("B200 (sm_100, this repo)", 3.76, TEAL, "9.3× vs 35.0 ms"),
        ("A100 40GB (sm_80, separate)", 16.10, BLUE, "4.6× vs 73.7 ms"),
        ("RTX PRO 6000 (sm_120, split)", 18.82, SLATE, "5.1× slower V5"),
    ]
    for i, (label, ms, color, note) in enumerate(gpu_rows):
        y = 446 + 34 * i
        fig.text(25, y + 14, label, 13)
        fig.bar(240, y + 2, 130 * ms / 18.82, color, 16)
        fig.text(445, y + 14, f"{ms:.2f} ms", 13, bold=True, right=True)

    worker_rows = [
        ("B200 · 1 worker", 2.57, BLUE),
        ("B200 · 2 workers", 4.08, TEAL),
        ("B300 · 1 worker", 3.80, BLUE),
        ("B300 · 2 workers", 7.90, TEAL),
    ]
    for i, (label, rate, color) in enumerate(worker_rows):
        y = 446 + 34 * i
        fig.text(500, y + 14, label, 13)
        fig.bar(655, y + 2, 180 * rate / 7.90, color, 16)
        fig.text(915, y + 14, f"{rate:.2f} cm²/s", 13, bold=True, right=True)

    fig.bar(25, 592, 890, GRID, 1)
    fig.text(25, 618, "B200 pre-staged RAM reaches 6.88 cm²/s (98% busy). Dec 26 shared-disk runs also used 37-layer five-depth cutting.", 14, MUTED)
    fig.save("workflow-and-cards.png")


if __name__ == "__main__":
    benchmark()
    cutoffs()
    workflow_and_cards()
