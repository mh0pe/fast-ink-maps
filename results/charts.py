"""Rebuild the README figures from this directory with Python and Pillow."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
NAVY, MUTED, BLUE, TEAL = "#142e45", "#40596d", "#49789f", "#00766c"
S = 3
W = 940


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Chart:
    def __init__(self, height, title, details):
        self.im = Image.new("RGB", (W*S, height*S), "#f6f8fa")
        self.draw = ImageDraw.Draw(self.im)
        self.text(25, 39, title, 24, bold=True)
        self.text(25, 70, details, 16, MUTED)

    def text(self, x, y, value, size=16, color=NAVY, bold=False, right=False):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        self.draw.text((S*x, S*y), value, fill=color, font=ImageFont.truetype(face, size*S),
                       anchor="rs" if right else "ls")

    def bar(self, x, y, length, color, h=22):
        xx, yy = S*x, S*y
        width, height = round(S*length), S*h
        self.draw.rectangle((xx, yy, xx+width-1, yy+height-1), fill=color or "#fae7ce")
        if color is None:
            for i in range(0, width+height, S*7):
                a, b = max(i-height, 0), min(i, width)
                self.draw.line((xx+a, yy+i-a, xx+b, yy+i-b), fill="#a66322", width=2*S)

    def save(self, name):
        self.im.save(ROOT / name, optimize=True)


def benchmark():
    runs, costs = rows("speed.csv"), rows("cost.csv")[:4]
    assert [r["depths"] for r in runs] == ["1", "5", "5", "5"]
    assert all(r["sheets"] == "36" for r in runs)
    assert all(r["sheet_cm2"] == "152.6" for r in costs)
    times = [float(r["start_to_last_map_s"]) * 5 / int(r["depths"]) for r in runs]
    gb = [Decimal(r["downloaded_GB"]) * 5 / int(r["depths"]) for r in runs]
    dollars = [r["dollars_for_1000_cm2_at_five_depths"] for r in costs]
    fig = Chart(401, "Five depths on one NVIDIA B200",
                "PHerc. 1545    /    36 sheets    /    152.6 cm²    /    both faces    /    Readers V3 and V5")
    for x, title in [(25, "Run"), (241, "Elapsed time"), (575, "Downloaded"), (915, "Cost¹")]:
        fig.text(x, 114, title, bold=True, right=x == 915)
    names = ["Older · estimated", "Separate depths", "Together · run 1", "Together · run 2"]
    for i, color in enumerate([None, BLUE, TEAL, TEAL]):
        y = 133 + 48*i
        data = gb[i].quantize(Decimal(".1"), rounding=ROUND_HALF_UP)
        fig.text(25, y+17, names[i], 17)
        fig.bar(241, y, 213*times[i]/max(times), color)
        fig.text(548, y+17, f"{times[i]:,.0f} s", bold=True, right=True)
        fig.bar(575, y, 152*float(gb[i]/max(gb)), color)
        fig.text(818, y+17, f"{data} GB", bold=True, right=True)
        fig.text(915, y+17, "$"+dollars[i], 17, bold=True, right=True)
    fig.bar(25, 325, 890, "#ced9e1", 1)
    fig.text(25, 353, "Hatched bars scale one depth by five, including startup. Other bars show measured runs.", 15, MUTED)
    fig.text(25, 379, "¹ B200 card time per 1,000 cm² at $3.76/hour. Both bar scales start at zero.", 15, MUTED)
    fig.save("five-depths.png")


def cutoffs():
    changes = [r for r in rows("same_maps.csv") if "change side at a cutoff" in r["compared"]]
    assert len(changes) == 2 and all(r["files_or_pixels"] == "20.6 million pixels" for r in changes)
    fig = Chart(255, "How often do the two V5 maps disagree?",
                "Rewritten and released Reader V5    /    PHerc. 1545    /    middle depth    /    20.6 million pixels")
    values = []
    for test in changes:
        count, percent = re.fullmatch(r"(\d+) \(([\d.]+%)\)", test["result"]).groups()
        values.append((int(test["compared"].split()[-1]), int(count), percent))
    for i, (threshold, count, percent) in enumerate(sorted(values)):
        y = 103 + 52*i
        fig.text(25, y+19, f"Cutoff {threshold}", 17, bold=True)
        fig.bar(161, y, 490*count/max(v[1] for v in values), BLUE, 24)
        fig.text(823, y+19, f"{count:,} pixels", 17, right=True)
        fig.text(915, y+19, percent, 17, bold=True, right=True)
    fig.bar(25, 205, 890, "#ced9e1", 1)
    fig.text(25, 233, "Bars count pixels on opposite sides of the same threshold. Neither reader supplies ground truth.", 15, MUTED)
    fig.save("cutoffs.png")


if __name__ == "__main__":
    benchmark()
    cutoffs()
