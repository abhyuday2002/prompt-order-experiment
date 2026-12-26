"""Draws the README figures and prints the README's headline numbers, all from saved results.

    python figures/draw.py

Needs numpy, matplotlib and pillow. Writes figures/{orders,results,winner}.png.
"""
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent / "experiments"
FIRST, WIDER = STUDIES / "09_qwen_order", STUDIES / "10_schedule_landscape"
INK, MUTED, BLUE, GREY, GRID = "#191919", "#666666", "#257de0", "#b9b7b0", "#e4e3df"
PARITY = [0, 3, 5, 6]
EXAMPLE = 84  # row of cell A: "and the lesson , in the end , is nothing new ."
NAMES = {"s03": "SmolLM2 360M", "s17": "SmolLM2 1.7B", "q05": "Qwen2.5 0.5B", "q15": "Qwen2.5 1.5B"}
TASKS = {"sst2": "movie reviews", "trec": "question types", "subj": "plot or review"}
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]


def save(fig, name):
    path = HERE / name
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").quantize(64, dither=Image.Dither.NONE).save(path, optimize=True)


def clean(ax):
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def orders():
    """One real query from study 09, read in the four PARITY orders."""
    data = np.load(FIRST / "results" / "A.npz")
    order, logits = data["orders"][EXAMPLE, 0], data["logits"][EXAMPLE, 0]
    number = {int(i): n + 1 for n, i in enumerate(order[0])}
    margin = (logits[:, 1] - logits[:, 0]).astype(float)
    chance = lambda m: 100 / (1 + math.exp(-m))
    fig, ax = plt.subplots(figsize=(8.8, 3.6), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, 38)
    ax.axis("off")
    ax.text(16, 35, "Order of the eight examples", fontsize=10, color=MUTED, va="center")
    ax.text(78, 35, "Model's answer", fontsize=10, color=MUTED, va="center")
    for row, k in enumerate(PARITY):
        y = 27 - 7.2 * row
        ax.text(0, y + 2.6, f"Order {row + 1}", va="center", fontsize=11, color=INK)
        for j, item in enumerate(order[k]):
            n, x = number[int(item)], 16 + 7.2 * j
            face = BLUE if n <= 4 else "#e4e3df"
            ax.add_patch(FancyBboxPatch((x, y), 6.2, 5.2, boxstyle="round,pad=0,rounding_size=0.8", fc=face, ec=face))
            ax.text(x + 3.1, y + 2.5, str(n), ha="center", va="center", fontsize=11, color="white" if n <= 4 else INK)
        c = chance(margin[k])
        ax.text(78, y + 2.6, "positive" if c > 50 else "negative", va="center", fontsize=11, color=INK,
                fontweight="bold" if c > 50 else "normal")
        ax.text(100, y + 2.6, f"{c:.0f}% positive", ha="right", va="center", fontsize=10, color=MUTED)
    mean = chance(margin[PARITY].mean())
    ax.plot([0, 100], [3.4, 3.4], color=GRID, lw=1)
    ax.text(0, 0.8, "Average of the four", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.text(78, 0.8, "positive" if mean > 50 else "negative", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.text(100, 0.8, f"{mean:.0f}% positive", ha="right", va="center", fontsize=10, color=MUTED)
    ax.set_title("Same model, same examples, same question. Only the order changes.", loc="left", fontsize=12.5, color=INK)
    save(fig, "orders.png")
    print("example, % positive:", [round(chance(margin[k])) for k in PARITY], "average", round(mean))


def first_test():
    """Variance relative to four random orders for the two 8-example cells of study 09."""
    text, out = (FIRST / "summary.txt").read_text(), {}
    for cell in "AB":
        line = re.search(rf"## {cell}:.*?\nV x1000: (.*)", text).group(1)
        v = {k: float(x) for k, x in re.findall(r"(\w+) ([\d.]+)", line)}
        for name, key in [("pairs", "pairs4"), ("half", "half"), ("parity", "parity")]:
            out.setdefault(name, []).append(100 * v[key] / v["random4"])
    return out


def wider_test():
    """The same for the seven cells of study 10, plus PARITY against HALF with its interval."""
    text, out, versus = (WIDER / "summary.txt").read_text(), {}, {}
    for cell, block in re.findall(r"## (\w+-\w+): \d+ queries\n(.*?)\n\n", text, re.S):
        r = {k: [float(x) for x in v] for k, *v in
             re.findall(r"reduction vs ([\w ]+): (-?[\d.]+)% \[(-?[\d.]+), (-?[\d.]+)\]", block)}
        parity = 100 - r["four random"][0]
        out.setdefault("parity", []).append(parity)
        out.setdefault("half", []).append(100 * parity / (100 - r["HALF"][0]))
        out.setdefault("pairs", []).append(100 * parity / (100 - r["two reversal pairs"][0]))
        versus[cell] = r["HALF"]
    assert len(versus) == 7
    return out, versus


def results(first, wider):
    mean = lambda v: math.exp(sum(map(math.log, v)) / len(v))
    rows = [("random", "Four random orders"), ("pairs", "Two mirrored pairs"), ("half", "HALF"), ("parity", "PARITY")]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), layout="constrained", sharey=True)
    for ax, data, title in [(axes[0], first, "First test: 2 models, 1 task"), (axes[1], wider, "Wider test: 4 models, 3 tasks")]:
        for y, (key, _) in enumerate(rows):
            points = data.get(key, [])
            value = mean(points) if points else 100
            ax.barh(y, value, height=0.5, color=BLUE if key == "parity" else GREY, zorder=2)
            ax.scatter(points, [y] * len(points), s=22, color="white", edgecolor=INK, linewidth=1, zorder=4)
            ax.text(168, y, f"{value:.0f}%", ha="right", va="center", fontsize=11, fontweight="bold", color=INK)
            print(title, key, round(value, 1), [round(p) for p in points])
        ax.set_xlim(-2, 170)
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"], color=MUTED)
        ax.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        clean(ax)
    axes[0].invert_yaxis()
    fig.suptitle("Wobble left after four readings (four random orders = 100%, lower is better)", x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.supxlabel("Circles are the separate model and task combinations.", x=0.01, ha="left", fontsize=9, color=MUTED)
    save(fig, "results.png")


def winner(versus):
    """Ratio of variances on a log axis, so twice as good and twice as bad are the same distance from even."""
    cells = sorted(versus, key=lambda c: -versus[c][0])
    fig, ax = plt.subplots(figsize=(8.8, 3.5), layout="constrained")
    for y, cell in enumerate(cells):
        point, low, high = (1 - v / 100 for v in versus[cell])
        ax.plot([high, low], [y, y], color=BLUE if low < 1 else (INK if high > 1 else GREY), lw=2, zorder=3, solid_capstyle="round")
        ax.scatter([point], [y], s=64, color=BLUE if low < 1 else (INK if high > 1 else GREY), edgecolor="white", linewidth=1.5, zorder=4)
    ax.axvline(1, color=MUTED, lw=1, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 2.8)
    ax.minorticks_off()
    ax.set_xticks([0.5, 1, 2], ["half the wobble", "even", "twice the wobble"], color=MUTED)
    ax.set_yticks(range(len(cells)), ["{}, {}".format(NAMES[c[:3]], TASKS[c[4:]]) for c in cells], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    clean(ax)
    ax.text(0.505, -0.95, "PARITY is steadier", fontsize=10, color=INK, va="center")
    ax.text(2.78, -0.95, "HALF is steadier", fontsize=10, color=INK, ha="right", va="center")
    ax.set_ylim(len(cells) - 0.5, -1.4)
    fig.suptitle("PARITY's wobble compared with HALF's", x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.supxlabel("Lines are 95% intervals. Grey means too close to call.", x=0.01, ha="left", fontsize=9, color=MUTED)
    save(fig, "winner.png")


def changed_answers():
    """Share of questions whose answer differs between any of the sixteen orders of one shuffle."""
    shares = []
    for folder in sorted((WIDER / "results").iterdir()):
        answers = np.concatenate([np.load(f)["logits"] for f in sorted(folder.glob("*.npz"))]).argmax(-1)[:, 0]
        shares.append(100 * (answers != answers[:, :1]).any(1).mean())
        print(f"{folder.name}: answer changes for {shares[-1]:.1f}% of {len(answers)} questions")
    print(f"average {np.mean(shares):.1f}%")


if __name__ == "__main__":
    changed_answers()
    orders()
    wider, versus = wider_test()
    results(first_test(), wider)
    winner(versus)
