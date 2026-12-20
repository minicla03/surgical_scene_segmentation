"""Schematic figure: how INSID3 (binary, one concept per query) is turned into a multi-class segmenter.

Output: docs/reports/insid3/figures/multiclass_composition.{png,pdf,svg}
Run: tesi_venv/bin/python scripts/insid3/plot_multiclass_composition.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_n_protocols import CLS, GRAY_BG, GRAY_EDGE, MUTED, OUT, TEXT, shape  # noqa: E402

DARK = "#2C2C2A"
PURPLE_BG, PURPLE_EDGE, PURPLE_TXT = "#EEEDFE", "#534AB7", "#3C3489"
TEAL_BG, TEAL_EDGE, TEAL_TXT = "#E1F5EE", "#0F6E56", "#085041"


def frame(ax, x, y, s, bg=GRAY_BG, ec=GRAY_EDGE):
    ax.add_patch(FancyBboxPatch((x, y), 200 * s, 130 * s, boxstyle=f"round,pad=0,rounding_size={8 * s}",
                                fc=bg, ec=ec, lw=1.2))


def colored(ax, x, y, s, keys):
    frame(ax, x, y, s)
    for k in keys:
        ax.add_patch(shape(k, x, y, s)(fc=CLS[k][1], ec=CLS[k][2], lw=1.5, alpha=0.92))


def binary(ax, x, y, s, k):
    frame(ax, x, y, s, bg=DARK, ec=DARK)
    ax.add_patch(shape(k, x, y, s)(fc="white", ec="white", lw=1))


def box(ax, x, y, w, h, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=12", fc=fc, ec=ec, lw=1.4))


def arrow(ax, p, q, color="#5F5E5A", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, lw=1.6, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4))


def main():
    fig = plt.figure(figsize=(16, 8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1600)
    ax.set_ylim(800, 0)
    ax.axis("off")

    order = ["L", "G", "T"]
    rows = [180, 360, 540]                     # top of the per-class thumbnails
    s = 0.9                                    # 180 x 117
    cy = [r + 58.5 for r in rows]

    # 1. Reference frame with its full ground truth
    ax.text(150, 300, "Reference frame", fontsize=17, weight="bold", color=TEXT, ha="center")
    ax.text(150, 328, "full ground truth", fontsize=14, color=MUTED, ha="center")
    colored(ax, 40, 345, 1.1, order)
    for c in cy:
        arrow(ax, (262, 416), (336, c))

    # 2. One binary mask per class
    ax.text(430, 150, "Binary mask per class", fontsize=16, weight="bold", color=TEXT, ha="center")
    for k, r, c in zip(order, rows, cy):
        binary(ax, 340, r, s, k)
        ax.text(430, r + 117 + 20, f"{CLS[k][0]} vs rest", fontsize=13, color=MUTED, ha="center", va="center")
        arrow(ax, (522, c), (598, c))

    # 3. Target frame shared by all queries + INSID3 run once per class
    ax.text(680, 28, "Target frame", fontsize=15, weight="bold", color=TEXT, ha="center")
    frame(ax, 600, 44, 0.8)
    ax.text(680, 96, "features and\nclustering once", fontsize=12, color=MUTED, ha="center", va="center",
            linespacing=1.4)
    tops = [cy[0] - 35, cy[1] - 35, cy[2] - 35]
    ax.plot([680, 680], [148, tops[2]], color=GRAY_EDGE, lw=1.6, ls=(0, (4, 4)), zorder=0)
    for i, (k, t) in enumerate(zip(order, tops)):
        box(ax, 600, t, 160, 70, PURPLE_BG, PURPLE_EDGE)
        ax.text(680, t + 26, "INSID3", fontsize=17, weight="bold", color=PURPLE_TXT, ha="center", va="center")
        ax.text(680, t + 50, f"query: {CLS[k][0].lower()}", fontsize=12, color=PURPLE_EDGE, ha="center",
                va="center")
        arrow(ax, (762, cy[i]), (836, cy[i]))

    # 4. Binary predictions with their cluster score
    ax.text(930, 150, "Binary predictions", fontsize=16, weight="bold", color=TEXT, ha="center")
    pred = {"L": ["L"], "G": ["G"], "T": ["T"]}
    for k, r in zip(order, rows):
        frame(ax, 840, r, s)
        for kk in pred[k]:
            ax.add_patch(shape(kk, 840, r, s)(fc=CLS[kk][1], ec=CLS[kk][2], lw=1.5, alpha=0.92))
        ax.text(930, r + 117 + 20, "+ cluster score", fontsize=13, color=MUTED, ha="center", va="center")
    ax.text(930, 712, "paper metric: binary IoU", fontsize=13, color=TEAL_EDGE, ha="center", va="center")

    # 5. Composition (our post-processing)
    box(ax, 1090, 220, 220, 380, TEAL_BG, TEAL_EDGE)
    ax.text(1200, 258, "Composition", fontsize=18, weight="bold", color=TEAL_TXT, ha="center", va="center")
    ax.text(1200, 290, "our post-processing\napplied per pixel", fontsize=12, color=TEAL_EDGE, ha="center", va="center")
    rules = [("1 class claims it", "→ that class"),
             ("2+ classes claim it", "→ highest score"),
             ("no class claims it", "→ background")]
    for i, (a, b) in enumerate(rules):
        y = 360 + i * 80
        ax.text(1200, y, a, fontsize=14, color=TEAL_TXT, ha="center", va="center")
        ax.text(1200, y + 26, b, fontsize=14, weight="bold", color=TEAL_TXT, ha="center", va="center")
    for c in cy:
        arrow(ax, (1024, c), (1086, max(min(c, 590), 230)))

    # 6. Multi-class map
    ax.text(1470, 300, "Multi-class map", fontsize=17, weight="bold", color=TEXT, ha="center")
    colored(ax, 1360, 345, 1.1, order)
    arrow(ax, (1312, 416), (1356, 416))
    ax.text(1470, 520, "benchmark metrics:\nDice, IoU per class", fontsize=13, color=TEAL_EDGE, ha="center",
            va="center", linespacing=1.4)

    ax.text(800, 765, "INSID3 is run unchanged, once per class  ·  the background is never queried  ·  "
            "the same scheme feeds the linear probe", fontsize=14, color=MUTED, ha="center", va="center")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"multiclass_composition.{ext}", dpi=200 if ext == "png" else None, facecolor="white")
    print("written", OUT)


if __name__ == "__main__":
    main()
