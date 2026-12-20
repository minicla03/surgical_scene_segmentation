"""Schematic figure: per-class vs frame-budget reference protocols (N = 2).

Output: docs/reports/insid3/figures/n_protocols.{png,pdf,svg}
Run: tesi_venv/bin/python scripts/insid3/plot_n_protocols.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path as MPath

OUT = Path(__file__).resolve().parents[2] / "docs/reports/insid3/figures"

CLS = {
    "L": ("Liver", "#D85A30", "#993C1D"),
    "G": ("Gallbladder", "#1D9E75", "#0F6E56"),
    "T": ("Tool", "#7F77DD", "#534AB7"),
}
GRAY_BG, GRAY_EDGE, TEXT, MUTED, RED = "#EDEBE6", "#B4B2A9", "#2C2C2A", "#5F5E5A", "#A32D2D"
FONT = "DejaVu Sans"


def shape(key, x, y, s):
    """Patch geometry of a class blob in a 200x130 thumbnail placed at (x, y), scale s."""
    P = lambda px, py: (x + px * s, y + py * s)
    if key == "L":
        verts = [P(12, 22), P(70, 4), P(112, 30), P(124, 72), P(70, 86), P(22, 92), P(12, 60), P(12, 22)]
        codes = [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3,
                 MPath.CURVE3, MPath.CLOSEPOLY]
        return lambda **kw: PathPatch(MPath(verts, codes), **kw)
    if key == "G":
        return lambda **kw: Ellipse(P(128, 96), 46 * s, 28 * s, **kw)
    return lambda **kw: Polygon([P(150, 126), P(166, 126), P(196, 46), P(182, 40)], closed=True, **kw)


def thumb(ax, x, y, s, present, used, label=None):
    ax.add_patch(FancyBboxPatch((x, y), 200 * s, 130 * s, boxstyle=f"round,pad=0,rounding_size={8 * s}",
                                fc=GRAY_BG, ec=GRAY_EDGE, lw=1.2))
    for k in present:
        make = shape(k, x, y, s)
        if k in used:
            ax.add_patch(make(fc=CLS[k][1], ec=CLS[k][2], lw=1.5, alpha=0.9))
        else:
            ax.add_patch(make(fc="none", ec="#888780", lw=1.2, ls=(0, (3, 3))))
    if label:
        ax.text(x + 100 * s, y + 130 * s + 20, label, ha="center", va="center", fontsize=13, color=MUTED)


def dot(ax, x, y, k, r=9):
    ax.add_patch(Ellipse((x, y), 2 * r, 2 * r, fc=CLS[k][1], ec=CLS[k][2], lw=1))


def panel(ax, x0, w, title, sub):
    ax.add_patch(FancyBboxPatch((x0, 20), w, 690, boxstyle="round,pad=0,rounding_size=16",
                                fc="white", ec=GRAY_EDGE, lw=1.2))
    ax.text(x0 + 30, 62, title, fontsize=24, weight="bold", color=TEXT, va="center")
    ax.text(x0 + 30, 98, sub, fontsize=16, color=MUTED, va="center")


def main():
    fig = plt.figure(figsize=(16, 8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1600)
    ax.set_ylim(800, 0)
    ax.axis("off")
    plt.rcParams["font.family"] = FONT

    # Left: per-class. Frames: A = video 3 {L,T}, B = video 1 {L,G}, C = video 6 {L,G,T}, D = video 4 {T}
    panel(ax, 20, 760, "Per-class protocol", "N = 2 references for each class (paper protocol)")
    rows = [("L", [({"L", "T"}, "Video 3"), ({"L", "G"}, "Video 1")]),
            ("G", [({"L", "G"}, "Video 1"), ({"L", "G", "T"}, "Video 6")]),
            ("T", [({"L", "T"}, "Video 3"), ({"T"}, "Video 4")])]
    s = 0.85
    for i, (k, frames) in enumerate(rows):
        y = 130 + i * 160
        dot(ax, 62, y + 55, k)
        ax.text(80, y + 55, CLS[k][0], fontsize=17, color=TEXT, va="center")
        for j, (present, lab) in enumerate(frames):
            thumb(ax, 260 + j * 220, y, s, present, {k}, lab)
    ax.text(400, 625, "6 class masks from 4 frames", fontsize=17, weight="bold", color=TEXT, ha="center")
    ax.text(400, 668, "a frame can serve several classes\nup to N × C annotated frames (C = classes)",
            fontsize=14, color=MUTED, ha="center", va="center", linespacing=1.5)

    # Right: frame-budget. Frames: video 2 {L,T}, video 5 {L,T}
    panel(ax, 820, 760, "Frame-budget protocol", "N = 2 annotated frames in total")
    s2 = 1.45
    for j, lab in enumerate(["Video 2", "Video 5"]):
        thumb(ax, 875 + j * 355, 140, s2, {"L", "T"}, {"L", "T"}, lab)
    tally = [("L", "2 references", TEXT), ("T", "2 references", TEXT), ("G", "N/A (not in the frames)", RED)]
    for i, (k, txt, col) in enumerate(tally):
        y = 420 + i * 46
        dot(ax, 905, y, k)
        ax.text(925, y, CLS[k][0], fontsize=17, color=TEXT, va="center")
        ax.text(1090, y, txt, fontsize=17, color=col, va="center")
    ax.text(1200, 625, "Exactly N annotated frames", fontsize=17, weight="bold", color=TEXT, ha="center")
    ax.text(1200, 668, "each frame gives every class it contains\ncomparable to a model trained on N frames",
            fontsize=14, color=MUTED, ha="center", va="center", linespacing=1.5)

    # Shared rules + legend
    ax.text(800, 748, "Both: references drawn from the train videos, one frame per video, nested in N "
            "(N = 1, 2, 4, 8, 16), R = 5 draws", fontsize=14, color=MUTED, ha="center", va="center")
    lx = 470
    ax.add_patch(Ellipse((lx, 780), 18, 18, fc="#B4B2A9", ec="#5F5E5A", lw=1))
    ax.text(lx + 16, 780, "mask given to INSID3", fontsize=13, color=MUTED, va="center")
    ax.add_patch(Ellipse((lx + 250, 780), 18, 18, fc="none", ec="#888780", lw=1.2, ls=(0, (3, 3))))
    ax.text(lx + 266, 780, "class present in the frame, mask not used", fontsize=13, color=MUTED, va="center")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"n_protocols.{ext}", dpi=200 if ext == "png" else None, facecolor="white")
    print("written", OUT)


if __name__ == "__main__":
    main()
