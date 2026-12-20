"""INSID3 (1/5/16-shot) vs the supervised baselines, INSID3 for every N, curves vs N (test, DINOv3-L with CRF).

Reads saved evaluations only. Writes tabelle.md, confronto_<dataset>.png, insid3_tutti_n_<protocol>.png and
insid3_vs_n.png:  python scripts/insid3/reports/main_tables.py [--out DIR]
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.results import StudyDataset, find_baselines, find_runs, study_datasets  # noqa: E402
from src.insid3.tables import NS, SHOWN, Scores, load_scores  # noqa: E402

METHOD = "insid3_crf"
FIELD = {"miou": "miou_covered", "dice": "dice_covered"}      # the evaluation's own metrics
METRICS = {"miou": "mIoU", "dice": "Dice"}


def load_baselines(info: StudyDataset) -> dict[str, dict[str, tuple[float, float]]]:
    """{folder: {metric: (mean, SD over folds or seeds)}}."""
    out = {}
    for model in info.baselines:
        metas = [b.meta for b in find_baselines(paths.BASELINES, info.name, model)]
        if len(metas) != info.baseline_units["n"]:
            raise SystemExit(f"{info.name}/{model}: {len(metas)} evaluations, expected {info.baseline_units['n']}")
        values = {"miou": [m["paper_miou"] for m in metas], "dice": [m["metrics"]["dice"] for m in metas]}
        out[model] = {k: (st.mean(v), st.stdev(v)) for k, v in values.items()}
    return out


def fmt(v: tuple[float, float]) -> str:
    return f"{v[0]:.3f} ± {v[1]:.3f}"


INK, MUTED, RULE, HEAD, BLUE_BG = "#1f1f1e", "#555552", "#d9d9d6", "#f3f4f6", "#edf1fb"
plt.rcParams["font.family"] = "DejaVu Sans"


def table(path, title, groups, header, rows, widths, notes):
    """PNG table. rows = (cells, background, indices of the bold cells); groups = (first column, last column, text)."""
    width, rh = sum(widths), 0.5
    head_h = 0.95 if groups else 0.55
    height = 0.6 + head_h + rh * len(rows) + 0.15 + 0.27 * len(notes)
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    right = [sum(widths[:i + 1]) - 0.15 for i in range(len(widths))]
    ax.text(0.15, 0.33, title, fontsize=13, weight="bold", color=INK, va="center")
    y = 0.6
    ax.add_patch(plt.Rectangle((0, y), width, head_h, color=HEAD, lw=0))
    for a, b, text in groups:
        x0, x1 = right[a - 1] + 0.3, right[b]
        ax.text((x0 + x1) / 2, y + 0.24, text, ha="center", va="center", fontsize=11, weight="bold", color=INK)
        ax.plot([x0, x1], [y + 0.46] * 2, color="#b5b5b1", lw=1)

    def line(cells, yc, bold):
        for i, c in enumerate(cells):
            left = i == 0
            ax.text(0.15 if left else right[i], yc, c, ha="left" if left else "right", va="center", fontsize=11,
                    weight="bold" if i in bold else "normal", color=INK)

    line(header, y + head_h - 0.26, range(len(header)))
    y += head_h
    for cells, bg, bold in rows:
        if bg:
            ax.add_patch(plt.Rectangle((0, y), width, rh, color=bg, lw=0))
        ax.plot([0, width], [y, y], color=RULE, lw=0.8)
        line(cells, y + rh / 2, bold)
        y += rh
    ax.plot([0, width], [y, y], color=RULE, lw=0.8)
    for i, t in enumerate(notes):
        ax.text(0.15, y + 0.25 + 0.27 * i, t, fontsize=8.5, color=MUTED, va="center")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def md(header, rows) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
                     + ["| " + " | ".join(c) + " |" for c, _, _ in rows])


def comparison_table(info: StudyDataset, scores: Scores, base: dict, out: Path) -> str:
    """Baselines and INSID3 at the shown N."""
    entries = [(label, "supervised", base[m], None) for m, label in info.baselines.items()]
    entries += [(f"INSID3 {n}-shot", "training-free",
                 {m: scores.mean_sd(("per_class", n, METHOD), f) for m, f in FIELD.items()}, BLUE_BG) for n in SHOWN]
    best = {m: max(e[2][m][0] for e in entries) for m in METRICS}
    rows = [([label, kind, *(fmt(v[m]) for m in METRICS)], bg, [2 + i for i, m in enumerate(METRICS) if v[m][0] == best[m]])
            for label, kind, v, bg in entries]
    header = ["Model", "Type", *METRICS.values()]
    folds = f" × {len(info.splits)} folds" if len(info.splits) > 1 else ""
    units = "{n} {name}".format(**info.baseline_units)
    notes = [f"Test set. Mean ± SD: baselines over {units}, INSID3 over 5 reference draws{folds}.",
             "INSID3: DINOv3-L with CRF, N reference images per class.",
             "mIoU: INSID3 paper protocol, background excluded. Dice: per-image mean, background included."]
    title = f"{info.title}: INSID3 vs supervised baselines"
    table(out / f"confronto_{info.name}.png", title, [], header, rows, [2.6, 1.8, 1.9, 1.9], notes)
    return "\n".join([f"## {title}\n", md(header, rows), "\n" + " ".join(notes) + "\n"])


def all_n_table(study: dict[str, StudyDataset], insid3: dict[str, Scores], protocol: str, out: Path) -> str:
    """INSID3 at every N, one group of columns per dataset. In the frame budget the metrics cover only the classes
    present in the references: their number is shown."""
    budget = protocol == "frame_budget"
    cols = [*METRICS.values()] + ["Classes"] * budget
    header = ["N"] + cols * len(study)
    groups = [(1 + len(cols) * i, len(cols) * (i + 1), info.title) for i, info in enumerate(study.values())]
    rows = []
    for n in NS:
        cells, bold = [str(n)], []
        for i, d in enumerate(study):
            for j, f in enumerate(FIELD.values()):
                value = insid3[d].mean_sd((protocol, n, METHOD), f)
                cells.append(fmt(value))
                if not budget and value[0] == max(insid3[d].mean((protocol, k, METHOD), f) for k in NS):
                    bold.append(1 + len(cols) * i + j)
            if budget:
                cells.append(insid3[d].covered((protocol, n, METHOD)))
        rows.append((cells, BLUE_BG if n in SHOWN else None, bold))
    if budget:
        title = "N annotated frames in total"
        notes = ["N = annotated frames in total, shared by all classes. INSID3 with DINOv3-L and CRF, test set.",
                 "Classes = mean number of evaluated classes / total. Metrics count only the classes present in the "
                 "references: not comparable across N or with the baselines."]
    else:
        title = "N references per class"
        notes = ["N = reference images for each class. INSID3 with DINOv3-L and CRF, test set. Bold = column maximum."]
    notes.append("Mean ± SD over 5 reference draws (CholecSeg8k: × 4 folds).")
    table(out / f"insid3_tutti_n_{protocol}.png", f"INSID3: {title}", groups, header, rows,
          [0.7] + ([1.6, 1.6] + [0.95] * budget) * len(study), notes)
    return "\n".join([f"## INSID3: {title}\n",
                      md(["N"] + [f"{i.title} {c}" for i in study.values() for c in cols], rows),
                      "\n" + " ".join(notes) + "\n"])


def plot_curves(study: dict[str, StudyDataset], insid3: dict[str, Scores], base: dict, out: Path) -> None:
    """Metrics vs N (per_class), baselines as reference lines."""
    BLUE, GREY = "#2a78d6", "#6f6e69"
    STYLE = {"U-Net": (0, (1, 1.6)), "U-Mamba": (0, (4, 2)), "Mask2Former": "-"}
    fig, axes = plt.subplots(2, len(study), figsize=(15, 8), sharex=True, sharey=True)
    for col, (d, info) in enumerate(study.items()):
        for row, (m, mname) in enumerate(METRICS.items()):
            ax = axes[row, col]
            y = [insid3[d].mean(("per_class", n, METHOD), FIELD[m]) for n in NS]
            e = [insid3[d].sd(("per_class", n, METHOD), FIELD[m]) for n in NS]
            labels = []
            for model, label in info.baselines.items():
                v = base[d][model][m][0]
                ax.axhline(v, color=GREY, lw=1.2, ls=STYLE[label.split()[0]], zorder=1)
                labels.append([v, f"{label.split()[0]} {v:.3f}"])
            labels.sort()
            pos = [l[0] for l in labels]
            for i in range(1, len(pos)):   # spaced labels
                pos[i] = max(pos[i], pos[i - 1] + 0.05)
            shift = (sum(pos) - sum(l[0] for l in labels)) / max(len(pos), 1)
            for p, (_, t) in zip(pos, labels):
                ax.annotate(t, (1.02, p - shift), xycoords=("axes fraction", "data"), fontsize=9, color=MUTED, va="center")
            ax.fill_between(NS, [a - b for a, b in zip(y, e)], [a + b for a, b in zip(y, e)], color=BLUE, alpha=0.15, lw=0)
            ax.plot(NS, y, "o-", color=BLUE, lw=2, ms=7, mec="white", mew=1.5, zorder=3)
            for n, v in zip(NS, y):
                if n in SHOWN:
                    ax.annotate(f"{v:.3f}", (n, v), xytext=(0, -17), textcoords="offset points",
                                ha="center", fontsize=9.5, weight="bold", color=INK, zorder=4,
                                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
            ax.set_xscale("log", base=2)
            ax.set_xticks(NS, [str(n) for n in NS])
            ax.minorticks_off()
            ax.set_xlim(0.85, 19)
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
            ax.grid(axis="y", color="#e8e8e5", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#b5b5b1")
            ax.tick_params(colors=MUTED, length=0, labelsize=10)
            if row == 0:
                ax.set_title(info.title, fontsize=12, weight="bold", color=INK, loc="left")
            else:
                ax.set_xlabel("N (reference images per class, log scale)", fontsize=10, color=MUTED)
            if col == 0:
                ax.set_ylabel(mname, fontsize=11, color=INK)
    fig.suptitle("INSID3 performance as N grows, test set", x=0.045, y=0.975, ha="left", fontsize=14, weight="bold", color=INK)
    fig.text(0.045, 0.925, "Blue: INSID3 (DINOv3-L, CRF), mean and ±1 SD band over reference draws (CholecSeg8k: draws × folds). Grey lines: supervised baselines.",
             fontsize=10, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.895, top=0.86, bottom=0.08, wspace=0.52, hspace=0.12)
    fig.savefig(out / "insid3_vs_n.png", dpi=200, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.REPORTS)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    study = study_datasets()
    insid3 = {d: load_scores(find_runs(paths.RUNS, d), [METHOD]) for d in study}
    base = {d: load_baselines(info) for d, info in study.items()}
    text = [comparison_table(info, insid3[d], base[d], out) for d, info in study.items()]
    text += [all_n_table(study, insid3, p, out) for p in ("per_class", "frame_budget")]
    plot_curves(study, insid3, base, out)
    (out / "tabelle.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
