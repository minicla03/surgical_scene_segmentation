"""INSID3 (CRF) minus linear probe at every N and protocol, with 95% intervals (test, DINOv3-L).

Reads saved evaluations only. Writes insid3_vs_probe.{md,csv} (texts in Italian):
    python scripts/insid3/reports/insid3_vs_probe.py [--out DIR]
Same bootstrap over the test videos as the pre-registered analysis (src/insid3/analysis.py), but a class without
references counts 0 in the frame budget, and Dice is the per-image mean. Check: ``miou_cov`` (covered classes only)
must equal ``paper_miou`` of the analysis, intervals included.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.analysis import B_DEFAULT, SEED, bootstrap_weights, load_split  # noqa: E402
from src.insid3.protocols import Cell  # noqa: E402
from src.insid3.results import Run, StudyDataset, find_runs, study_datasets  # noqa: E402
from src.insid3.tables import NS, html_table, per_image_dice  # noqa: E402

METHODS = ("insid3_crf", "probe")
METRICS = ("miou", "nosi", "dice", "miou_cov")      # nosi: without the left-out class of the dataset
PROTOCOLS = {"per_class": "Per classe (N immagini per ogni classe)", "frame_budget": "A budget (N frame in totale)"}


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def split_values(info: StudyDataset, runs: list[Run], rng: np.random.Generator) -> dict[tuple, np.ndarray]:
    """{(metric, protocol, N, method): (1 + B,)}, mean over the draws; entry 0 = estimate, then the replicates."""
    data, _ = load_split(runs)
    video = {v: i for i, v in enumerate(data.videos)}
    w = np.vstack([np.ones(len(video)), bootstrap_weights(rng, len(video), B_DEFAULT)])
    groups = {f: video[g] for r in runs for f, g in zip(r.table("frames").frame_id, r.table("frames").group)}
    images = per_image_dice(pd.concat([r.table("image_counts", METHODS) for r in runs], ignore_index=True))
    images = images.groupby(["cell", "method", "frame_id"], observed=True).d.mean().reset_index()
    images = dict(list(images.groupby(["cell", "method"], observed=True)))
    per_class = [i for i, c in enumerate(data.cells) if Cell.parse(c).protocol == "per_class"]
    present = (w @ (data.paper[per_class][..., [0, 2]].sum(axis=(0, 1, 4)) > 0)) > 0      # class in the drawn videos
    others = np.array([n != info.leave_out for n in data.class_names])
    out: dict[tuple, list] = {}
    for i, key in enumerate(data.cells):
        cell, queried = Cell.parse(key), data.queried[i]
        for m in METHODS:
            counts = np.einsum("bv,vkt->bkt", w, data.paper[i, data.methods.index(m)])
            iou = _ratio(counts[..., 0], counts.sum(axis=-1))
            full = np.where(present, np.where(queried, iou, 0.0), np.nan)
            rows = images[(key, m)]
            dice = np.zeros((len(video), 2))
            np.add.at(dice, rows.frame_id.map(groups), np.stack([rows.d, np.ones(len(rows))], 1))
            dice = w @ dice
            values = (np.nanmean(full, 1), np.nanmean(full[:, others], 1), dice[:, 0] / dice[:, 1],
                      np.nanmean(np.where(queried & present, iou, np.nan), 1))
            for metric, v in zip(METRICS, values):
                out.setdefault((metric, cell.protocol, cell.n, m), []).append(v)
    return {k: np.nanmean(v, axis=0) for k, v in out.items()}


def differences(info: StudyDataset) -> list[dict]:
    rng = np.random.default_rng(SEED)
    runs = find_runs(paths.RUNS, info.name)
    parts = [split_values(info, [r for r in runs if r.split == s], rng) for s in info.splits]
    values = {k: np.nanmean([p[k] for p in parts], axis=0) for k in parts[0]}
    rows = []
    for metric in METRICS:
        for protocol in PROTOCOLS:
            for n in NS:
                a, b = (values[(metric, protocol, n, m)] for m in METHODS)
                lo, hi = np.nanpercentile((a - b)[1:], [2.5, 97.5])      # analysis.ci rounds differently (1e-16)
                rows.append({"dataset": info.name, "metric": metric, "protocol": protocol, "N": n, METHODS[0]: a[0],
                             METHODS[1]: b[0], "difference": a[0] - b[0], "ci_low": lo, "ci_high": hi,
                             "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return rows


def check_against_analysis(table: pd.DataFrame, path: Path) -> None:
    official = pd.read_csv(path)
    both = official[official.metric == "paper_miou"].merge(table[table.metric == "miou_cov"], on=["dataset", "protocol", "N"])
    gap = max((both[f"{c}_x"] - both[f"{c}_y"]).abs().max() for c in (*METHODS, "ci_low", "ci_high"))
    expected = int((table.metric == "miou_cov").sum())
    print(f"rows compared {len(both)}, largest gap from {path}: {gap}")
    if len(both) != expected or not gap < 1e-6:
        raise SystemExit(f"not the pre-registered analysis: {len(both)} of {expected} rows, gap {gap}")


def text(study: dict[str, StudyDataset], table: pd.DataFrame) -> str:
    table = table.set_index(["dataset", "metric", "protocol", "N"])
    out = ["# INSID3 e probe lineare a confronto (test)\n",
           "INSID3 con CRF e probe lineare, stesse feature (DINOv3-L) e stessi riferimenti. Media su 5 estrazioni (CholecSeg8k: × 4 fold). "
           "Δ = INSID3 − probe: positivo se INSID3 è migliore. **\\*** = l'intervallo di confidenza al 95% di Δ (bootstrap sui "
           "video di test) esclude lo zero. DSAD: tra parentesi la mIoU senza small intestine. A budget le classi senza "
           "riferimenti valgono 0. Intervalli completi in insid3_vs_probe.csv.\n"]

    def cells(*key) -> list[str]:
        """INSID3, probe, difference; the better of the two in bold."""
        r = table.loc[key]
        v = [f"{r.insid3_crf:.3f}", f"{r.probe:.3f}", f"{r.difference:+.3f}{'*' if r.ci_excludes_0 else ''}"]
        best = 0 if r.insid3_crf > r.probe else 1
        v[best] = f"<b>{v[best]}</b>"
        return v

    for d, info in study.items():
        out.append(f"## {info.title}\n")
        for protocol, title in PROTOCOLS.items():
            rows = []
            for n in NS:
                miou = cells(d, "miou", protocol, n)
                if info.leave_out:
                    miou = [f"{x} ({y})" for x, y in zip(miou, cells(d, "nosi", protocol, n))]
                rows.append((n, miou + cells(d, "dice", protocol, n)))
            groups = [("mIoU (senza SI)" if info.leave_out else "mIoU", 3), ("Dice", 3)]
            out += [f"### {title}\n", *html_table("N", groups, ["INSID3", "Probe", "Δ"] * 2, rows)]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.REPORTS)
    ap.add_argument("--analysis", type=Path, default=paths.ANALYSIS / "test+n5" / "insid3_vs_probe.csv",
                    help="table of the pre-registered analysis to check against")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", RuntimeWarning)         # empty means of classes absent from a replicate
    study = study_datasets()
    table = pd.DataFrame([row for info in study.values() for row in differences(info)])
    check_against_analysis(table, args.analysis)
    table.to_csv(args.out / "insid3_vs_probe.csv", index=False)
    (args.out / "insid3_vs_probe.md").write_text(text(study, table))
    print(table[table.metric != "miou_cov"].round(4).to_string())


if __name__ == "__main__":
    main()
