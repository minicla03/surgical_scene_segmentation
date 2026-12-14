"""INSID3 vs the supervised baselines on the test split: metric tables, W&B summary run and report.

Same test frames, metric grid (native for CholecSeg8k, preprocessing size for DSAD / SAR-RARP50),
excluded classes and metric definitions for every model:

- INSID3 / probe: ``eval/results.json`` of the test run dirs (n5 runs included), mean over draws
  within a run dir, then over run dirs (CholecSeg8k folds); the spread is the std over the units
  (draw x fold);
- baselines (winners on validation, per-image Dice): ``meta.json`` of
  ``surgical_scene_segmentation/scripts/eval_test_counts.py``, mean and std over folds / seeds.

The paper mIoU is the INSID3 protocol (per queried class, sum TP / sum TP+FP+FN over the frames
containing the class; mean over the foreground classes; background never queried). The benchmark
metrics (``dice``, ``dice_classwise``, ``dice_acc``, ``iou*``) come from the same ``MetricManager``,
on the background plus the queried classes: in the ``per_class`` protocol every foreground class is
queried, so they match the supervised evaluation.

  python scripts/insid3/supervised_comparison.py --out /work/tesi_cmininno/insid3/comparison/test \
      --confusion /work/tesi_cmininno/insid3/confusion/test [--wandb] [--report]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/work/tesi_cmininno/insid3/runs")
BASELINES = Path("/work/tesi_cmininno/insid3/baselines")
DATASETS = {
    "cholec_seg8k": "cholec_seg8k_fold*_test*",
    "dsad": "dsad_official_test*",
    "sarrarp50": "sarrarp50_official_test*",
}
METRICS = ["paper_miou", "dice", "dice_classwise", "dice_acc", "iou", "iou_classwise", "iou_acc"]
CELL = re.compile(r"^(?P<protocol>[a-z_]+)/d(?P<draw>\d+)/n(?P<n>\d+)$")
WANDB = {"entity": "mininnoclaudio-unimore", "project": "surgical_scene_segmentation",
         "id": "insid3-vs-supervised-test"}


def _num(v):
    return float("nan") if v is None else float(v)


def insid3_rows(dataset: str):
    """One row per (run dir, protocol, N, method, draw): metrics, paper IoU per class, Dice per class."""
    rows = []
    for results in sorted(glob.glob(str(RUNS / DATASETS[dataset] / "*" / "eval" / "results.json"))):
        unit = Path(results).parents[2].name.replace("_n5", "")   # n5 runs merge with their main run dir
        for cell, by_method in json.loads(Path(results).read_text()).items():
            m = CELL.match(cell)
            if not m:
                continue
            for method, r in by_method.items():
                row = {"dataset": dataset, "family": "INSID3", "model": method, "protocol": m["protocol"],
                       "N": int(m["n"]), "unit": unit, "draw": int(m["draw"]),
                       "paper_miou": _num(r["paper"]["miou"])}
                row.update({k: _num(r["metrics"].get(k)) for k in METRICS[1:]})
                row.update({f"paper_iou/{c}": _num(v) for c, v in r["paper"]["iou"].items()})
                row.update({f"dice/{k[len('dice_class_'):]}": _num(v) for k, v in r["per_class"].items()
                            if k.startswith("dice_class_")})
                rows.append(row)
    return rows


def baseline_rows(dataset: str):
    rows = []
    for meta in sorted((BASELINES / dataset).glob("*/*/meta.json")):
        b = json.loads(meta.read_text())
        row = {"dataset": dataset, "family": "supervised", "model": meta.parents[1].name, "protocol": "-",
               "N": -1, "unit": meta.parent.name, "draw": 0, "paper_miou": _num(b["paper_miou"]),
               "lr": b.get("lr"), "wandb_run_id": b.get("wandb_run_id")}
        row.update({k: _num(b["metrics"].get(k)) for k in METRICS[1:]})
        row.update({f"paper_iou/{c}": _num(v) for c, v in b["paper_iou"].items()})
        row.update({f"dice/{k[len('dice_class_'):]}": _num(v) for k, v in b["per_class"].items()
                    if k.startswith("dice_class_")})
        rows.append(row)
    return rows


def _key(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def summarise(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean over draws within a unit, then mean / std over units (folds or seeds); per-class means."""
    keys = ["dataset", "family", "model", "protocol", "N"]
    value_cols = [c for c in raw.columns if c in METRICS or "/" in c]
    per_unit = raw.groupby(keys + ["unit"], dropna=False)[value_cols].mean().reset_index()
    spread = raw.groupby(keys, dropna=False)[METRICS].std(ddof=1).add_suffix("_std")
    main = per_unit.groupby(keys, dropna=False)[METRICS].mean()
    counts = raw.groupby(keys, dropna=False).agg(units=("unit", "nunique"), evaluations=("draw", "size"))
    main = main.join(spread).join(counts).reset_index()
    per_class = per_unit.groupby(keys, dropna=False)[[c for c in value_cols if "/" in c]].mean()
    long = per_class.reset_index().melt(id_vars=keys, var_name="metric_class", value_name="value").dropna()
    long[["metric", "class"]] = long["metric_class"].str.split("/", n=1, expand=True)
    long["class"] = long["class"].map(_key)
    long = long.groupby(keys + ["metric", "class"], dropna=False)["value"].mean().reset_index()
    return main, long


def markdown(main: pd.DataFrame, methods: list[str], ns: list[int]) -> str:
    out = []
    for dataset, d in main.groupby("dataset"):
        out.append(f"\n### {dataset} (test)\n")
        out.append("| model | N | paper mIoU | Dice (per image) | Dice classwise | Dice acc | folds/seeds |")
        out.append("|---|---:|---:|---:|---:|---:|---:|")
        sel = d[(d.family == "supervised") | ((d.protocol == "per_class") & d.model.isin(methods) & d.N.isin(ns))]
        for _, r in sel.sort_values(["family", "model", "N"]).iterrows():
            n = "-" if r.N < 0 else int(r.N)
            out.append(f"| {r.model} | {n} | {r.paper_miou:.3f} ± {_nz(r.paper_miou_std):.3f} | "
                       f"{r.dice:.3f} | {r.dice_classwise:.3f} | {r.dice_acc:.3f} | {int(r.units)} |")
    return "\n".join(out)


def _nz(v):
    return 0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else v


LABELS = {"insid3_crf": "INSID3 (CRF)", "insid3_bilinear": "INSID3 (bilinear)", "probe": "linear probe"}
CURVE_METRICS = {"paper_miou": "paper mIoU", "dice": "Dice (per image)"}


def plot_curves(main: pd.DataFrame, out: Path, methods: list[str]) -> list[Path]:
    """Per dataset: metric vs N (per_class protocol) for INSID3 / probe, baselines as horizontal lines.
    Bands = +-1 std over the evaluations (draw x fold for INSID3, fold / seed for the baselines)."""
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    paths = []
    colours = {"insid3_crf": "tab:orange", "insid3_bilinear": "tab:blue", "probe": "tab:green"}
    base_styles = ["--", ":", "-."]
    for dataset, d in main.groupby("dataset"):
        fig, axes = plt.subplots(1, len(CURVE_METRICS), figsize=(5.2 * len(CURVE_METRICS), 4.0))
        few = d[(d.protocol == "per_class") & d.model.isin(methods)]
        base = d[d.family == "supervised"].sort_values("model")
        ns = sorted(few.N.unique())
        for ax, (metric, title) in zip(axes, CURVE_METRICS.items()):
            for method in methods:
                c = few[few.model == method].sort_values("N")
                if c.empty:
                    continue
                y, e = c[metric].to_numpy(), c[f"{metric}_std"].fillna(0).to_numpy()
                ax.plot(c.N, y, "o-", color=colours.get(method), label=LABELS.get(method, method))
                ax.fill_between(c.N, y - e, y + e, color=colours.get(method), alpha=0.15)
            for (_, b), ls in zip(base.iterrows(), base_styles):
                y, e = b[metric], 0 if pd.isna(b[f"{metric}_std"]) else b[f"{metric}_std"]
                line = ax.axhline(y, color="black", ls=ls, lw=1.2, label=f"{b.model} (supervised)")
                ax.axhspan(y - e, y + e, color=line.get_color(), alpha=0.06)
            ax.set_xscale("log", base=2)
            ax.set_xticks(ns, [str(n) for n in ns])
            ax.minorticks_off()
            ax.set_xlabel("N (references per class)")
            ax.set_ylabel(title)
            ax.set_title(f"{dataset} test, {title}", fontsize=10)
            ax.grid(alpha=0.3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=len(labels), frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))   # legend below the panels: inside it hides the curves
        path = out / f"curve_{dataset}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def log_wandb(main, per_class, confusion: Path | None, curves: list[Path] = ()):
    import wandb  # noqa: PLC0415
    run = wandb.init(entity=WANDB["entity"], project=WANDB["project"], id=WANDB["id"], resume="allow",
                     name="INSID3 vs supervised (test)", job_type="comparison",
                     tags=["insid3", "comparison", "test"], config={"metrics": METRICS})
    payload = {"comparison/main": wandb.Table(dataframe=main.round(4)),
               "comparison/per_class": wandb.Table(dataframe=per_class.round(4))}
    for dataset, d in main.groupby("dataset"):
        payload[f"comparison/{dataset}"] = wandb.Table(dataframe=d.round(4))
    if confusion is not None:
        for png in sorted(confusion.glob("confusion_*.png")):
            dataset = next(ds for ds in DATASETS if png.stem.startswith(f"confusion_{ds}"))
            label = png.stem[len(f"confusion_{dataset}_"):]
            payload[f"confusion/{dataset}/{label}"] = wandb.Image(str(png))
    for png in curves:
        payload[f"curves/{png.stem[len('curve_'):]}"] = wandb.Image(str(png))
    run.log(payload)
    run.finish()
    return f"https://wandb.ai/{WANDB['entity']}/{WANDB['project']}/runs/{WANDB['id']}"


def make_report(out: Path, main: pd.DataFrame, text: str):
    import wandb_workspaces.reports.v2 as wr  # noqa: PLC0415
    datasets = sorted(main.dataset.unique())
    runset = wr.Runset(entity=WANDB["entity"], project=WANDB["project"], name="comparison",
                       query="INSID3 vs supervised (test)")
    blocks = [
        wr.MarkdownBlock(text=(
            "Test split, same frames, metric grid, excluded classes and metric code for every model. "
            "Supervised baselines: the winners on validation (mean per-image Dice, best checkpoint), "
            "re-inferred on test (`scripts/eval_test_counts.py`, metrics checked against the logged ones). "
            "INSID3 and the linear probe: `per_class` protocol (N references per class), 5 draws; "
            "CholecSeg8k = 4 folds, DSAD = 1 split (5 test surgeries: wide uncertainty), "
            "SAR-RARP50 = official split (10 test videos, 3,252 frames).\n\n"
            "**paper mIoU** = INSID3 protocol: per queried class, sum TP / sum (TP+FP+FN) over the frames "
            "containing the class, mean over the foreground classes (background never queried). "
            "**Dice (per image)** = benchmark `dice` (validation selection metric); classwise and acc as in "
            "the benchmark. Mean over draws, then over folds / seeds; ± = std over all evaluations (draw x fold for INSID3, fold / seed for the baselines).\n\n"
            "**DSAD caveat**: small intestine is in only 4 test frames and drives the DSAD paper mIoU. Without it, "
            "INSID3 5-shot is 0.249 against 0.428 for U-Mamba, 0.343 for U-Net and 0.535 for Mask2Former.\n\n"
            "**SAR-RARP50**: the paper mIoU is not the official challenge mIoU (native resolution, averaged per frame "
            "and per video), so the two must not be compared.")),
        wr.MarkdownBlock(text=text),
        wr.H2(text="Tables"),
        wr.PanelGrid(runsets=[runset], panels=[
            wr.WeavePanelSummaryTable(table_name=f"comparison/{ds}", layout=wr.Layout(x=0, y=8 * i, w=24, h=8))
            for i, ds in enumerate(datasets)] + [
            wr.WeavePanelSummaryTable(table_name="comparison/per_class",
                                      layout=wr.Layout(x=0, y=8 * len(datasets), w=24, h=10))]),
        wr.H2(text="INSID3 vs N (per_class protocol)"),
        wr.MarkdownBlock(text=("Paper mIoU and per-image Dice against N; supervised winners as horizontal "
                               "lines. Bands: +-1 std over draw x fold (INSID3) or folds / seeds (baselines).")),
        wr.PanelGrid(runsets=[runset], panels=[
            wr.MediaBrowser(media_keys=["curves"], num_columns=1, layout=wr.Layout(x=0, y=0, w=24, h=12))]),
        wr.H2(text="Confusion matrices (row-normalised, 0-1, rows = ground truth)"),
        wr.MarkdownBlock(text=(
            "Summed over draws and folds / seeds on the test frames. The last column of CholecSeg8k collects "
            "predictions into the excluded classes (only the 13-class supervised models can make them).")),
    ]
    for ds in datasets:
        blocks += [wr.H3(text=ds), wr.PanelGrid(runsets=[runset], panels=[
            wr.MediaBrowser(media_keys=[f"confusion/{ds}"], num_columns=3, layout=wr.Layout(x=0, y=0, w=24, h=14))])]
    state = out / "report_url.txt"
    report = wr.Report(entity=WANDB["entity"], project=WANDB["project"],
                       title="INSID3 vs supervised: test (paper mIoU, Dice, confusion)",
                       description="Few-shot INSID3 / linear probe vs the supervised winners on the same test frames",
                       blocks=blocks)
    if state.exists():
        old = wr.Report.from_url(state.read_text().strip())
        old.blocks, old.title, old.description = report.blocks, report.title, report.description
        report = old
    report.save()
    state.write_text(report.url)
    return report.url


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--confusion", type=Path, default=None, help="output dir of confusion_summary.py")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--methods", nargs="+", default=["insid3_crf", "probe"], help="shown in the markdown")
    ap.add_argument("--n", type=int, nargs="+", default=[1, 5, 16], help="N shown in the markdown")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--report", action="store_true", help="create or update the W&B report (implies --wandb)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in args.datasets:
        rows += insid3_rows(dataset) + baseline_rows(dataset)
    raw = pd.DataFrame(rows)
    if raw.empty:
        raise SystemExit("nothing evaluated yet")
    main_t, per_class = summarise(raw)
    raw.to_csv(args.out / "raw.csv", index=False)
    main_t.to_csv(args.out / "comparison.csv", index=False)
    per_class.to_csv(args.out / "per_class.csv", index=False)
    text = markdown(main_t, args.methods, args.n)
    curves = plot_curves(main_t, args.out, args.methods)
    (args.out / "comparison.md").write_text(text + "\n")
    print(text)
    if args.wandb or args.report:
        print("W&B run:", log_wandb(main_t, per_class, args.confusion, curves))
    if args.report:
        print("W&B report:", make_report(args.out, main_t, text))


if __name__ == "__main__":
    main()
