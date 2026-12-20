"""Ceiling of INSID3's clustering: paper IoU if INSID3 always chose the right regions (test set).

The regions are INSID3's own clusters (the run's model and parameters). The matching with the references is replaced
by the ground truth: for every class present, whole clusters are joined in two ways:
- "purity": clusters whose share of pixels of the class is >= t. The rule that maximises the aggregated IoU is a
  threshold of this kind with t <= 0.5: the best t of each class is kept (empty mask allowed). This is the ceiling;
- "frame": the union of clusters with the highest IoU in that frame (always at least one cluster).
Back to pixels with the official upsampling, CRF not simulated. Compared on the same frames with the ceiling of the
grid (perfect mask on the patches) and with INSID3 per class 5-shot. Uses the test ground truth: a diagnosis, not a
method. GPU: the model of the runs (L40S).

    python scripts/insid3/diagnostics/clustering_ceiling.py --dataset dsad --split official --out DIR [--frames 300]
    python scripts/insid3/diagnostics/clustering_ceiling.py --summary DIR/fold0 DIR/fold1 ... --out DIR    # mean over folds
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.masks import binary_counts  # noqa: E402
from src.insid3.protocols import Cell  # noqa: E402
from src.insid3.replay import (coverage, load_target, restore, run_context, run_model, spread_frames)  # noqa: E402
from src.insid3.results import Run, find_runs, study_datasets, with_cell_columns  # noqa: E402
from src.insid3.tables import paper_iou  # noqa: E402

THRESHOLDS = (.005, .01, .02, .03, .04, .05, .075, .1, .125, .15, .2, .25, .3, .35, .4, .45, .5)
GRID_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)
SUMMARY = ["griglia", "clustering", "clustering_maggioranza", "insid3_bilinear", "insid3_crf", "frame_senza_cluster_proprio"]


def best_clusters(hit: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """(k,) bool: the union of clusters with the highest IoU; ``hit`` pixels of the class, ``size`` of the cluster."""
    order = torch.argsort(hit / size, descending=True)
    tp = hit[order].cumsum(0)
    best = int((tp / (hit.sum() + size[order].cumsum(0) - tp)).argmax())
    pick = torch.zeros(len(hit), dtype=torch.bool, device=hit.device)
    pick[order[:best + 1]] = True
    return pick


def frame_counts(target, num_classes: int, image_size: int) -> tuple[list[tuple], list[tuple]]:
    """Rows (class, rule, threshold, clusters, TP, FP, FN) and (class, threshold, TP, FP, FN) of the perfect grid mask."""
    gt, valid, native = target.gt, target.valid, target.native
    labels, k = target.state.labels, target.state.num_clusters
    # native pixels of every class in every cluster (whole patches)
    big = F.interpolate(labels[None, None].float(), size=native, mode="nearest")[0, 0].long()
    hist = torch.bincount((big * num_classes + gt.clamp(0, num_classes - 1))[valid],
                          minlength=k * num_classes).reshape(k, num_classes).double()
    size = hist.sum(1).clamp(min=1)
    rows, grid_rows = [], []
    for c in range(1, num_classes):
        g = (gt == c) & valid
        if not bool(g.any()):
            continue
        cov = coverage(g, image_size, labels.shape[-1])
        grid_rows += [(c, t, *binary_counts(restore(cov >= t, native), g, valid)) for t in GRID_THRESHOLDS]
        purity = hist[:, c] / size
        picks = [("frame", np.nan, best_clusters(hist[:, c], size))] + [("purity", t, purity >= t) for t in THRESHOLDS]
        done: dict[tuple, tuple] = {}
        for rule, t, pick in picks:
            key = tuple(pick.tolist())
            if key not in done:
                done[key] = binary_counts(restore(pick[labels], native), g, valid)
            rows.append((c, rule, t, int(pick.sum()), *done[key]))
    return rows, grid_rows


def ceiling_table(run: Run, table: pd.DataFrame, counts: pd.DataFrame, grid: pd.DataFrame, leave_out: str | None) -> pd.DataFrame:
    names = run.layout["class_names"]
    frames = counts[counts.rule == "frame"]
    purity = paper_iou(counts[counts.rule == "purity"], ["class_id", "thr"])
    saved = with_cell_columns(run.table("paper_counts"))
    saved = saved[(saved.protocol == "per_class") & saved.frame_id.isin(set(table.frame_id)) & ((saved.tp + saved.fn) > 0)]
    first = saved[(saved.cell == Cell("per_class", 0, 5).key()) & (saved.method == "insid3_crf")]
    same = (frames.tp + frames.fn).groupby(frames.class_id).sum().equals((first.tp + first.fn).groupby(first.class_id).sum())
    print("check, ground-truth pixels as in the run:", "OK" if same else "DIFFERENT")

    out = pd.DataFrame(index=range(1, len(names)))
    out["classe"] = names[1:]
    out["frame"] = frames.groupby("class_id").size()
    out["griglia"] = paper_iou(grid, ["class_id", "thr"]).groupby("class_id").max()
    out["clustering"] = purity.groupby("class_id").max()
    out["soglia"] = purity.groupby("class_id").idxmax().map(lambda x: x[1])
    out["clustering_maggioranza"] = purity.xs(0.5, level="thr")
    out["clustering_per_frame"] = paper_iou(frames, "class_id")
    for m in ("insid3_bilinear", "insid3_crf"):
        out[m] = paper_iou(saved[saved.method == m], ["cell", "class_id"]).groupby("class_id").mean()
    half = counts[(counts.rule == "purity") & (counts.thr == 0.5)]      # no cluster has a majority of the class
    out["frame_senza_cluster_proprio"] = (half.clusters == 0).groupby(half.class_id).mean()
    out = out[out.frame.notna()]                                        # classes never in these frames, or excluded
    means = {"mIoU": out}
    if leave_out:
        means["mIoU_senza_intestino"] = out[out.classe != leave_out]
    means = {k: v.drop(columns=["classe", "frame", "soglia"]).mean() for k, v in means.items()}
    for k, v in means.items():
        out.loc[k] = v
        out.loc[k, "classe"] = "media"
    return out


def measure(args) -> None:
    run = find_runs(paths.RUNS, args.dataset, tags=("n5",), splits=[args.split])
    if len(run) != 1:
        raise SystemExit(f"{args.dataset}/{args.split}: no evaluated 5-shot run")
    run = run[0]
    table = spread_frames(run.table("frames"), args.frames)
    context, fast = run_context(run), run_model(run, "bilinear")
    print(f"{len(table)} frames, {table.group.nunique()} videos, {torch.cuda.get_device_name(0)}, {run.config['insid3']}", flush=True)
    rows, grid_rows, labels, clusters = [], [], {}, {}
    t0 = time.time()
    for i, frame in enumerate(table.frame_id):
        target = load_target(context, fast, frame)
        assert target.state.num_clusters < 256          # labels saved as uint8
        labels[frame] = target.state.labels.cpu().numpy().astype(np.uint8)
        clusters[frame] = target.state.num_clusters
        r, g = frame_counts(target, len(context.class_names), fast.model.image_size)
        rows += [(frame, *x) for x in r]
        grid_rows += [(frame, *x) for x in g]
        if (i + 1) % 100 == 0 or i == 0:
            print(f"{i + 1}/{len(table)}  {(time.time() - t0) / (i + 1):.2f} s/frame", flush=True)
    counts = pd.DataFrame(rows, columns="frame_id class_id rule thr clusters tp fp fn".split())
    grid = pd.DataFrame(grid_rows, columns="frame_id class_id thr tp fp fn".split())
    counts.to_parquet(args.out / "counts.parquet")
    grid.to_parquet(args.out / "grid_counts.parquet")
    np.savez_compressed(args.out / "cluster_labels.npz", frames=np.array(list(labels)), labels=np.stack(list(labels.values())))
    same = np.mean([clusters[f] == n for f, n in zip(table.frame_id, table.num_clusters)])
    print(f"\ncheck, number of clusters as in the run: {same:.1%} of the frames")
    result = ceiling_table(run, table, counts, grid, study_datasets([args.dataset])[args.dataset].leave_out)
    result.to_csv(args.out / "ceiling.csv")
    print(result.round(3).to_string())


def summarise(folders: list[Path], out: Path) -> None:
    """IoU per class in the fold, then mean over the folds; mIoU = mean of the mIoUs of the folds."""
    table = pd.concat([pd.read_csv(d / "ceiling.csv", index_col=0).assign(fold=i) for i, d in enumerate(folders)])
    classes = table[table.classe != "media"].groupby("classe", sort=False)[SUMMARY].mean()
    means = table[table.classe == "media"].set_index("fold")[SUMMARY]
    classes.loc["mIoU"] = means.mean()
    classes.to_csv(out / "summary.csv")
    print("mIoU per fold\n", means.round(3).to_string(), "\n\nmean over the folds\n", classes.round(3).to_string())
    g, c, i = means.mean()[["griglia", "clustering", "insid3_crf"]]
    print(f"\nlosses: grid {1 - g:.3f} ({(1 - g) / (1 - i):.0%}), clustering {g - c:.3f} ({(g - c) / (1 - i):.0%}), "
          f"matching {c - i:.3f} ({(c - i) / (1 - i):.0%})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(study_datasets()))
    ap.add_argument("--split")
    ap.add_argument("--frames", type=int, default=0, help="frames spread over the videos; 0 = all")
    ap.add_argument("--summary", type=Path, nargs="+", help="output directories of the folds to average")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not args.summary and not (args.dataset and args.split):
        ap.error("give --dataset and --split, or --summary")
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    summarise(args.summary, args.out) if args.summary else measure(args)


if __name__ == "__main__":
    main()
