"""Pre-registered analysis of the INSID3 study (design doc 8.5). Fixed as code before the campaign.

Statistics are recomputed from per-video sufficient statistics of the per-image tables written by
``src/insid3/evaluation.py``, so the bootstrap over test videos is exact and fast:

- ``dice_classwise`` (benchmark headline): per class, mean over the images that contain the class of
  the per-image Dice, then mean over the evaluable classes of the cell (background + queried classes,
  excluded classes left out). Equal to ``MetricManager``'s ``dice_classwise`` (checked against
  ``results.json`` before any bootstrap);
- ``dice_acc``: per class 2 TP / (2 TP + FP + FN) accumulated over the images, mean over the evaluable
  classes that occur in the ground truth;
- ``paper_miou`` (paper headline): per queried class, sum TP / sum (TP + FP + FN) of the binary
  prediction over the frames that contain the class, mean over the queried classes.

Units and aggregation (pre-registered):

- a cell (dataset, split, protocol, N, draw) gives one value per method; values are averaged over
  the R draws, then over the splits of the dataset (the four CholecSeg8k folds; one split elsewhere);
- the main comparison is INSID3 (CRF, the paper's pipeline) minus the linear probe at the same
  (dataset, protocol, N), paired over the same draws and test videos;
- 95% confidence intervals: percentile bootstrap over test videos, B = 10000, seed 0. Videos are
  resampled with replacement within each split (CholecSeg8k folds have disjoint test videos), the same
  resample for every method and draw, so differences are paired;
- secondary, descriptive: the curves over N, per-class vs frame-budget protocol, CRF vs bilinear.

The analysis refuses to run unless every (dataset, split, protocol, N, draw) cell is present.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.insid3.protocols import Cell
from src.insid3.results import Run

B_DEFAULT = 10_000
SEED = 0
MAIN_INSID3 = "insid3_crf"
METRICS = ("dice_classwise", "dice_acc", "paper_miou")


@dataclass
class SplitData:
    """Per-video sufficient statistics of one (dataset, split).

    Arrays are indexed [cell, method, video, class].
    """
    dataset: str
    split: str
    cells: list[str]
    methods: list[str]
    videos: list[str]
    class_names: list[str]
    evaluable: np.ndarray      # (cells, classes) bool: background + queried, minus excluded
    queried: np.ndarray        # (cells, classes) bool
    dice_sum: np.ndarray       # sum over present images of per-image Dice
    dice_n: np.ndarray         # number of images containing the class
    acc: np.ndarray            # (..., 3) TP / FP / FN of the composed maps
    paper: np.ndarray          # (..., 3) TP / FP / FN of the binary predictions, frames with the class only


def split_data(dataset: str, split: str, layout: dict, image_counts: pd.DataFrame, paper_counts: pd.DataFrame,
               frames: pd.DataFrame) -> SplitData:
    cells, methods, names = layout["cells"], layout["methods"], layout["class_names"]
    k = len(names)
    excluded = set(layout["excluded_classes"])
    group = dict(zip(frames.frame_id, frames.group))
    videos = sorted(set(group.values()))
    vidx = {v: i for i, v in enumerate(videos)}
    cidx = {c: i for i, c in enumerate(cells)}
    midx = {m: i for i, m in enumerate(methods)}
    shape = (len(cells), len(methods), len(videos), k)
    dice_sum, dice_n = np.zeros(shape), np.zeros(shape)
    acc, paper = np.zeros(shape + (3,)), np.zeros(shape + (3,))

    if len(image_counts):
        ic = image_counts
        ci = ic.cell.map(cidx).to_numpy()
        mi = ic.method.map(midx).to_numpy()
        vi = ic.frame_id.map(group).map(vidx).to_numpy()
        cl = ic.class_id.to_numpy()
        tp, fp, fn = (ic[c].to_numpy().astype(float) for c in ("tp", "fp", "fn"))
        np.add.at(acc, (ci, mi, vi, cl), np.stack([tp, fp, fn], axis=1))
        present = (tp + fn) > 0
        dice = np.where(present, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
        np.add.at(dice_sum, (ci[present], mi[present], vi[present], cl[present]), dice[present])
        np.add.at(dice_n, (ci[present], mi[present], vi[present], cl[present]), 1)
    if len(paper_counts):
        pc = paper_counts[(paper_counts.tp + paper_counts.fn) > 0]
        np.add.at(paper, (pc.cell.map(cidx).to_numpy(), pc.method.map(midx).to_numpy(),
                          pc.frame_id.map(group).map(vidx).to_numpy(), pc.class_id.to_numpy()),
                  pc[["tp", "fp", "fn"]].to_numpy().astype(float))

    queried = np.zeros((len(cells), k), bool)
    for i, cell in enumerate(cells):
        for n in layout["queries"][cell]:
            queried[i, names.index(n)] = True
    evaluable = queried.copy()
    evaluable[:, int(layout["background"])] = True
    for c in excluded:
        evaluable[:, c] = False
    return SplitData(dataset, split, cells, methods, videos, names, evaluable, queried, dice_sum, dice_n, acc, paper)


def load_split(runs: list[Run]) -> tuple[SplitData, dict]:
    """One (dataset, split) from its run or several (main run + extra-N runs, e.g. the N=5 amendment): their
    cells are disjoint, their test frames, classes and methods identical. Also returns the merged results."""
    main, where = runs[0], f"{runs[0].config['dataset']}/{runs[0].split}"
    frames, layout, results = main.table("frames"), dict(main.layout), dict(main.results)
    for run in runs[1:]:
        if set(run.table("frames").frame_id) != set(frames.frame_id):
            raise ValueError(f"{where}: {run.path} has other test frames than {main.path}")
        for key in ("class_names", "methods", "excluded_classes", "background"):
            if run.layout[key] != layout[key]:
                raise ValueError(f"{where}: {run.path} differs from {main.path} in {key}")
        if set(run.layout["cells"]) & set(layout["cells"]):
            raise ValueError(f"{where}: {run.path} repeats cells of another run directory")
        layout["cells"] = layout["cells"] + run.layout["cells"]
        layout["queries"] = {**layout["queries"], **run.layout["queries"]}
        results.update(run.results)
    counts = [pd.concat([r.table(t) for r in runs], ignore_index=True) for t in ("image_counts", "paper_counts")]
    return split_data(main.config["dataset"], main.split, layout, *counts, frames), results


def _ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def metrics_from_weights(d: SplitData, w: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics per (cell, method) with video weights ``w`` (videos,) or (B, videos).

    Returns arrays (cells, methods) or (B, cells, methods).
    """
    w = np.atleast_2d(w)                                                   # (B, V)
    ds = np.einsum("bv,cmvk->bcmk", w, d.dice_sum)
    dn = np.einsum("bv,cmvk->bcmk", w, d.dice_n)
    acc = np.einsum("bv,cmvkt->bcmkt", w, d.acc)
    pap = np.einsum("bv,cmvkt->bcmkt", w, d.paper)
    ev = d.evaluable[None, :, None, :]
    qu = d.queried[None, :, None, :]

    per_class = np.where(ev, _ratio(ds, dn), np.nan)
    dice_classwise = np.nanmean(np.where(np.isnan(per_class), np.nan, per_class), axis=-1)
    tp, fp, fn = acc[..., 0], acc[..., 1], acc[..., 2]
    acc_c = np.where(ev & ((tp + fn) > 0), _ratio(2 * tp, 2 * tp + fp + fn), np.nan)
    dice_acc = np.nanmean(acc_c, axis=-1)
    ptp, pfp, pfn = pap[..., 0], pap[..., 1], pap[..., 2]
    iou_c = np.where(qu & ((ptp + pfn) > 0), _ratio(ptp, ptp + pfp + pfn), np.nan)
    paper_miou = np.nanmean(iou_c, axis=-1)
    out = {"dice_classwise": dice_classwise, "dice_acc": dice_acc, "paper_miou": paper_miou}
    return {k: v[0] if v.shape[0] == 1 else v for k, v in out.items()}


def check_grid(splits: list[SplitData], expected: dict[str, list[str]], protocols, n_list, draws) -> list[str]:
    """Missing (dataset, split, protocol, N, draw) cells; empty list if the grid is complete."""
    have = {(s.dataset, s.split, Cell.parse(c)) for s in splits for c in s.cells}
    missing = []
    for ds, sp_list in expected.items():
        for sp in sp_list:
            for p in protocols:
                for n in n_list:
                    for r in range(draws):
                        if (ds, sp, Cell(p, r, n)) not in have:
                            missing.append(f"{ds}/{sp}/{p}/n{n}/d{r}")
    return missing


def _draw_average(d: SplitData, values: np.ndarray, protocol: str, n: int) -> np.ndarray:
    """Mean over draws of the cells (protocol, n): values (..., cells, methods) -> (..., methods)."""
    idx = [i for i, c in enumerate(map(Cell.parse, d.cells)) if (c.protocol, c.n) == (protocol, n)]
    with np.errstate(invalid="ignore"):
        return np.nanmean(values[..., idx, :], axis=-2)


def bootstrap_weights(rng: np.random.Generator, videos: int, b: int) -> np.ndarray:
    """(b, videos): how many times each video is drawn in each replicate."""
    drawn = rng.integers(0, videos, size=(b, videos))
    w = np.zeros((b, videos))
    np.add.at(w, (np.repeat(np.arange(b), videos), drawn.ravel()), 1)
    return w


def bootstrap_dataset(splits: list[SplitData], b: int = B_DEFAULT, seed: int = SEED):
    """Point estimates and bootstrap replicates for one dataset (its splits pooled as strata).

    Returns ``point[metric][(protocol, n)] -> (methods,)`` and ``boot[metric][(protocol, n)] -> (B, methods)``,
    averaged over draws then splits.
    """
    rng = np.random.default_rng(seed)
    methods = splits[0].methods
    keys = sorted({(c.protocol, c.n) for c in map(Cell.parse, splits[0].cells)})
    point = {m: {k: [] for k in keys} for m in METRICS}
    boot = {m: {k: [] for k in keys} for m in METRICS}
    for d in splits:
        if d.methods != methods:
            raise ValueError("methods differ between splits")
        nv = len(d.videos)
        p = metrics_from_weights(d, np.ones(nv))
        bt = metrics_from_weights(d, bootstrap_weights(rng, nv, b))
        for metric in METRICS:
            for key in keys:
                point[metric][key].append(_draw_average(d, p[metric], *key))
                boot[metric][key].append(_draw_average(d, bt[metric], *key))
    with np.errstate(invalid="ignore"):
        point = {m: {k: np.nanmean(np.stack(v), axis=0) for k, v in pk.items()} for m, pk in point.items()}
        boot = {m: {k: np.nanmean(np.stack(v), axis=0) for k, v in bk.items()} for m, bk in boot.items()}
    return point, boot, methods


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.nanpercentile(samples, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def comparison_table(dataset: str, point, boot, methods, a: str, b_: str, label: str) -> pd.DataFrame:
    """Paired difference a - b per (protocol, N) and metric, with bootstrap CI."""
    ia, ib = methods.index(a), methods.index(b_)
    rows = []
    for metric in METRICS:
        for (protocol, n), pv in sorted(point[metric].items()):
            bv = boot[metric][(protocol, n)]
            diff = bv[:, ia] - bv[:, ib]
            lo, hi = ci(diff)
            rows.append({"dataset": dataset, "comparison": label, "metric": metric, "protocol": protocol, "N": n,
                         a: pv[ia], b_: pv[ib], "difference": pv[ia] - pv[ib], "ci_low": lo, "ci_high": hi,
                         "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def curve_table(dataset: str, point, boot, methods) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        for (protocol, n), pv in sorted(point[metric].items()):
            for i, m in enumerate(methods):
                lo, hi = ci(boot[metric][(protocol, n)][:, i])
                rows.append({"dataset": dataset, "metric": metric, "protocol": protocol, "N": n, "method": m,
                             "value": pv[i], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def protocol_table(dataset: str, point, boot, methods) -> pd.DataFrame:
    """Per-class minus frame-budget protocol, same method and N (descriptive)."""
    rows = []
    for metric in METRICS:
        ns = sorted({n for (p, n) in point[metric] if p == "per_class"} & {n for (p, n) in point[metric]
                                                                            if p == "frame_budget"})
        for n in ns:
            for i, m in enumerate(methods):
                diff = boot[metric][("per_class", n)][:, i] - boot[metric][("frame_budget", n)][:, i]
                lo, hi = ci(diff)
                rows.append({"dataset": dataset, "metric": metric, "N": n, "method": m,
                             "per_class": point[metric][("per_class", n)][i],
                             "frame_budget": point[metric][("frame_budget", n)][i],
                             "difference": point[metric][("per_class", n)][i] - point[metric][("frame_budget", n)][i],
                             "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
