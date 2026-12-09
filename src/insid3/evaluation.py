"""Evaluation of an INSID3 run directory (design doc sections 8.5, 8.7, 9 step 3).

Reads the per-target files written by ``src/insid3/runner.py`` and computes, per (cell, method):

- the **benchmark protocol**: ``MetricManager`` with the benchmark's metric configuration, on the
  benchmark's metric grid (native for CholecSeg8k, preprocessing size for DSAD / SAR-RARP50). The
  ground truth is brought to that grid with the same nearest resize the benchmark applies
  (``runner.to_metric_resolution``, tested against MONAI ``Resize``). Evaluable classes: the
  background class and the classes queried in the cell (a class without references is N/A, 8.1),
  minus the excluded classes;
- the **paper protocol** (binary, native resolution): per class, sum of TP over sum of TP+FP+FN over
  the frames that contain the class, then mean over the queried classes (``AverageMeter`` of the
  official ``utils/metrics.py``); plus the rate of correct empty masks on the frames without the
  class;
- per-image, per-class TP / FP / FN of the composed map (the bootstrap over videos uses them), the
  accumulated confusion matrix, the INSID3 diagnostics and the composition conflicts.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

METHOD_LABELS = {"insid3_bilinear": "insid3", "insid3_crf": "insid3", "probe": "linear_probe"}


# ---------------------------------------------------------------------------- pure helpers
def image_confusion(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor, k: int) -> torch.Tensor:
    """(k, k) pixel counts, rows = ground truth, over the ``valid`` pixels."""
    idx = gt[valid].long() * k + pred[valid].long()
    return torch.bincount(idx, minlength=k * k).reshape(k, k)


def per_class_counts(conf: torch.Tensor) -> np.ndarray:
    """(k, 3) TP / FP / FN from a confusion matrix (rows = ground truth)."""
    tp = conf.diagonal()
    fp = conf.sum(dim=0) - tp
    fn = conf.sum(dim=1) - tp
    return torch.stack([tp, fp, fn], dim=1).cpu().numpy()


def paper_iou(binary: np.ndarray) -> dict[int, float]:
    """Paper protocol. ``binary`` (frames, classes, 3) TP/FP/FN, -1 for classes not queried.

    Per queried class: sum TP / sum (TP + FP + FN) over the frames whose ground truth holds the
    class (the episodes of the official evaluation). NaN if no frame holds it.
    """
    out = {}
    for c in range(binary.shape[1]):
        col = binary[:, c]
        if (col < 0).all():
            continue
        present = (col[:, 0] + col[:, 2]) > 0
        if not present.any():
            out[c] = float("nan")
            continue
        tp, fp, fn = col[present].sum(axis=0)
        out[c] = float(tp) / float(tp + fp + fn)
    return out


def correct_empty(binary: np.ndarray) -> dict[int, tuple[int, int]]:
    """Per queried class: (frames without the class predicted empty, frames without the class)."""
    out = {}
    for c in range(binary.shape[1]):
        col = binary[:, c]
        if (col < 0).all():
            continue
        absent = (col[:, 0] + col[:, 2]) == 0
        empty = (col[:, 0] + col[:, 1]) == 0
        out[c] = (int((absent & empty).sum()), int(absent.sum()))
    return out


def nanmean(values: Iterable[float]) -> float:
    vals = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(vals)) if vals else float("nan")


def qualitative_frames(frame_ids: list[str], groups: list[str], per_group: int = 2) -> list[str]:
    """Fixed qualitative frames: per test video, the ``per_group`` frames with the smallest sha256 of
    their id. Independent of any model, so every run shows the same frames (8.7)."""
    by_group: dict[str, list[str]] = {}
    for f, g in zip(frame_ids, groups):
        by_group.setdefault(g, []).append(f)
    chosen = []
    for g in sorted(by_group):
        ids = sorted(by_group[g], key=lambda f: hashlib.sha256(f.encode()).hexdigest())
        chosen.extend(sorted(ids[:per_group]))
    return chosen


def wandb_run_id(name: str, cell_key: str, method: str, fp: str) -> str:
    raw = f"insid3-{name}-{cell_key.replace('/', '-')}-{method}-{fp[:8]}"
    return "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in raw)


# ---------------------------------------------------------------------------- evaluation
@dataclass
class CellResult:
    cell: str
    method: str                     # insid3_bilinear / insid3_crf / probe
    metrics: dict[str, float]       # MetricManager.compute()
    per_class: dict[str, float]     # MetricManager.compute_per_class()
    confusion: np.ndarray           # accumulated (k, k)
    paper: dict[str, Any]           # miou, per class IoU, correct empty
    extra: dict[str, float]         # coverage, diagnostics, conflicts
    queried: list[int]


def build_metric_manager(bcfg, class_names: list[str], excluded: list[int], with_distance: bool, device):
    from hydra.utils import instantiate  # noqa: PLC0415
    from src.metrics.metric_manager import MetricManager  # noqa: PLC0415
    metrics = {}
    for name, mcfg in bcfg.evaluation.metrics.items():
        metric = instantiate(mcfg)
        if not with_distance and type(metric).__name__ in ("HausdorffDistanceMetric", "SurfaceDistanceMetric"):
            continue
        metrics[name] = metric
    return MetricManager(metrics=metrics, num_classes=len(class_names), dataset_name=None,
                         class_names={i: n for i, n in enumerate(class_names)}, evaluable_classes=None,
                         valid_region=None, excluded_classes=excluded)


def evaluate_run(*, run_dir: Path, layout: dict, gts: dict[str, torch.Tensor], groups: dict[str, str],
                 bcfg, device="cpu", with_distance: bool = False, log=print) -> tuple[list[CellResult], dict]:
    """Evaluate every (cell, method) of a complete run directory.

    ``gts``: frame id -> ground-truth class map at native resolution (long). Returns the results
    and the raw tables (per-image counts, paper counts, diagnostics, conflicts) as DataFrames.
    """
    from src.insid3.runner import target_file, to_metric_resolution  # noqa: PLC0415
    class_names = layout["class_names"]
    k = len(class_names)
    excluded = list(layout["excluded_classes"])
    background = int(layout["background"])
    cells, methods, targets = layout["cells"], layout["methods"], layout["targets"]
    metric_size = tuple(layout["metric_size"]) if layout["metric_size"] else None
    queried = {cell: sorted(class_names.index(n) for n in layout["queries"][cell]) for cell in cells}

    managers, confusions = {}, {}
    for cell in cells:
        evaluable = [False] * k
        for c in [background] + queried[cell]:
            if c not in excluded:
                evaluable[c] = True
        for method in methods:
            mm = build_metric_manager(bcfg, class_names, excluded, with_distance, device)
            mm.set_evaluable_classes(evaluable)
            managers[(cell, method)] = mm
            confusions[(cell, method)] = torch.zeros(k, k, dtype=torch.long, device=device)

    rows_img, rows_bin, rows_diag, rows_conf, rows_frame = [], [], [], [], []
    binary_all = {(cell, m): [] for cell in cells for m in methods}
    for t, frame_id in enumerate(targets):
        with np.load(target_file(run_dir, frame_id)) as data:
            maps, binary = data["maps"], data["binary"]
            diag = {key: data[key] for key in ("candidates", "forward_fallback", "seed_score",
                                                "merged_clusters", "conflicts", "num_clusters") if key in data}
        gt_native = gts[frame_id].to(device)
        gt = to_metric_resolution(gt_native, metric_size).to(device)
        valid = (gt >= 0) & (gt < k)
        for c in excluded:
            valid &= gt != c
        rows_frame.append({"frame_id": frame_id, "group": groups[frame_id],
                           "num_clusters": int(diag["num_clusters"]) if "num_clusters" in diag else -1})
        for ci, cell in enumerate(cells):
            for mi, method in enumerate(methods):
                pred = torch.from_numpy(maps[ci, mi].astype(np.int64)).to(device)
                managers[(cell, method)].update(pred[None, None], gt[None, None], extra=with_distance)
                conf = image_confusion(pred, gt, valid, k)
                confusions[(cell, method)] += conf
                counts = per_class_counts(conf)
                for c in range(k):
                    if c in excluded:
                        continue
                    tp, fp, fn = (int(v) for v in counts[c])
                    if tp or fp or fn:
                        rows_img.append((cell, method, frame_id, c, tp, fp, fn))
                binary_all[(cell, method)].append(binary[ci, mi])
                for c in queried[cell]:
                    tp, fp, fn = (int(v) for v in binary[ci, mi, c])
                    rows_bin.append((cell, method, frame_id, c, tp, fp, fn))
                if "conflicts" in diag:
                    rows_conf.append((cell, method, frame_id, *(int(v) for v in diag["conflicts"][ci, mi])))
            if "forward_fallback" in diag:
                for c in queried[cell]:
                    rows_diag.append((cell, frame_id, c, int(diag["candidates"][ci, c]),
                                      int(diag["forward_fallback"][ci, c]), float(diag["seed_score"][ci, c]),
                                      int(diag["merged_clusters"][ci, c])))
        if (t + 1) % 200 == 0:
            log(f"[eval] {t + 1}/{len(targets)} targets")

    tables = {
        "image_counts": pd.DataFrame(rows_img, columns=["cell", "method", "frame_id", "class_id", "tp", "fp", "fn"]),
        "paper_counts": pd.DataFrame(rows_bin, columns=["cell", "method", "frame_id", "class_id", "tp", "fp", "fn"]),
        "diagnostics": pd.DataFrame(rows_diag, columns=["cell", "frame_id", "class_id", "candidates",
                                                        "forward_fallback", "seed_score", "merged_clusters"]),
        "conflicts": pd.DataFrame(rows_conf, columns=["cell", "method", "frame_id", "conflict", "won", "lost"]),
        "frames": pd.DataFrame(rows_frame),
    }
    diag_df, conf_df = tables["diagnostics"], tables["conflicts"]
    # the runner counts conflicts at native resolution (conflict_stats on the native maps): same grid here
    valid_pixels = {f: int(v) for f, v in _valid_pixels(gts, excluded, k)}

    results = []
    for cell in cells:
        for method in methods:
            mm = managers[(cell, method)]
            binary = np.stack(binary_all[(cell, method)])
            piou = paper_iou(binary)
            empty = correct_empty(binary)
            paper = {
                "miou": nanmean(piou.values()),
                "iou": {class_names[c]: v for c, v in piou.items()},
                "correct_empty_rate": (sum(a for a, _ in empty.values()) / max(1, sum(b for _, b in empty.values()))),
                "correct_empty": {class_names[c]: list(v) for c, v in empty.items()},
            }
            extra = {"classes_queried": len(queried[cell])}
            d = diag_df[diag_df.cell == cell]
            if len(d) and method.startswith("insid3"):
                extra.update({"forward_fallback_rate": float(d.forward_fallback.mean()),
                              "empty_candidate_rate": float((d.candidates == 0).mean()),
                              "merged_clusters_mean": float(d.merged_clusters[d.merged_clusters >= 0].mean())})
            cf = conf_df[(conf_df.cell == cell) & (conf_df.method == method) & (conf_df.conflict >= 0)]
            if len(cf):
                total = sum(valid_pixels[f] for f in cf.frame_id)
                extra.update({"conflict_pixel_fraction": float(cf.conflict.sum()) / max(1, total),
                              "conflict_won_fraction": float(cf.won.sum()) / max(1, int(cf.conflict.sum())),
                              "conflict_lost_fraction": float(cf.lost.sum()) / max(1, int(cf.conflict.sum()))})
            results.append(CellResult(cell=cell, method=method, metrics=mm.compute(), per_class=mm.compute_per_class(),
                                      confusion=confusions[(cell, method)].cpu().numpy(), paper=paper, extra=extra,
                                      queried=queried[cell]))
    return results, tables


def _valid_pixels(gts, excluded, k):
    """Evaluated pixels per frame at NATIVE resolution, the grid of the runner's conflict counts."""
    for f, g in gts.items():
        valid = (g >= 0) & (g < k)
        for c in excluded:
            valid &= g != c
        yield f, valid.sum()


def summary_payload(res: CellResult, class_names: list[str]) -> dict[str, float]:
    """W&B summary keys of one (cell, method). INSID3 CRF -> ``final/test``, bilinear -> ``final/test_bilinear``
    (the paper's pipeline uses the CRF); probe -> ``final/test``."""
    from src.utils.wandb_logging import per_class_log_key  # noqa: PLC0415
    prefix = "final/test_bilinear" if res.method == "insid3_bilinear" else "final/test"
    ppre = "paper_bilinear" if res.method == "insid3_bilinear" else "paper"
    out = {}
    for key, value in res.metrics.items():
        if isinstance(value, (int, float)):
            out[f"{prefix}/{key}"] = float(value)
    for key, value in res.per_class.items():
        if isinstance(value, (int, float)):
            out[per_class_log_key(prefix, key)] = float(value)
    out[f"{ppre}/miou"] = res.paper["miou"]
    out[f"{ppre}/correct_empty_rate"] = res.paper["correct_empty_rate"]
    for name, v in res.paper["iou"].items():
        out[f"{ppre}_per_class/iou/{name}"] = v
    xpre = "diagnostics_bilinear" if res.method == "insid3_bilinear" else "diagnostics"
    for key, value in res.extra.items():
        out[f"{xpre}/{key}"] = value
    return out


def results_json(results: list[CellResult]) -> dict:
    out: dict[str, dict] = {}
    for r in results:
        out.setdefault(r.cell, {})[r.method] = {
            "metrics": r.metrics, "per_class": r.per_class, "paper": r.paper, "extra": r.extra,
            "queried": r.queried, "confusion": r.confusion.tolist()}
    return json.loads(json.dumps(out, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v,
                                 allow_nan=True))
