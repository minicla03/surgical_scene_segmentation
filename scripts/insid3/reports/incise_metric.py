"""Our test results with the metric of INCISE (arXiv 2611.26734, sec. 4.1).

mIoU with the background: IoU of the classes averaged in the frame (classes absent from both prediction and ground
truth left out), then over the frames of the video, then over the videos. The first frame of every video is left out,
as in INCISE. No inference: per-image counts already saved. Writes incise_metric.csv:
    python scripts/insid3/reports/incise_metric.py [--out DIR]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.protocols import Cell  # noqa: E402
from src.insid3.results import StudyDataset, find_baselines, find_runs, study_datasets  # noqa: E402


def natural(text: str) -> list:
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", text)]


def video_scores(frames: pd.DataFrame) -> pd.Series:
    """``frame_id``, ``iou`` (mean of the classes in the frame) -> mean per video without its first frame."""
    frames = frames.assign(video=frames.frame_id.str.split("/").str[0])
    first = {v: min(g.frame_id.unique(), key=natural) for v, g in frames.groupby("video")}
    return frames[frames.frame_id != frames.video.map(first)].groupby("video").iou.mean()


def insid3_rows(info: StudyDataset) -> pd.DataFrame:
    videos: dict[tuple, list[pd.Series]] = {}       # the folds have disjoint videos
    for run in find_runs(paths.RUNS, info.name):
        t = run.table("image_counts")
        t["iou"] = t.tp / (t.tp + t.fp + t.fn)
        frames = t.groupby(["cell", "method", "frame_id"]).iou.mean().reset_index()
        for (key, method), g in frames.groupby(["cell", "method"]):
            c = Cell.parse(key)
            videos.setdefault((method, c.protocol, c.n, c.draw), []).append(video_scores(g))
    rows = pd.DataFrame([(info.name, *k, pd.concat(v).mean(), len(pd.concat(v))) for k, v in videos.items()],
                        columns="dataset method protocol N draw miou videos".split())
    return rows.groupby(["dataset", "method", "protocol", "N"]).agg(
        miou=("miou", "mean"), sd=("miou", "std"), videos=("videos", "first")).reset_index()


def baseline_rows(info: StudyDataset) -> pd.DataFrame:
    models: dict[str, list[pd.Series]] = {}
    for b in find_baselines(paths.BASELINES, info.name):
        with np.load(b.counts) as z:
            c, ids = z["confusion"].astype(float), z["frame_ids"].astype(str)
        tp = c.diagonal(axis1=1, axis2=2)
        union = c.sum(1) + c.sum(2) - tp
        with np.errstate(all="ignore"):
            iou = np.nanmean(np.where(union > 0, tp / union, np.nan), axis=1)
        models.setdefault(b.model, []).append(video_scores(pd.DataFrame({"frame_id": ids, "iou": iou})))
    rows = []
    for model, units in models.items():
        if len(info.splits) > 1:        # folds: disjoint videos, one mean
            rows.append((info.name, model, "supervised", -1, np.mean([pd.concat(units).mean()]), np.nan, sum(map(len, units))))
        else:                           # seeds: the same videos
            v = [x.mean() for x in units]
            rows.append((info.name, model, "supervised", -1, np.mean(v), np.std(v, ddof=1), len(units[0])))
    return pd.DataFrame(rows, columns="dataset method protocol N miou sd videos".split())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.REPORTS / "confronto_incise")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat([f(info) for info in study_datasets().values() for f in (insid3_rows, baseline_rows)])
    table.to_csv(out / "incise_metric.csv", index=False)
    few = table[table.N > 0]
    print((few.pivot_table(index=["dataset", "method", "protocol"], columns="N", values="miou") * 100).round(1).to_string())
    print((few[few.method == "insid3_crf"].pivot_table(index=["dataset", "protocol"], columns="N", values="sd") * 100).round(1).to_string(), "\n")
    print((table[table.N < 0].set_index(["dataset", "method"])[["miou", "sd"]] * 100).round(1).to_string())


if __name__ == "__main__":
    main()
