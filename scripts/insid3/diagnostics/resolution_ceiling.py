"""Ceiling of INSID3's resolution: IoU of a PERFECT mask on the patch grid (no model, CPU).

For every frame and class present: native ground truth -> 1024x1024 nearest (as INSID3) -> coverage of the class in
every patch -> patch mask (coverage >= threshold) -> back to the native size -> TP / FP / FN. Back with "bilinear"
(official upsample_mask, > 0.5) or "block" (whole patches). Paper metric: counts summed over the frames that contain
the class. Grids: 64 (INSID3 at 1024), 128 (as an input of 2048), 1024 (control on a few frames: only the loss of the
resize to 1024x1024 is left). The CRF is not simulated.

    python scripts/insid3/diagnostics/resolution_ceiling.py --dataset sarrarp50 --split official --out DIR \
        --eval-sets val:pilot test
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.context import BenchmarkContext  # noqa: E402
from src.insid3.masks import binary_counts, valid_mask  # noqa: E402
from src.insid3.protocols import Cell  # noqa: E402
from src.insid3.replay import coverage, restore, run_context  # noqa: E402
from src.insid3.results import find_runs, study_datasets  # noqa: E402

THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)
SIZE, GRIDS = 1024, (64, 128)
CONTEXT: BenchmarkContext       # set before the workers are forked


def frame_rows(job: tuple[str, str, bool]) -> list[tuple]:
    eval_set, frame, control = job
    gt = torch.from_numpy(np.asarray(CONTEXT.sample(frame)["mask"]).astype(np.int64))
    k = len(CONTEXT.class_names)
    valid = valid_mask(gt, k, CONTEXT.excluded)
    rows = []
    for c in range(1, k):
        g = (gt == c) & valid
        if not bool(g.any()):
            continue
        for grid in GRIDS + ((SIZE,) if control else ()):
            cov = coverage(g, SIZE, grid)
            for t in THRESHOLDS if grid < SIZE else (0.5,):
                small = cov >= t
                for mode in ("bilinear", "block"):
                    rows.append((eval_set, frame, c, grid, t, mode, int(small.sum()),
                                 *binary_counts(restore(small, tuple(gt.shape), mode), g, valid)))
    return rows


def check_pixels(counts: pd.DataFrame, runs: dict) -> None:
    """Same frames and same ground-truth pixels as the INSID3 runs."""
    for eval_set, run in runs.items():
        p = run.table("paper_counts", ["insid3_crf"])
        p = p[p.cell == Cell("per_class", 0, 1).key()]
        saved = (p.tp + p.fn).groupby(p.class_id).sum()
        t = counts[(counts.split == eval_set) & (counts.grid == GRIDS[0]) & (counts.thr == 0.5) & (counts["mode"] == "block")]
        mine = (t.tp + t.fn).groupby(t.class_id).sum().reindex(saved.index, fill_value=0)
        print("check, ground-truth pixels", eval_set,
              "OK" if (mine == saved).all() else f"DIFFERENT\n{pd.concat([mine, saved], axis=1)}")


def main() -> None:
    global CONTEXT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(study_datasets()))
    ap.add_argument("--split", required=True)
    ap.add_argument("--eval-sets", nargs="+", default=["test"], help="evaluated sets, with the run's tag if any: val:pilot")
    ap.add_argument("--control-frames", type=int, default=40, help="frames per set also measured at full resolution")
    ap.add_argument("--max-frames", type=int, default=0, help="first frames of every set; 0 = all")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    runs, jobs = {}, []
    for item in args.eval_sets:
        eval_set, _, tag = item.partition(":")
        runs[eval_set], = find_runs(paths.RUNS, args.dataset, eval_split=eval_set, tags=(tag or None,), splits=[args.split])
        frames = runs[eval_set].table("frames").frame_id.tolist()
        step = max(1, len(frames) // args.control_frames)
        jobs += [(eval_set, f, i % step == 0) for i, f in enumerate(frames[:args.max_frames or None])]
    CONTEXT = run_context(next(iter(runs.values())))
    CONTEXT.index_of                                            # computed once, before the fork
    print(len(jobs), "frames", flush=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        rows = [r for frame in pool.imap(frame_rows, jobs, chunksize=8) for r in frame]
    counts = pd.DataFrame(rows, columns="split frame_id class_id grid thr mode patches tp fp fn".split())
    counts.to_parquet(args.out / "counts.parquet")
    if not args.max_frames:
        check_pixels(counts, runs)
    ceiling = counts.groupby(["split", "class_id", "grid", "thr", "mode"])[["tp", "fp", "fn"]].sum()
    ceiling["iou"] = ceiling.tp / (ceiling.tp + ceiling.fp + ceiling.fn)
    ceiling = ceiling.reset_index()
    ceiling["cls"] = [CONTEXT.class_names[c] for c in ceiling.class_id]
    ceiling.to_csv(args.out / "ceiling.csv", index=False)
    pd.set_option("display.width", 220)
    for eval_set in runs:
        print(f"\n== {eval_set}")
        print(ceiling[ceiling.split == eval_set].pivot_table(index=["class_id", "cls"], columns=["grid", "mode", "thr"],
                                                             values="iou").round(3).to_string())


if __name__ == "__main__":
    main()
