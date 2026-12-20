"""Class-area distributions of the INSID3 reference pools, to fix ``min_area``.

For every dataset and evaluation split (CholecSeg8k: the 4 folds; DSAD and SAR-RARP50: the
official split) the reference pool is the TRAIN set of the split as the benchmark builds it
(``create_split_kwargs``, so it is the same partition as training). For every evaluable class it
reports the distribution of the class's area fraction over the pool frames that contain it, and
how many frames and groups (videos / surgeries) stay eligible for candidate ``min_area`` values.

Area is a fraction of the frame. INSID3 resizes every frame to 1024x1024 and works on a 64x64
patch grid, so ``fraction * 4096`` is the area in patches regardless of the aspect ratio.

Usage (CPU only, run it through Slurm, not on the login node):
    python scripts/insid3/class_area_stats.py --out docs/reports/insid3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.validation import _resolve_group_key, compute_sample_counts, get_samples  # noqa: E402
from src.insid3.context import BenchmarkContext  # noqa: E402

PATCHES = 64 * 64
THRESHOLDS = [0.0005, 0.001, 0.0025, 0.005, 0.01]  # candidate min_area values (fraction of the frame)
QUANTILES = [0.01, 0.05, 0.10, 0.25, 0.50]


def analyse(dataset_name: str) -> pd.DataFrame:
    base = BenchmarkContext.load(dataset_name)
    samples = get_samples(base.dataset)
    group_key = _resolve_group_key(samples, str(base.cfg.data.split.group_by))  # DSAD: surgery_id
    counts = compute_sample_counts(base.dataset, range(len(samples)))  # every mask read once

    rows = []
    for split_name in base.split_names:
        pool = base.with_split(split_name).subsets["train"]
        for name in base.evaluable:      # the others are never queried as a concept, never get references
            c = base.class_ids[name]
            frac, groups = [], []
            for i in pool:
                pixels, ignored = counts[i]
                total = int(pixels.sum()) + int(ignored)
                if pixels[c] > 0:
                    frac.append(pixels[c] / total)
                    groups.append(samples[i][group_key])
            frac_a = np.asarray(frac, dtype=float)
            groups_a = np.asarray(groups, dtype=object)
            row = {"dataset": dataset_name, "split": split_name, "class": name,
                   "pool_frames": len(pool), "frames_with_class": len(frac_a),
                   "groups_with_class": len(set(groups))}
            for q in QUANTILES:
                v = float(np.quantile(frac_a, q)) if len(frac_a) else np.nan
                row[f"area_q{int(q * 100):02d}"] = v
                row[f"patches_q{int(q * 100):02d}"] = v * PATCHES
            for t in THRESHOLDS:
                keep = frac_a >= t
                row[f"frames_ge_{t}"] = int(keep.sum())
                row[f"groups_ge_{t}"] = len(set(groups_a[keep])) if len(frac_a) else 0
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=["cholec_seg8k", "dsad", "sarrarp50"])
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "reports" / "insid3")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = []
    for name in args.datasets:
        df = analyse(name)
        df.to_csv(args.out / f"{name}_class_area.csv", index=False)
        frames.append(df)
        print(f"[{name}] {len(df)} rows", flush=True)
    summary = pd.concat(frames)
    cols = ["dataset", "split", "class", "frames_with_class", "groups_with_class", "patches_q01", "patches_q05",
            "patches_q50"] + [f"groups_ge_{t}" for t in THRESHOLDS]
    with pd.option_context("display.max_rows", None, "display.width", 250, "display.precision", 1):
        print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()
