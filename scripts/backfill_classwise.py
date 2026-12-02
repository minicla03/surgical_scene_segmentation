"""Add final/<tag>/{dice,iou}_classwise to W&B runs that were logged without them.

Same definition as MetricManager._classwise_macro: mean of the per-class values already in
final/<tag>_per_class/<metric>/<class>, ignoring the N/A (NaN) classes. No inference needed.

    python scripts/backfill_classwise.py            # dry run: prints the values, writes nothing
    python scripts/backfill_classwise.py --apply    # writes the missing keys to the run summaries

Existing keys are never overwritten.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict

import wandb

PROJECT = "mininnoclaudio-unimore/surgical_scene_segmentation"
DATASETS = ("dsad", "sarrarp50")
TAGS = ("best", "last", "test_best", "test_last")
METRICS = ("dice", "iou")


def missing_classwise(summary: dict) -> tuple[dict[str, float], list[str]]:
    """(new keys -> value, warnings) for one run."""
    new, warnings = {}, []
    for tag in TAGS:
        for metric in METRICS:
            key = f"final/{tag}/{metric}_classwise"
            prefix = f"final/{tag}_per_class/{metric}/"
            if key in summary:
                continue
            values = [float(v) for k, v in summary.items() if k.startswith(prefix) and v is not None]
            values = [v for v in values if not math.isnan(v)]
            if not values:
                warnings.append(f"no per-class values for {key}")
                continue
            new[key] = sum(values) / len(values)
    return new, warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="write to W&B (default: dry run)")
    args = parser.parse_args()

    api = wandb.Api(timeout=60)
    counts: dict[str, int] = defaultdict(int)
    for run in api.runs(PROJECT):
        dataset = run.name.split("_")[0]
        if dataset not in DATASETS:
            continue
        summary = dict(run.summary)
        if not any(k.startswith("final/") for k in summary):
            counts["no final metrics (skipped)"] += 1
            continue
        if "final/test_best/dice" not in summary:  # old runs evaluated without a test set
            counts["no test metrics (skipped)"] += 1
            continue
        new, warnings = missing_classwise(summary)
        for warning in warnings:
            print(f"  ! {run.name} ({run.id}): {warning}")
        if not new:
            counts["nothing to add"] += 1
            continue
        shown = new.get("final/test_best/dice_classwise", float("nan"))
        print(f"{run.name} ({run.id}, {run.state}): {len(new)} keys | "
              f"test_best dice {summary.get('final/test_best/dice', float('nan')):.4f} "
              f"-> dice_classwise {shown:.4f}")
        counts["updated" if args.apply else "to update"] += 1
        if args.apply:
            for key, value in new.items():
                run.summary[key] = value
            run.summary.update()
    print(dict(counts))


if __name__ == "__main__":
    main()
