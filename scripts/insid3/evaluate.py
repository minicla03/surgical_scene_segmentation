"""Evaluate a complete INSID3 run directory and log one W&B run per protocol (design doc 8.5, 8.7, 9).

    python scripts/insid3/evaluate.py RUN_DIR [--no-wandb] [--with-distance] [--device cuda]

Writes under RUN_DIR/eval/:
- ``results.json``: per cell and method, MetricManager metrics (benchmark protocol), paper protocol,
  coverage, diagnostics, conflicts, confusion matrix;
- ``image_counts.parquet``: per-image, per-class TP/FP/FN of the composed maps (bootstrap over videos);
- ``paper_counts.parquet``: per-image TP/FP/FN of the per-class binary predictions (paper protocol);
- ``diagnostics.parquet``, ``conflicts.parquet``, ``frames.parquet`` (frame -> video, clusters).

W&B (project and entity of configs/config.yaml): see ``src/insid3/wandb_eval.py``. ``--wandb-only`` logs an
evaluation already on disk without recomputing it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.insid3 import paths  # noqa: E402
from src.insid3.context import BenchmarkContext, load_manifest  # noqa: E402
from src.insid3.evaluation import evaluate_run, qualitative_frames, results_json  # noqa: E402
from src.insid3.results import load_eval  # noqa: E402
from src.insid3.wandb_eval import log_evaluation  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--manifest-dir", type=Path, default=paths.MANIFESTS)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--with-distance", action="store_true", help="also HD95/ASSD (slow)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--wandb-mode", default=None, help="override logging.wandb.mode (e.g. offline)")
    ap.add_argument("--wandb-only", action="store_true",
                    help="skip the evaluation: log to W&B the results already under RUN_DIR/eval")
    args = ap.parse_args()
    if args.wandb_only and args.no_wandb:
        raise SystemExit("--wandb-only and --no-wandb exclude each other")

    run_dir = args.run_dir.resolve()
    if not (run_dir / "DONE").exists():
        raise SystemExit(f"{run_dir}: run not complete (no DONE marker): refusing to evaluate a partial run")
    fingerprint = json.loads((run_dir / "fingerprint.json").read_text())
    layout = json.loads((run_dir / "layout.json").read_text())
    cfg = fingerprint["config"]
    manifest_path, manifest = load_manifest(args.manifest_dir, cfg["dataset"], cfg["split"],
                                            sha256=fingerprint["manifest_sha256"])
    context = BenchmarkContext.load(cfg["dataset"])
    groups = {f: context.group(f) for f in layout["targets"]}

    def read_gts(frames):
        return {f: torch.from_numpy(np.asarray(context.sample(f)["mask"]).astype(np.int64)) for f in frames}

    out = run_dir / "eval"
    if args.wandb_only:
        results, tables = load_eval(run_dir, layout)
        # only the fixed qualitative frames need their ground truth for the W&B logging
        gts = read_gts(qualitative_frames(layout["targets"], [groups[f] for f in layout["targets"]]))
        print(f"[eval] results read from {out}", flush=True)
    else:
        t0 = time.perf_counter()
        gts = read_gts(layout["targets"])
        print(f"[eval] {len(gts)} ground-truth masks read in {time.perf_counter() - t0:.0f}s", flush=True)
        out.mkdir(exist_ok=True)
        results, tables = evaluate_run(run_dir=run_dir, layout=layout, gts=gts, groups=groups, bcfg=context.cfg,
                                       device=args.device, with_distance=args.with_distance,
                                       log=lambda m: print(m, flush=True))
        (out / "results.json").write_text(json.dumps(results_json(results), indent=1))
        for key, df in tables.items():
            df.to_parquet(out / f"{key}.parquet", index=False)
        print(f"[eval] results written to {out}", flush=True)
    _print_headline(results)

    if not args.no_wandb:
        log_evaluation(results=results, tables=tables, layout=layout, fingerprint=fingerprint, run_dir=run_dir,
                       context=context, groups=groups, gts=gts, manifest=manifest, manifest_path=manifest_path,
                       mode=args.wandb_mode)
    return 0


def _print_headline(results) -> None:
    print("\ncell                         method            dice_classwise  dice_acc  paper_mIoU  queried")
    for r in results:
        print(f"{r.cell:<28} {r.method:<17} {r.metrics.get('dice_classwise', float('nan')):>14.4f} "
              f"{r.metrics.get('dice_acc', float('nan')):>9.4f} {100 * r.paper['miou']:>11.2f} {len(r.queried):>8}")


if __name__ == "__main__":
    sys.exit(main())
