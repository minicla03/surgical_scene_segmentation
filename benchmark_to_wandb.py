"""Manual (re-)upload of a finished benchmark run_dir to W&B.

NOT needed in the normal flow: benchmark_inference.py already updates W&B after every row.
Use it when the upload failed (no network, W&B down) or with --mode offline to check the output.

    python benchmark_to_wandb.py outputs/benchmark/latency_<jobid>              # same run id as the job
    python benchmark_to_wandb.py <run_dir> --run-id latency_<jobid>_reupload    # a new run
    python benchmark_to_wandb.py <run_dir> --mode offline
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from src.benchmark.wandb_logger import BenchmarkWandbLogger

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--mode", default=None, help="online / offline (default: configs/config.yaml)")
    parser.add_argument("--run-id", default=None, help="W&B run id (default: run_dir name)")
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    with open(run_dir / "results.json") as f:
        data = json.load(f)
    rows, raw = data["results"], data.get("raw_ms", {})
    if not rows:
        raise SystemExit(f"No results in {run_dir / 'results.json'}")

    wb_cfg = OmegaConf.load(ROOT / "configs" / "config.yaml").logging.wandb
    logger = BenchmarkWandbLogger(
        run_id=args.run_id or run_dir.name,
        bench=data.get("benchmark", {}),
        env_tag="reupload",
        environment=data.get("environments", {}),
        project=str(wb_cfg.project),
        entity=wb_cfg.get("entity"),
        mode=args.mode or wb_cfg.get("mode", "online"),
    )
    if not logger.enabled:
        raise SystemExit("W&B init failed (see the warning above).")
    for i, row in enumerate(rows):
        logger.log_result(row, raw.get(f"{row['dataset']}/{row['model_key']}", {}), rows[: i + 1])
    logger.log_files(run_dir)
    logger.finish()
    print(f"Uploaded {len(rows)} rows from {run_dir}", flush=True)


if __name__ == "__main__":
    main()
