"""W&B logging of the latency benchmark, updated after every (dataset, model) row.

All the processes of one benchmark (one per Python environment, e.g. tesi_venv and the U-Mamba
conda env) share ONE run: same ``run_id`` (default: the run_dir name, latency_<slurm job id>),
opened with ``resume="allow"`` one process after the other.

Logged:
    benchmark/latency        table of all the rows finished so far (the thesis table)
    benchmark/latency_full   same rows, every column (pre/forward/post split, memory, weights, ...)
    benchmark/median_ms      bar chart of the median end-to-end latency
    raw/<dataset>/<model>    per-frame latencies of that row (total, pre, forward, post)
    summary                  <dataset>/<model>/{median_ms,p95_ms,fps_median,fps_p95}
    config                   benchmark config + environment of every process (environment_<tag>)
    artifact                 results.{csv,md,json} at the end of every process

W&B errors never stop the benchmark: a warning is printed and the results stay on disk
(re-upload with benchmark_to_wandb.py).
"""
from __future__ import annotations

import re
import traceback
from pathlib import Path
from typing import Any, Optional

MAIN_COLUMNS = [
    "dataset", "model", "median_ms", "p95_ms", "fps_median", "fps_p95",
    "params_M", "num_classes", "input_size", "native_size", "env", "gpu", "host",
]


def _warn(action: str) -> None:
    print(f"[wandb] WARNING: {action} failed, benchmark continues:\n{traceback.format_exc()}", flush=True)


def sanitize_run_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", value)


class BenchmarkWandbLogger:
    def __init__(
        self,
        run_id: str,
        bench: dict[str, Any],
        env_tag: str,
        environment: dict[str, Any],
        project: str,
        entity: Optional[str] = None,
        mode: str = "online",
    ):
        self.run = None
        try:
            import wandb

            self._wandb = wandb
            resolution = "x".join(map(str, bench.get("resolution", [])))
            self.run = wandb.init(
                id=sanitize_run_id(run_id),
                resume="allow",
                name=run_id,
                project=project,
                entity=entity,
                mode=mode,
                job_type="benchmark",
                group="latency_benchmark",
                tags=["benchmark", "latency", f"precision:{bench.get('precision')}", f"input:{resolution}"],
            )
            self.run.config.update(
                {"benchmark": bench, f"environment_{env_tag}": environment},
                allow_val_change=True,
            )
            print(f"[wandb] run {self.run.id} ({env_tag}): {self.run.url}", flush=True)
        except Exception:
            self.run = None
            _warn("wandb.init")

    @property
    def enabled(self) -> bool:
        return self.run is not None

    def log_result(self, row: dict[str, Any], raw_series: dict[str, list], all_rows: list[dict]) -> None:
        """Called when one (dataset, model) row is finished; all_rows = every row so far (all envs)."""
        if not self.enabled:
            return
        try:
            wandb = self._wandb
            full_columns = list(all_rows[0].keys())
            raw = wandb.Table(columns=["iter", "total_ms", "pre_ms", "forward_ms", "post_ms"])
            total = raw_series.get("total", [])
            for i, t in enumerate(total):
                raw.add_data(i, t, *[(raw_series.get(k) or [None] * len(total))[i]
                                     for k in ("pre", "forward", "post")])
            bars = wandb.Table(
                columns=["label", "median_ms"],
                data=[[f"{r['dataset']} / {r['model']}", r["median_ms"]] for r in all_rows],
            )
            self.run.log({
                "benchmark/latency": wandb.Table(
                    columns=MAIN_COLUMNS, data=[[r.get(c) for c in MAIN_COLUMNS] for r in all_rows]),
                "benchmark/latency_full": wandb.Table(
                    columns=full_columns, data=[[r.get(c) for c in full_columns] for r in all_rows]),
                "benchmark/median_ms": wandb.plot.bar(
                    bars, "label", "median_ms", title="Median end-to-end latency (ms), batch 1"),
                f"raw/{row['dataset']}/{row['model']}": raw,
            })
            for r in all_rows:
                for k in ("median_ms", "p95_ms", "fps_median", "fps_p95"):
                    self.run.summary[f"{r['dataset']}/{r['model']}/{k}"] = r[k]
        except Exception:
            _warn(f"logging {row.get('dataset')}/{row.get('model')}")

    def log_files(self, run_dir: Path) -> None:
        if not self.enabled:
            return
        try:
            artifact = self._wandb.Artifact(f"latency_benchmark_{sanitize_run_id(run_dir.name)}", type="benchmark")
            for name in ("results.csv", "results.md", "results.json"):
                if (run_dir / name).is_file():
                    artifact.add_file(str(run_dir / name))
            self.run.log_artifact(artifact)
        except Exception:
            _warn("artifact upload")

    def finish(self, exit_code: int = 0) -> None:
        if not self.enabled:
            return
        try:
            self.run.finish(exit_code=exit_code)
        except Exception:
            _warn("wandb.finish")
        self.run = None
