"""W&B monitoring of the runner jobs: progress, timing, probe fits. Metrics come from the evaluation."""
from __future__ import annotations

import json

import torch

from src.insid3.run_identity import RunDirectory, sanitize_id


def encoder_tags(fingerprint: dict) -> list[str]:
    """Tags of the encoder study: the encoder, and ``optimistic`` where its pretraining saw the dataset."""
    cfg = fingerprint["config"]
    if not cfg.get("encoder"):
        return []
    optimistic = cfg["dataset"] in fingerprint["encoder"]["config"]["optimistic_on"]
    return ["encoder_study", f"encoder_{cfg['encoder']}"] + (["optimistic"] if optimistic else [])


class RunMonitor:
    """One W&B run per run directory; a resumed job continues it (deterministic id). Silent if disabled."""

    def __init__(self, logger=None) -> None:
        self.logger = logger

    @classmethod
    def start(cls, cfg, benchmark_cfg, name: str, run: RunDirectory, n_targets: int) -> "RunMonitor":
        if not cfg.wandb.enabled:
            return cls()
        from src.utils.wandb_logging import WandbLogger  # noqa: PLC0415
        wcfg = benchmark_cfg.logging.wandb
        logger = WandbLogger(
            enabled=True, project=wcfg.project, entity=wcfg.entity, name=f"insid3-run-{name}", mode=cfg.wandb.mode,
            run_id=sanitize_id(f"insid3-run-{name}-{run.fp_id}"), resume="allow", job_type="insid3_inference",
            group=f"insid3-{cfg.dataset}",
            tags=["insid3", "insid3_inference", cfg.dataset, str(cfg.split), str(cfg.eval_split)]
            + encoder_tags(run.fingerprint),
            config={"dataset": cfg.dataset, "fold": cfg.split, "eval_split": cfg.eval_split, "run_dir": str(run.path),
                    "fingerprint_id": run.fp_id, "targets": n_targets, "fingerprint": run.fingerprint})
        if not logger.is_active:
            return cls()
        import wandb  # noqa: PLC0415
        wandb.define_metric("progress/targets_done")
        for key in ("progress/*", "time/*"):
            wandb.define_metric(key, step_metric="progress/targets_done")
        return cls(logger)

    def on_target(self, done: int, total: int, seconds: float) -> None:
        if self.logger is not None:
            self.logger.log({"progress/targets_done": done, "progress/fraction": done / total, "time/target_s": seconds},
                            commit=True)

    def log_setup(self, run: RunDirectory, reference_frames: int, encode_s: float, probes_s: float) -> None:
        if self.logger is None:
            return
        probes = json.loads((run.path / "probes_summary.json").read_text())
        self.logger.log({"setup/reference_frames": reference_frames, "setup/encode_s": encode_s,
                         "setup/probe_fit_s": probes_s, "setup/probe_fits": probes["fits"],
                         "setup/probes_not_converged": len(probes["not_converged"]),
                         "setup/probe_max_iterations": probes["iterations_max"]}, commit=True)

    def finish(self, code: int) -> None:
        if self.logger is None:
            return
        import wandb  # noqa: PLC0415
        wandb.run.summary.update({"exit_code": code, "status": {0: "done", 3: "incomplete", 4: "no_progress"}.get(code),
                                  "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30})
        self.logger.finish()
