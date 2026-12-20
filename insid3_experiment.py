"""Entry point of the INSID3 experiments (design doc sections 8-9; runner: src/insid3/runner.py).

One invocation = one (dataset, split, evaluated set). Rerunning the same command resumes it.
Exit codes: 0 all targets done, 3 (EXIT_INCOMPLETE) stopped before the end (walltime signal).
Options: configs/insid3/experiment.yaml; ``encoder=<name>`` for an encoder of the study.

    python insid3_experiment.py dataset=dsad split=official eval_split=test
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from src.insid3.bookkeeping import StopFlag, git_commit
from src.insid3.context import BenchmarkContext, load_manifest
from src.insid3.fast import FastINSID3
from src.insid3.model_factory import build_model
from src.insid3.params import Insid3Params, load_experiment_config
from src.insid3.paths import REPO_ROOT
from src.insid3.protocols import build_cells
from src.insid3.run_identity import RunDirectory, experiment_fingerprint, run_name
from src.insid3.runner import Runner
from src.insid3.wandb_run import RunMonitor


def log(message: str) -> None:
    print(f"[insid3] {message}", flush=True)


def main() -> int:
    cfg, encoder_cfg = load_experiment_config(sys.argv[1:])
    torch.manual_seed(int(cfg.seed))
    context = BenchmarkContext.load(cfg.dataset, cfg.split)
    targets = context.by_frame_id(context.evaluated_indices(cfg.eval_split))
    if cfg.limit_targets is not None:
        targets = targets[:int(cfg.limit_targets)]
    manifest_path, manifest = load_manifest(Path(cfg.manifest_dir), cfg.dataset, cfg.split,
                                            split_kwargs=context.split_kwargs)
    cells = build_cells(manifest, list(cfg.protocols), int(cfg.draws), list(cfg.n_list))

    resolved = OmegaConf.to_container(cfg, resolve=True)
    fingerprint = experiment_fingerprint(
        resolved, context, manifest_path,
        None if encoder_cfg is None else OmegaConf.to_container(encoder_cfg, resolve=True))
    name = run_name(resolved)
    run = RunDirectory.under(Path(cfg.out_root), name, fingerprint)
    log(f"run dir {run.path}")
    log(f"repo commit {git_commit(REPO_ROOT)}, INSID3 commit {fingerprint['insid3_commit']}")

    params = Insid3Params.from_config(cfg.insid3)
    log(f"encoder {cfg.get('encoder') or 'official DINOv3'}: {params}")
    fast = FastINSID3(build_model(cfg.get("encoder") or None, params))
    monitor = RunMonitor.start(cfg, context.cfg, name, run, len(targets))
    runner = Runner(fast=fast, context=context, manifest=manifest, cells=cells, targets=targets, run=run,
                    probe_cfg=resolved["probe"], log=lambda m: print(m, flush=True), on_target=monitor.on_target)
    stop = StopFlag(stop_after=cfg.stop_after)
    runner.prepare_run_dir()
    t0 = time.perf_counter()
    runner.encode_references(batch_size=int(cfg.encode_batch))
    t_encode = time.perf_counter() - t0
    log(f"references encoded in {t_encode:.0f}s, GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    t0 = time.perf_counter()
    runner.fit_probes()
    monitor.log_setup(run, len(runner.ref_pos), t_encode, time.perf_counter() - t0)
    code = runner.run(stop)
    log(f"exit {code}")
    monitor.finish(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
