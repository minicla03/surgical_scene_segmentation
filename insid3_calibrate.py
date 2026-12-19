"""Calibration of the INSID3 hyperparameters for one encoder on COCO-20i (design doc 10.2).

One invocation = one encoder; rerunning the same command resumes it (chunks already written are
skipped). Exit codes as the runner: 0 done, 3 stopped (SIGUSR1) after progress, 4 stopped without.
Options: configs/insid3/calibration.yaml.

    python insid3_calibrate.py encoder=dinov3_l
    python insid3_calibrate.py encoder=dinov3_l limit=40 check_official=20 tag=pilot   # pilot
    python insid3_calibrate.py encoder=dinov3_l select_only=true                          # selection
    python insid3_calibrate.py encoder=dinov3_l grid=v1                                   # first grid (2026-12-08)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from src.insid3 import calibration as C
from src.insid3 import encoders as E
from src.insid3 import episodes as EP
from src.insid3.bookkeeping import EXIT_INCOMPLETE, StopFlag, atomic_write_text, git_commit
from src.insid3.fast import FastINSID3
from src.insid3.model_factory import build_calibration_model
from src.insid3.params import PAPER_CELL, basis_columns, load_config
from src.insid3.paths import REPO_ROOT
from src.insid3.run_identity import RunDirectory, coco_fingerprint

CALIBRATION_VERSION = 1
NOT_IN_FINGERPRINT = ("out_root", "chunk", "stop_after", "check_official", "select_only", "grid")


def log(message: str) -> None:
    print(f"[calib] {message}", flush=True)


def episodes_file(cfg) -> Path:
    path = Path(cfg.out_root) / f"episodes_k{cfg.k}_n{cfg.per_fold}_seed{cfg.seed}.json"
    eps = C.sample_episodes(C.trn_classwise(), k=int(cfg.k), per_fold=int(cfg.per_fold), seed=int(cfg.seed))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(eps))
    elif json.loads(path.read_text()) != json.loads(json.dumps(eps)):
        raise RuntimeError(f"{path} differs from the episodes drawn now")
    return path


def compute(cfg, spec, grid: C.Grid, columns: int, episodes: list[dict], run: RunDirectory) -> int:
    """Every missing chunk: all grid cells of its episodes."""
    model = build_calibration_model(cfg.encoder, image_size=int(cfg.image_size))
    full_basis = model.positional_basis.clone()
    if full_basis.shape != (spec.channels, columns):
        raise RuntimeError(f"positional basis {tuple(full_basis.shape)}: expected all its columns")
    fast = FastINSID3(model)
    if int(cfg.check_official):
        res = EP.check_official(fast, full_basis, grid, C.paper_cell(grid), episodes[:int(cfg.check_official)])
        atomic_write_text(run.path / "check_official.json", json.dumps(res, indent=1))
        log(f"official check: {res['identical']}/{res['episodes']} identical")

    chunk = int(cfg.chunk)
    units = [EP.Unit(f"chunk {s}", C.chunk_file(run.path, s), lambda s=s: episodes[s:s + chunk])
             for s in range(0, len(episodes), chunk)]
    return EP.run_units(
        units, lambda ep: C.run_episode(fast, full_basis, grid, *EP.load_episode(ep)),
        lambda rows, eps: {**EP.stack(rows, "inter", "union", "num_clusters", "candidates", "forward_fallback"),
                           "episode_ids": np.array([ep["id"] for ep in eps])},
        run, StopFlag(stop_after=cfg.stop_after), log=log)


def main() -> int:
    cfg = load_config("calibration", sys.argv[1:])
    spec = E.ENCODERS[cfg.encoder]
    grid = C.GRIDS[cfg.grid]
    columns = basis_columns(spec.channels, spec.stride, int(cfg.image_size))
    ep_path = episodes_file(cfg)
    eps_all = json.loads(ep_path.read_text())
    episodes = eps_all["episodes"][: cfg.limit] if cfg.limit else eps_all["episodes"]

    fingerprint = coco_fingerprint("calibration", OmegaConf.to_container(cfg, resolve=True), NOT_IN_FINGERPRINT, spec, grid,
                                   calibration_version=CALIBRATION_VERSION, episodes_file=ep_path.name)
    run = RunDirectory.under(Path(cfg.out_root), cfg.encoder + (f"_{cfg.tag}" if cfg.tag else ""), fingerprint)
    run.prepare("chunks")
    log(f"{cfg.encoder}: run dir {run.path}")
    log(f"repo commit {git_commit(REPO_ROOT)}; {len(episodes)} episodes; grid {grid.shape()}")

    if not cfg.select_only:
        code = compute(cfg, spec, grid, columns, episodes, run)
        if code:
            return code
    chunk = int(cfg.chunk)
    missing = [s for s in range(0, len(episodes), chunk) if not C.chunk_file(run.path, s).exists()]
    if missing:
        log(f"{len(missing)} chunks missing: no selection")
        return EXIT_INCOMPLETE

    inter, union = C.load_counts(run.path, episodes, chunk)
    sel = C.select(inter, union, np.array([ep["class_id"] for ep in episodes]), eps_all["folds"], grid)
    ti, si, ai = C.paper_cell(grid)
    sel["paper_defaults"] = {**PAPER_CELL, "miou": sel["miou_grid"][ti][si][ai]}
    sel["ranks"] = list(grid.ranks(columns))
    sel["grid"] = grid.describe()
    atomic_write_text(run.path / "selection.json", json.dumps(sel, indent=1))
    run.mark_done(episodes=len(episodes))
    b = sel["best"]
    log(f"best tau={b['tau']} s={b['s_frac']:.3f}C alpha={b['alpha']} mIoU={b['miou']:.2f} "
        f"(paper defaults {sel['paper_defaults']['miou']:.2f}); CV estimate {sel['cv_miou']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
