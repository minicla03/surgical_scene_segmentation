"""COCO-20i benchmark (val, 4 folds x 1000 official episodes) of INSID3 with one encoder: the paper's Tab. 8.

Two configurations per encoder, scored on the same episodes:
- ``calibrated``: the best cell of the encoder's COCO-20i training-split calibration (insid3_calibrate.py);
- ``paper``: the paper's Tab. 6 values, tau 0.6, alpha 0.2, s = 500 / 1024 of the basis columns
  (500 for DINOv3-L, as the paper; the same fraction for the other encoders).
Each configuration is scored twice: bilinear upsampling, and bilinear + CRF, the paper's pipeline ("we bilinearly
interpolate them to original resolution, and apply mask refinement with a CRF", Sec. 4): the paper's 57.6 on
COCO-20i is the CRF one. The calibration itself is bilinear (the CRF on every grid cell would cost too much).
Masks, metric and RNG are the official ones (see src/insid3/coco_benchmark.py); TF32 is on as in
``inference_segmentation.py``. One file per fold; rerunning the same command resumes.
Options: configs/insid3/coco_val.yaml.

    python insid3_coco_eval.py encoder=dinov3_l configs=[paper] check_official=20    # sanity: paper 57.6 (CRF)
    python insid3_coco_eval.py encoder=surgenetxl_b                                   # both configurations
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from src.insid3 import calibration as C
from src.insid3 import coco_benchmark as B
from src.insid3 import encoders as E
from src.insid3 import episodes as EP
from src.insid3.bookkeeping import EXIT_INCOMPLETE, StopFlag, atomic_write_text, git_commit
from src.insid3.fast import FastINSID3
from src.insid3.model_factory import build_calibration_model
from src.insid3.params import PAPER_CELL, basis_columns, load_config
from src.insid3.paths import REPO_ROOT
from src.insid3.run_identity import RunDirectory, coco_fingerprint

EVAL_VERSION = 2                         # 2: CRF scores of the configurations (2026-12-09)
NOT_IN_FINGERPRINT = ("out_root", "calib_root", "stop_after", "check_official", "folds")


def log(message: str) -> None:
    print(f"[coco-val] {message}", flush=True)


def as_inference_segmentation() -> None:
    """Backend flags of the official ``inference_segmentation.py``."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def evaluated_cells(cfg) -> tuple[dict[str, dict], str | None]:
    """{configuration: cell} and the calibration run the calibrated one comes from."""
    cells, calib_run = {}, None
    for name in cfg.configs:
        if name == "paper":
            cells[name] = dict(PAPER_CELL)
        elif name == "calibrated":
            run = C.finished_calibration(Path(cfg.calib_root), cfg.encoder, cfg.calib_grid)
            best = json.loads((run / "selection.json").read_text())["best"]
            cells[name], calib_run = {k: best[k] for k in PAPER_CELL}, str(run)
        else:
            raise ValueError(f"unknown configuration {name}")
    return cells, calib_run


def fold_file(run: RunDirectory, fold: int) -> Path:
    return run.path / f"fold{fold}.npz"


def compute(cfg, grid: C.Grid, cell_index: dict, crf_cells: list, todo: list[int], run: RunDirectory) -> int:
    model = build_calibration_model(cfg.encoder, image_size=int(cfg.image_size), crf_size=int(cfg.crf_size))
    full_basis = model.positional_basis.clone()
    fast = FastINSID3(model)
    if int(cfg.check_official) and "paper" in cell_index:
        eps = B.official_episodes(todo[0], seed=int(cfg.seed), n=int(cfg.check_official))
        for refiner, name in (("bilinear", "check_official"), ("crf", "check_official_crf")):
            res = EP.check_official(fast, full_basis, grid, cell_index["paper"], eps, refiner)
            atomic_write_text(run.path / f"{name}.json", json.dumps(res, indent=1))
            log(f"official check, {refiner}: {res['identical']}/{res['episodes']} identical")

    units = [EP.Unit(f"fold {f}", fold_file(run, f),
                     lambda f=f: B.official_episodes(f, seed=int(cfg.seed), n=int(cfg.episodes))) for f in todo]
    return EP.run_units(
        units, lambda ep: C.run_episode(fast, full_basis, grid, *EP.load_episode(ep), crf_cells=crf_cells),
        lambda rows, eps: {**EP.stack(rows, "inter", "union", "num_clusters", "candidates", "crf"),
                           "crf_cells": np.array(crf_cells),                   # crf: (E, len(crf_cells), 2)
                           "class_ids": np.array([ep["class_id"] for ep in eps]),
                           "targets": np.array([ep["target"] for ep in eps]),
                           "references": np.array([ep["reference"] for ep in eps])},
        run, StopFlag(stop_after=cfg.stop_after), log=log)


def summarise(cells: dict, cell_index: dict, crf_cells: list, ranks, run: RunDirectory) -> dict:
    """``miou`` / ``per_fold`` keyed "<configuration>/<refiner>" (crf: the paper's pipeline)."""
    out = {"per_fold": {}, "miou": {}}
    for name, cell in cells.items():
        ti, si, ai = cell_index[name]
        j = crf_cells.index(cell_index[name])
        per_fold = {"bilinear": [], "crf": []}
        for f in range(B.N_FOLDS):
            with np.load(fold_file(run, f)) as d:
                for refiner, inter, union in (("bilinear", d["inter"][:, ti, si, ai], d["union"][:, ti, si, ai]),
                                              ("crf", d["crf"][:, j, 0], d["crf"][:, j, 1])):
                    per_fold[refiner].append(float(C.class_miou(inter, union, d["class_ids"], B.fold_class_ids(f))))
        for refiner, pf in per_fold.items():
            key = f"{name}/{refiner}"
            out["per_fold"][key] = pf
            out["miou"][key] = float(np.mean(pf))
            log(f"{name} {refiner} (tau={cell['tau']} s={ranks[si]} alpha={cell['alpha']}): "
                f"mIoU {out['miou'][key]:.2f}; folds {', '.join(f'{x:.1f}' for x in pf)}")
    return out


def main() -> int:
    as_inference_segmentation()
    cfg = load_config("coco_val", sys.argv[1:])
    spec = E.ENCODERS[cfg.encoder]
    cells, calib_run = evaluated_cells(cfg)
    grid = C.Grid.of_cells(cells.values())
    cell_index = {name: grid.index(c) for name, c in cells.items()}
    crf_cells = sorted(set(cell_index.values()))           # one CRF pass per distinct cell

    fingerprint = coco_fingerprint("coco_val", OmegaConf.to_container(cfg, resolve=True), NOT_IN_FINGERPRINT, spec, grid,
                                   eval_version=EVAL_VERSION, cells=cells, calibration_run=calib_run)
    run = RunDirectory.under(Path(cfg.out_root), cfg.encoder, fingerprint)
    run.prepare()
    log(f"{cfg.encoder}: run dir {run.path}; commit {git_commit(REPO_ROOT)}")
    log(f"cells {json.dumps(cells)}")

    todo = [int(f) for f in cfg.folds if not fold_file(run, int(f)).exists()]
    if todo:
        code = compute(cfg, grid, cell_index, crf_cells, todo, run)
        if code:
            return code
    if any(not fold_file(run, f).exists() for f in range(B.N_FOLDS)):
        log("not all four folds done: no summary")
        return EXIT_INCOMPLETE if todo else 0
    ranks = grid.ranks(basis_columns(spec.channels, spec.stride, int(cfg.image_size)))
    results = {"encoder": cfg.encoder, "cells": cells, "calibration_run": calib_run,
               **summarise(cells, cell_index, crf_cells, ranks, run)}
    atomic_write_text(run.path / "results.json", json.dumps(results, indent=1))
    run.mark_done()
    return 0


if __name__ == "__main__":
    sys.exit(main())
