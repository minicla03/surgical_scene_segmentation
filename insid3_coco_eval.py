"""COCO-20i benchmark (val, 4 folds x 1000 official episodes) of INSID3 with one encoder: the paper's Tab. 8.

Two configurations per encoder, scored on the same episodes:
- ``calibrated``: the best cell of the encoder's COCO-20i training-split calibration (insid3_calibrate.py);
- ``paper``: the paper's Tab. 6 values, tau 0.6, alpha 0.2, s = 500 / 1024 of the basis columns
  (500 for DINOv3-L, as the paper; the same fraction for the other encoders).
Masks, metric and RNG are the official ones (see src/insid3/coco_benchmark.py); TF32 is on as in
``inference_segmentation.py``. One file per fold; rerunning the same command resumes.

    python insid3_coco_eval.py encoder=dinov3_l configs=[paper] check_official=20    # sanity: paper 57.6
    python insid3_coco_eval.py encoder=surgenetxl_b                                   # both configurations
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from insid3_calibrate import check_official, load_image_and_mask  # noqa: E402
from src.insid3 import calibration as C  # noqa: E402
from src.insid3 import coco_benchmark as B  # noqa: E402
from src.insid3 import encoders as E  # noqa: E402
from src.insid3.fast import INSID3_ROOT, FastINSID3  # noqa: E402
from src.insid3.runner import (EXIT_INCOMPLETE, EXIT_NO_PROGRESS, StopFlag, atomic_save_npz,  # noqa: E402
                               atomic_write_text, code_hash, fingerprint_id, git_commit, sha256_file)

EVAL_VERSION = 1
DEFAULTS = {
    "encoder": "dinov3_l",
    "out_root": "/work/tesi_cmininno/insid3/coco_val",
    "calib_root": "/work/tesi_cmininno/insid3/calibration",
    "calib_grid": "ext",                 # the calibration run to take the calibrated cell from
    "configs": ["calibrated", "paper"],
    "folds": [0, 1, 2, 3],
    "seed": 0, "episodes": 1000, "image_size": 1024,
    "check_official": 0,                 # paper cell vs predict_mask on the first K episodes of the first fold
    "stop_after": None,
}
NOT_IN_FINGERPRINT = ("out_root", "calib_root", "stop_after", "check_official", "folds")
CODE_FILES = ("src/insid3/calibration.py", "src/insid3/coco_benchmark.py", "src/insid3/encoders.py",
              "src/insid3/fast.py", "insid3_coco_eval.py")
PAPER = {"tau": 0.6, "s_frac": 500 / 1024, "alpha": 0.2}


def calibrated_cell(calib_root: Path, encoder: str, grid_name: str) -> tuple[dict, str]:
    """Best cell of the finished calibration of ``encoder`` on grid ``grid_name`` (exactly one run)."""
    want = C.GRIDS[grid_name].describe()
    runs = []
    for d in sorted((calib_root / encoder).glob("*")):
        fp = d / "fingerprint.json"
        if (d / "DONE").exists() and fp.exists() and json.loads(fp.read_text())["grid"] == want:
            runs.append(d)
    if len(runs) != 1:
        raise RuntimeError(f"{encoder}: {len(runs)} finished calibrations on grid {grid_name}: {runs}")
    best = json.loads((runs[0] / "selection.json").read_text())["best"]
    return {k: best[k] for k in ("tau", "s_frac", "alpha")}, str(runs[0])


def main() -> int:
    torch.backends.cudnn.deterministic = True             # as inference_segmentation.py
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = OmegaConf.merge(OmegaConf.create(DEFAULTS), OmegaConf.from_cli(sys.argv[1:]))
    spec = E.ENCODERS[cfg.encoder]
    cells, calib_run = {}, None
    for name in cfg.configs:
        if name == "paper":
            cells[name] = dict(PAPER)
        elif name == "calibrated":
            cells[name], calib_run = calibrated_cell(Path(cfg.calib_root), cfg.encoder, cfg.calib_grid)
        else:
            raise ValueError(f"unknown configuration {name}")
    grid = C.Grid(taus=tuple(sorted({c["tau"] for c in cells.values()})),
                  s_fracs=tuple(sorted({c["s_frac"] for c in cells.values()})),
                  alphas=tuple(sorted({c["alpha"] for c in cells.values()})))

    fp_cfg = {k: v for k, v in OmegaConf.to_container(cfg, resolve=True).items() if k not in NOT_IN_FINGERPRINT}
    fingerprint = {
        "eval_version": EVAL_VERSION, "config": fp_cfg, "cells": cells, "calibration_run": calib_run,
        "grid": grid.describe(), "encoder": spec.describe(), "weights_bytes": spec.weights.stat().st_size,
        "code": {f: sha256_file(ROOT / f) for f in CODE_FILES}, "insid3_code": code_hash(INSID3_ROOT),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    fp = fingerprint_id(fingerprint)
    run_dir = Path(cfg.out_root) / cfg.encoder / fp
    run_dir.mkdir(parents=True, exist_ok=True)
    fp_path = run_dir / "fingerprint.json"
    if fp_path.exists() and json.loads(fp_path.read_text()) != json.loads(json.dumps(fingerprint, default=str)):
        raise RuntimeError(f"{fp_path} holds another configuration")
    atomic_write_text(fp_path, json.dumps(fingerprint, indent=1, default=str))
    print(f"[coco-val] {cfg.encoder}: run dir {run_dir}; commit {git_commit(ROOT)}", flush=True)
    print(f"[coco-val] cells {json.dumps(cells)}", flush=True)

    folds = [int(f) for f in cfg.folds]
    todo = [f for f in folds if not (run_dir / f"fold{f}.npz").exists()]
    if todo:
        model = C.build_model(cfg.encoder, image_size=int(cfg.image_size))
        full_basis = model.positional_basis.clone()
        fast = FastINSID3(model)
        if int(cfg.check_official) and "paper" in cells:
            eps = B.official_episodes(todo[0], seed=int(cfg.seed), n=int(cfg.check_official))
            res = check_official(fast, full_basis, grid, eps, int(cfg.check_official))
            atomic_write_text(run_dir / "check_official.json", json.dumps(res, indent=1))
            print(f"[coco-val] official check: {res['identical']}/{res['episodes']} identical", flush=True)
        stop = StopFlag(stop_after=cfg.stop_after)
        done_now = 0
        for f in todo:
            if stop.should_stop(done_now):
                print(f"[coco-val] stopping after {done_now} folds", flush=True)
                return EXIT_INCOMPLETE if done_now else EXIT_NO_PROGRESS
            t0 = time.perf_counter()
            eps = B.official_episodes(f, seed=int(cfg.seed), n=int(cfg.episodes))
            rows = []
            for ep in eps:
                ref_img, ref_mask = load_image_and_mask(ep["reference"], ep["class_id"])
                tgt_img, tgt_mask = load_image_and_mask(ep["target"], ep["class_id"])
                rows.append(C.run_episode(fast, full_basis, grid, ref_img, ref_mask, tgt_img, tgt_mask))
            atomic_save_npz(run_dir / f"fold{f}.npz", inter=np.stack([r.inter for r in rows]),
                            union=np.stack([r.union for r in rows]),
                            num_clusters=np.stack([r.num_clusters for r in rows]),
                            candidates=np.stack([r.candidates for r in rows]),
                            class_ids=np.array([ep["class_id"] for ep in eps]),
                            targets=np.array([ep["target"] for ep in eps]),
                            references=np.array([ep["reference"] for ep in eps]),
                            fingerprint_id=np.array(fp))
            done_now += 1
            dt = time.perf_counter() - t0
            print(f"[coco-val] fold {f}: {len(eps)} episodes in {dt:.0f}s ({dt / len(eps):.2f}s each)", flush=True)

    if any(not (run_dir / f"fold{f}.npz").exists() for f in range(B.N_FOLDS)):
        print("[coco-val] not all four folds done: no summary", flush=True)
        return 0 if not todo else EXIT_INCOMPLETE
    results = {"encoder": cfg.encoder, "cells": cells, "calibration_run": calib_run, "per_fold": {}, "miou": {}}
    for name, cell in cells.items():
        ti, si, ai = grid.taus.index(cell["tau"]), grid.s_fracs.index(cell["s_frac"]), grid.alphas.index(cell["alpha"])
        per_fold = []
        for f in range(B.N_FOLDS):
            with np.load(run_dir / f"fold{f}.npz") as d:
                m = C.class_miou(d["inter"][:, ti:ti + 1, si:si + 1, ai:ai + 1],
                                 d["union"][:, ti:ti + 1, si:si + 1, ai:ai + 1], d["class_ids"],
                                 B.fold_class_ids(f))
            per_fold.append(float(m.item()))
        results["per_fold"][name] = per_fold
        results["miou"][name] = float(np.mean(per_fold))
        rank = grid.ranks(full_basis_cols(spec, int(cfg.image_size)))[si]
        print(f"[coco-val] {name} (tau={cell['tau']} s={rank} alpha={cell['alpha']}): "
              f"mIoU {results['miou'][name]:.2f}; folds {', '.join(f'{x:.1f}' for x in per_fold)}", flush=True)
    C.save_json(run_dir / "results.json", results)
    atomic_write_text(run_dir / "DONE", json.dumps({"fingerprint_id": fp}))
    return 0


def full_basis_cols(spec, image_size: int) -> int:
    return min(spec.channels, (image_size // spec.stride) ** 2)


if __name__ == "__main__":
    sys.exit(main())
