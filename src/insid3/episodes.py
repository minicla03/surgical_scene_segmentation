"""Episode loop of the COCO-20i jobs (``insid3_calibrate.py``, ``insid3_coco_eval.py``).

A job is a list of units of work, one output file each (a chunk of the calibration episodes, a fold of the
benchmark). Units already on disk are skipped, so rerunning the same command resumes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image

from src.insid3 import calibration as C
from src.insid3.bookkeeping import EXIT_INCOMPLETE, EXIT_NO_PROGRESS, atomic_save_npz
from src.insid3.run_identity import RunDirectory


@dataclass(frozen=True)
class Unit:
    label: str
    path: Path
    episodes: Callable[[], list[dict]]        # called only if the unit has to be computed


def load_image_and_mask(name: str, class_id: int):
    return Image.open(C.COCO_ROOT / name).convert("RGB"), C.read_class_mask(name, class_id)


def load_episode(episode: dict) -> tuple:
    """(reference image, reference mask, target image, target mask) of a 1-shot episode."""
    return (*load_image_and_mask(episode["reference"], episode["class_id"]),
            *load_image_and_mask(episode["target"], episode["class_id"]))


def stack(rows: Sequence[C.EpisodeResult], *names: str) -> dict[str, np.ndarray]:
    return {n: np.stack([getattr(r, n) for r in rows]) for n in names}


def run_units(units: Sequence[Unit], compute: Callable[[dict], C.EpisodeResult],
              arrays: Callable[[list, list[dict]], dict[str, np.ndarray]], run: RunDirectory, stop, log=print) -> int:
    """Compute the missing units; ``arrays(results, episodes)`` gives the content of a file. Returns 0 when
    every unit is done, otherwise the exit code of an interrupted job."""
    done = 0
    for unit in units:
        if run.has(unit.path):
            continue
        if stop.should_stop(done):
            log(f"stopping after {done} units")
            return EXIT_INCOMPLETE if done else EXIT_NO_PROGRESS
        t0 = time.perf_counter()
        episodes = unit.episodes()
        rows = [compute(ep) for ep in episodes]
        atomic_save_npz(unit.path, **arrays(rows, episodes), fingerprint_id=np.array(run.fp_id))
        done += 1
        dt = time.perf_counter() - t0
        log(f"{unit.label}: {len(rows)} episodes in {dt:.0f}s ({dt / len(rows):.2f}s each)")
    return 0


def check_official(fast, full_basis: torch.Tensor, grid: C.Grid, cell: tuple[int, int, int], episodes: list[dict],
                   refiner: str = "bilinear") -> dict:
    """One grid cell of ``run_episode`` against the official ``predict_mask`` with the same tau, s, alpha."""
    model = fast.model
    ti, si, ai = cell
    rank = grid.ranks(full_basis.shape[1])[si]
    same, diffs = 0, []
    for ep in episodes:
        ref_img, ref_mask, tgt_img, tgt_mask = load_episode(ep)
        res = C.run_episode(fast, full_basis, grid, ref_img, ref_mask, tgt_img, tgt_mask,
                            crf_cells=[cell] if refiner == "crf" else ())
        ours = res.crf[0] if refiner == "crf" else (res.inter[cell], res.union[cell])
        model.tau, model.merge_threshold = grid.taus[ti], grid.alphas[ai]
        model.positional_basis = full_basis[:, :rank].contiguous()
        ref, _ = fast.load_image(ref_img)
        tgt, _ = fast.load_image(tgt_img)
        old, model.mask_refiner = model.mask_refiner, refiner
        try:
            pred = model.predict_mask(ref, fast.load_mask(torch.from_numpy(ref_mask)), tgt)
        finally:
            model.mask_refiner = old
        gt = torch.nn.functional.interpolate(torch.from_numpy(tgt_mask)[None, None].float().to(model.device),
                                             size=pred.shape, mode="nearest")[0, 0] > 0.5
        i = int((pred & gt).sum())
        official, ours = [i, int(pred.sum()) + int(gt.sum()) - i], [int(x) for x in ours]
        same += official == ours
        if official != ours:
            diffs.append({"episode": ep["id"], "official": official, "ours": ours})
    return {"episodes": len(episodes), "identical": same, "differences": diffs}
