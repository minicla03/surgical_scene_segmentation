"""Work again on the frames of a finished run, with the run's own model, classes and references.

Used by the pipeline trace and by the diagnostics (``scripts/insid3/diagnostics/``). Nothing is written to the run.
Results equal those of the run only on its GPU model (``gpu`` in the fingerprint).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.insid3 import paths
from src.insid3.bookkeeping import jsonable
from src.insid3.context import BenchmarkContext, load_manifest
from src.insid3.fast import FastINSID3, TargetState
from src.insid3.masks import resize_labels, valid_mask
from src.insid3.model_factory import build_model
from src.insid3.params import Insid3Params, load_config
from src.insid3.protocols import Cell
from src.insid3.results import Run
from src.insid3.run_identity import RunDirectory
from src.insid3.runner import Runner


def fingerprint_of(run: Run) -> dict:
    return json.loads((run.path / "fingerprint.json").read_text())


def run_model(run: Run, mask_refiner: str = "crf", device: str = "cuda") -> FastINSID3:
    """The model of the run, built after the run's seed (the official positional basis depends on it)."""
    torch.manual_seed(int(run.config["seed"]))
    return FastINSID3(build_model(run.encoder, Insid3Params.from_config(run.config["insid3"]),
                                  mask_refiner=mask_refiner, device=device))


def run_context(run: Run, dataset: BenchmarkContext | None = None) -> BenchmarkContext:
    """The benchmark context of the run (``dataset``: the same dataset, already loaded), checked against its files."""
    context = (dataset or BenchmarkContext.load(run.config["dataset"])).with_split(run.split)
    if context.class_names != run.layout["class_names"] or sorted(context.excluded) != run.layout["excluded_classes"]:
        raise ValueError(f"{run.path}: classes differ from the run")
    if jsonable(context.split_kwargs) != fingerprint_of(run)["split_kwargs"]:
        raise ValueError(f"{run.path}: split arguments differ from the run")
    return context


def run_manifest(run: Run) -> dict:
    """The reference draws the run has used (with or without the N=5 addition), by content."""
    sha256 = fingerprint_of(run)["manifest_sha256"]
    for directory in (paths.MANIFESTS, paths.MANIFESTS_N5):
        try:
            return load_manifest(directory, run.config["dataset"], run.split, sha256=sha256)[1]
        except RuntimeError:
            continue
    raise RuntimeError(f"{run.path}: its manifest is neither in {paths.MANIFESTS} nor in {paths.MANIFESTS_N5}")


def run_references(run: Run, context: BenchmarkContext, fast: FastINSID3, cells: list[Cell],
                   targets: list[str] = ()) -> Runner:
    """A runner with the references of ``cells`` encoded as the run did (all the cells of the run: same batches)."""
    runner = Runner(fast=fast, context=context, manifest=run_manifest(run), cells=cells,
                    targets=[context.index_of[f] for f in targets], run=RunDirectory(Path("unused"), fingerprint_of(run)),
                    probe_cfg=run.config["probe"])
    runner.encode_references(batch_size=int(load_config("experiment").encode_batch))      # not in the fingerprint
    return runner


@dataclass
class Target:
    """A target frame: ground truth, evaluated pixels and encoded state."""

    sample: dict
    gt: torch.Tensor
    valid: torch.Tensor
    state: TargetState

    @property
    def native(self) -> tuple[int, int]:
        return tuple(self.gt.shape[-2:])


def load_target(context: BenchmarkContext, fast: FastINSID3, frame_id: str) -> Target:
    s = context.sample(frame_id)
    gt = torch.from_numpy(np.asarray(s["mask"]).astype(np.int64)).to(fast.model.device)
    image, orig = fast.load_image(Image.fromarray(s["image"]))
    if tuple(orig) != tuple(gt.shape[-2:]):
        raise ValueError(f"{frame_id}: image {orig} and mask {tuple(gt.shape)} sizes differ")
    return Target(s, gt, valid_mask(gt, len(context.class_names), context.excluded), fast.prepare_target(image, orig))


def spread_frames(frames: pd.DataFrame, count: int) -> pd.DataFrame:
    """About ``count`` rows of the ``frames`` table, evenly spaced in every video; 0 = all."""
    if not count:
        return frames
    per = -(-count // frames.group.nunique())
    return pd.concat([g.iloc[np.unique(np.linspace(0, len(g) - 1, min(per, len(g))).round().astype(int))]
                      for _, g in frames.groupby("group")])


# ---------------------------------------------------------------- ground truth on the patch grid
def coverage(mask: torch.Tensor, size: int, grid: int) -> torch.Tensor:
    """(grid, grid): share of every patch covered by a native mask, resized to ``size`` (nearest) as INSID3 does."""
    return F.avg_pool2d(F.interpolate(mask[None, None].float(), size=(size, size), mode="nearest"), size // grid)[0, 0]


def restore(small: torch.Tensor, native: tuple[int, int], mode: str = "bilinear") -> torch.Tensor:
    """Patch mask -> native size: ``bilinear`` as the official ``upsample_mask`` (> 0.5), ``block`` = whole patches."""
    if mode not in ("bilinear", "block"):
        raise ValueError(f"unknown mode {mode}")
    options = {"mode": "nearest"} if mode == "block" else {"mode": "bilinear", "align_corners": False}
    return F.interpolate(small[None, None].float(), size=tuple(native), **options)[0, 0] > 0.5


def patch_classes(gt: torch.Tensor, valid: torch.Tensor, num_classes: int, size: int, grid: int) -> torch.Tensor:
    """(grid, grid) most frequent class of every patch; ``num_classes`` = mostly ignored pixels."""
    labels = resize_labels(torch.where(valid, gt, torch.full_like(gt, num_classes)), (size, size))
    one_hot = F.one_hot(labels, num_classes + 1).permute(2, 0, 1).float()
    return F.avg_pool2d(one_hot[None], size // grid)[0].argmax(dim=0)
