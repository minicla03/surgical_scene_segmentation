"""Rebuild a trained run from its checkpoints, to evaluate it again.

The configuration saved in the checkpoint gives the dataset, the split, the transforms, the
model and the metrics, built with the same functions as the training (src/engine/builders.py),
so a re-evaluation sees exactly the data and preprocessing of the run. No optimizer, scheduler
or Trainer is created.

    run = load_run(run_dir, lr="1e-4", tags=("last", "best"))
    manager = run.metric_manager()
    for tag in run.tags:
        run.load_weights(tag)
        loss, metrics, per_class, _ = run.evaluator(manager).evaluate(run.loader("test"))
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.datasets.transformation.factory import TransformFactory
from src.datasets.transformation.transform_dataset import TransformDataset
from src.engine.builders import build_loader, build_loss, build_metric_manager, create_splits
from src.engine.evaluator import Evaluator
from src.metrics.metric_manager import MetricManager
from src.utils.checkpoint import load_checkpoint_file
from src.utils.repro import set_seed

SPLITS = ("train", "val", "test")


def find_checkpoints(run_dir: str | Path, lr: str, tags: Sequence[str]) -> dict[str, Path]:
    """``<tag>_*_lr_<lr>.pt`` of each tag in ``run_dir`` (exactly one file per tag)."""
    run_dir = Path(run_dir)
    paths = {}
    for tag in tags:
        found = sorted(run_dir.glob(f"{tag}_*_lr_{lr}.pt"))
        if len(found) != 1:
            raise FileNotFoundError(f"{run_dir}: expected one {tag}_*_lr_{lr}.pt, found {found}")
        paths[tag] = found[0]
    return paths


@dataclass
class LoadedRun:
    """A trained run rebuilt from its checkpoints (see ``load_run``)."""

    cfg: Any
    dataset: Any
    splits: dict[str, Subset | None]
    transforms: TransformFactory
    model: torch.nn.Module
    device: torch.device
    paths: dict[str, Path]
    _checkpoints: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    @property
    def tags(self) -> list[str]:
        return list(self.paths)

    @property
    def class_names(self) -> list[str]:
        return list(self.dataset.CLASS_NAMES)

    def checkpoint(self, tag: str) -> dict[str, Any]:
        """The checkpoint of ``tag`` (loaded once, on the CPU)."""
        if tag not in self._checkpoints:
            self._checkpoints[tag] = load_checkpoint_file(self.paths[tag])
        return self._checkpoints[tag]

    def load_weights(self, tag: str) -> dict[str, Any]:
        """Load the weights of ``tag`` into the model; returns the checkpoint."""
        checkpoint = self.checkpoint(tag)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint

    def subset(self, split: str) -> Subset:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got '{split}'")
        subset = self.splits[split]
        if subset is None:
            raise ValueError(f"The run has no {split} set.")
        return subset

    def samples(self, split: str) -> list[dict[str, Any]]:
        """Dataset samples of ``split``, in loader order."""
        return [self.dataset.samples[i] for i in self.subset(split).indices]

    def loader(self, split: str) -> DataLoader:
        """Unshuffled loader of ``split`` with the evaluation transforms of the run."""
        transform = (self.transforms.build_test_transform() if split == "test"
                     else self.transforms.build_val_transform())
        return build_loader(TransformDataset(self.subset(split), transform=transform),
                            self.cfg, shuffle=False)

    def metric_manager(self, **kwargs: Any) -> MetricManager:
        """MetricManager of the run (``kwargs``: see builders.build_metric_manager)."""
        return build_metric_manager(self.cfg, self.dataset, self.transforms, **kwargs)

    def evaluator(self, metric_manager: Any, qualitative: bool = False) -> Evaluator:
        """Evaluator of the run's model; ``qualitative`` enables the qualitative examples."""
        # same loss and ignored training classes as the training (data.training_classes)
        loss_fn, ignored = build_loss(self.cfg, self.dataset, self.model,
                                      str(self.cfg.data.get("training_classes", "all")))
        logging_cfg = self.cfg.get("logging") or {}
        return Evaluator(
            model=self.model,
            device=self.device,
            metric_manager=metric_manager,
            precision=str(self.cfg.train.get("precision", "32")),
            loss_fn=loss_fn,
            ignored_classes=ignored,
            qualitative_cfg=logging_cfg.get("qualitative", {}) if qualitative else None,
            seed=int(self.cfg.experiment.seed),
            num_classes=self.dataset.num_classes,
        )


def load_run(
    run_dir: str | Path,
    lr: str,
    tags: Sequence[str] = ("last", "best"),
    device: str | torch.device = "cuda",
    configure: Callable[[Any], None] | None = None,
    preloaded: dict[str, dict[str, Any]] | None = None,
) -> LoadedRun:
    """Rebuild the run whose checkpoints are in ``run_dir`` (learning rate ``lr``, e.g. "1e-4").

    The configuration is read from the ``best`` checkpoint (the first tag when ``best`` is not
    requested). ``configure(cfg)`` may change it before anything is built (e.g. enable
    ``evaluation.native_resolution``). K-fold runs get the split of their own fold.
    ``preloaded``: checkpoints already loaded by the caller, by tag (not read again).
    """
    paths = find_checkpoints(run_dir, lr, tags)
    config_tag = "best" if "best" in paths else next(iter(paths))
    checkpoints = dict(preloaded or {})
    if config_tag not in checkpoints:
        checkpoints[config_tag] = load_checkpoint_file(paths[config_tag])
    first = checkpoints[config_tag]
    cfg = OmegaConf.create(first["config"])
    OmegaConf.set_struct(cfg, False)
    if configure is not None:
        configure(cfg)

    set_seed(cfg.experiment.seed)
    dataset = instantiate(cfg.data.dataset)
    train, val, test = create_splits(cfg, dataset)
    model = instantiate(cfg.model.architecture).to(device)
    return LoadedRun(
        cfg=cfg,
        dataset=dataset,
        splits={"train": train, "val": val, "test": test},
        transforms=TransformFactory(cfg),
        model=model,
        device=torch.device(device),
        paths=paths,
        _checkpoints=checkpoints,
    )
