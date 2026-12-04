"""Builders shared by the training entry point and the re-evaluation scripts.

Every object that depends only on the configuration (split, data loaders, metric manager, loss)
is built here, so a checkpoint re-evaluated by a script sees exactly the split, transforms and
metrics of its training run.
"""
from __future__ import annotations

from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.engine.evaluation import check_split
from src.metrics.metric_manager import MetricManager
from src.utils.repro import seed_worker


# ----------------------------------------------------------------------
# Split
# ----------------------------------------------------------------------
def split_kwargs(cfg: Any, fold_index: int | None = None) -> dict[str, Any]:
    """Arguments of ``dataset.create_split`` for ``cfg.data.split``."""
    split_cfg = cfg.data.split
    kwargs: dict[str, Any] = {"strategy": split_cfg.strategy, "group_by": split_cfg.group_by}

    if split_cfg.strategy == "percentage":
        kwargs.update({
            "train_ratio": split_cfg.train_ratio,
            "val_ratio": split_cfg.val_ratio,
            "test_ratio": split_cfg.test_ratio,
            "seed": split_cfg.get("seed", cfg.experiment.seed),
            "stratified": split_cfg.get("stratified", False),
        })

    elif split_cfg.strategy == "fixed":
        kwargs["fixed"] = OmegaConf.to_container(split_cfg.fixed, resolve=True)

    elif split_cfg.strategy == "kfold":
        if fold_index is None:
            fold_index = int(split_cfg.get("fold_index", 0))
        kwargs.update({
            "n_folds": split_cfg.get("n_folds", 4),
            "fold_index": fold_index,
            "test_ratio": split_cfg.get("test_ratio", 0.0),
            # fixed split seed (NOT the training seed): all folds must share the same partition
            "seed": split_cfg.get("seed", 42),
            "balance": split_cfg.get("balance", True),
            "n_restarts": split_cfg.get("n_restarts", 30),
            "balance_min_pixel_pct": split_cfg.get("balance_min_pixel_pct", 1.0),
            "pin_exempt_classes": _container(split_cfg.get("pin_exempt_classes")),
            "inner_validation": _container(split_cfg.get("inner_validation")),
        })

    elif split_cfg.strategy == "official" and split_cfg.get("validation") is not None:
        # official train / test without a validation (SAR-RARP50): carved out of train
        kwargs["validation"] = OmegaConf.to_container(split_cfg.validation, resolve=True)

    return kwargs


def _container(value: Any) -> Any:
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def allows_no_validation(cfg: Any) -> bool:
    """A fixed split may declare ``validation: null`` (published protocol without validation)."""
    split_cfg = cfg.data.split
    fixed_cfg = (split_cfg.get("fixed") or {}) if split_cfg.strategy == "fixed" else {}
    return "validation" in fixed_cfg and fixed_cfg["validation"] is None


def create_splits(
    cfg: Any, dataset: Any, fold_index: int | None = None
) -> tuple[Subset | None, Subset | None, Subset | None]:
    """Train / validation / test subsets, checked for leakage, train subsampled if requested.

    Fails before any GPU time is spent: every experiment needs a held-out test set, and the
    three sets must not share frames or groups (videos / surgeries).
    """
    train, validation, test = dataset.create_split(**split_kwargs(cfg, fold_index))
    check_split(dataset, train, validation, test, group_by=cfg.data.split.group_by,
                allow_no_validation=allows_no_validation(cfg))

    # optional temporal subsampling of the TRAIN set only (val/test untouched)
    sub_cfg = cfg.data.get("train_subsampling", None)
    if sub_cfg is not None and int(sub_cfg.get("stride", 1)) > 1:
        from src.datasets.subsampling import subsample_train

        train = subsample_train(
            dataset, train,
            stride=int(sub_cfg.stride),
            group_key=sub_cfg.get("group_key", "clip"),
            offset=int(sub_cfg.get("offset", 0)),
        )
    return train, validation, test


# ----------------------------------------------------------------------
# Data loaders
# ----------------------------------------------------------------------
def build_loader(
    dataset: Any, cfg: Any, shuffle: bool, generator: torch.Generator | None = None
) -> DataLoader:
    """DataLoader with the batch size and worker settings of ``cfg.train``."""
    num_workers = int(cfg.train.get("num_workers", 0))
    kwargs: dict[str, Any] = {
        "batch_size": cfg.train.batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": bool(cfg.train.get("pin_memory", True)),
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(cfg.train.get("persistent_workers", True))
        # forked workers segfault once CUDA / W&B threads exist
        kwargs["multiprocessing_context"] = cfg.train.get("multiprocessing_context", "spawn")
    return DataLoader(dataset, **kwargs)


# ----------------------------------------------------------------------
# Classes, metrics, loss
# ----------------------------------------------------------------------
def class_ids(cfg_names: Any, dataset: Any, option: str) -> list[int]:
    """Class names of a config option -> class ids, failing on unknown names."""
    names = list(cfg_names or [])
    unknown = [n for n in names if n not in dataset.CLASS_NAMES]
    if unknown:
        raise ValueError(f"{option}: unknown classes {unknown}. Known: {dataset.CLASS_NAMES}")
    return [dataset.CLASS_NAMES.index(n) for n in names]


def excluded_class_ids(cfg: Any, dataset: Any) -> list[int]:
    """Classes left out of the evaluation (N/A, ground-truth pixels ignored)."""
    return class_ids(cfg.data.get("excluded_classes"), dataset, "data.excluded_classes")


def build_metric_manager(
    cfg: Any,
    dataset: Any,
    transforms: Any,
    evaluable_classes: Any = None,
    excluded_classes: list[int] | None = None,
) -> MetricManager:
    """MetricManager with the metrics of ``cfg.evaluation`` and the dataset's classes.

    ``transforms`` (a TransformFactory) gives the padding region excluded from every metric.
    ``excluded_classes`` defaults to ``data.excluded_classes``.
    """
    if not hasattr(dataset, "CLASS_NAMES"):
        raise ValueError(f"CLASS_NAMES attribute is missing in dataset {cfg.data.name}")
    if excluded_classes is None:
        excluded_classes = excluded_class_ids(cfg, dataset)
    return MetricManager(
        metrics={name: instantiate(metric_cfg) for name, metric_cfg in cfg.evaluation.metrics.items()},
        num_classes=dataset.num_classes,
        dataset_name=cfg.data.name,
        class_names=dict(enumerate(dataset.CLASS_NAMES)),
        evaluable_classes=evaluable_classes,
        # padding added by the preprocessing never enters the metrics
        valid_region=transforms.valid_region(),
        excluded_classes=excluded_classes,
    )


def build_loss(cfg: Any, dataset: Any, model: Any, training_classes: str) -> tuple[Any, list[int]]:
    """Loss function and the classes ignored by the training.

    ``training_classes="evaluated"``: ``data.excluded_classes`` are ignored in the loss and never
    predicted. Mask2Former computes its own loss (the ignored pixels are left out of its
    targets); the other models use DiceFocalLoss with the ignored pixels removed.
    """
    loss_fn = instantiate(cfg.train.loss)
    if training_classes != "evaluated":
        return loss_fn, []

    ignored = [dataset.CLASS_NAMES.index(n) for n in cfg.data.excluded_classes]
    if not getattr(model, "is_mask2former", False):
        from src.engine.losses import IgnoreLabelDiceFocalLoss

        if not str(cfg.train.loss._target_).endswith("DiceFocalLoss"):
            raise ValueError("data.training_classes=evaluated supports only DiceFocalLoss.")
        loss_kwargs = {k: v for k, v in OmegaConf.to_container(cfg.train.loss, resolve=True).items()
                       if k != "_target_"}
        loss_fn = IgnoreLabelDiceFocalLoss(**loss_kwargs)
    return loss_fn, ignored
