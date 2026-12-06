"""Translate a ``data.split`` config into the keyword arguments of ``create_split``.

Training (``start_experiment.py``) and every script that must see exactly the same partition (the
INSID3 reference extraction, the class-area statistics) build the split through this function, so
the train / validation / test sets cannot drift apart between them.
"""
from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, OmegaConf


def create_split_kwargs(split_cfg: DictConfig, experiment_seed: int, fold_index: int | None = None) -> dict[str, Any]:
    """Keyword arguments for ``dataset.create_split`` from ``cfg.data.split``.

    ``experiment_seed`` is only used by the ``percentage`` strategy when ``split.seed`` is unset.
    ``fold_index`` overrides ``split.fold_index`` for the ``kfold`` strategy.
    """
    kwargs: dict[str, Any] = {
        "strategy": split_cfg.strategy,
        "group_by": split_cfg.group_by,
    }

    if split_cfg.strategy == "percentage":
        kwargs.update({
            "train_ratio": split_cfg.train_ratio,
            "val_ratio": split_cfg.val_ratio,
            "test_ratio": split_cfg.test_ratio,
            "seed": split_cfg.get("seed", experiment_seed),
            "stratified": split_cfg.get("stratified", False),
        })

    elif split_cfg.strategy == "fixed":
        kwargs["fixed"] = OmegaConf.to_container(split_cfg.fixed, resolve=True)

    elif split_cfg.strategy == "kfold":
        kwargs.update({
            "n_folds": split_cfg.get("n_folds", 4),
            "fold_index": int(split_cfg.get("fold_index", 0)) if fold_index is None else int(fold_index),
            "test_ratio": split_cfg.get("test_ratio", 0.0),
            # fixed split seed (NOT the training seed): all folds must share the same partition
            "seed": split_cfg.get("seed", 42),
            "balance": split_cfg.get("balance", True),
            "n_restarts": split_cfg.get("n_restarts", 30),
            "balance_min_pixel_pct": split_cfg.get("balance_min_pixel_pct", 1.0),
            # optional (src/datasets/kfold.py): only passed when set, so datasets whose
            # create_split does not know them keep working
            **{
                key: OmegaConf.to_container(split_cfg[key], resolve=True)
                for key in ("pin_exempt_classes", "inner_validation")
                if split_cfg.get(key) is not None
            },
        })

    elif split_cfg.strategy == "official" and split_cfg.get("validation") is not None:
        # official train / test without a validation (SAR-RARP50): carved out of train
        kwargs["validation"] = OmegaConf.to_container(split_cfg.validation, resolve=True)

    return kwargs


def allows_no_validation(split_cfg: DictConfig) -> bool:
    """A fixed split may declare ``validation: null`` (published protocol without validation)."""
    fixed_cfg = (split_cfg.get("fixed") or {}) if split_cfg.strategy == "fixed" else {}
    return "validation" in fixed_cfg and fixed_cfg["validation"] is None
