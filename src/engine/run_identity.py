"""Name, W&B group / tags and checkpoint directory of a training run.

Every option that defines a separate experiment (classes trained, campaign tag, train
subsampling, K-fold fold, fixed literature split, training seed) adds a suffix to the checkpoint
directory, the W&B run name and group, and a W&B tag, so two different experiments never share
checkpoints (and never auto-resume from each other) or a W&B name.

The result is a pure function of the configuration: it is computed once, before anything else,
and the resume logic relies on it finding the same directory again. Any change here changes
where existing runs look for their checkpoints (see test/test_run_identity.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.utils.checkpoint import format_lr_str, sanitize_artifact_name

TRAINING_CLASSES = ("all", "evaluated")


@dataclass(frozen=True)
class RunIdentity:
    output_dir: str
    name: str
    group: str | None
    tags: list[str] = field(default_factory=list)
    # data.training_classes: "all" or "evaluated" (excluded classes ignored in the loss)
    training_classes: str = "all"
    kfold: bool = False
    fold_index: int | None = None


def _lr_tag(cfg: Any) -> str:
    return f"lr{format_lr_str(cfg.train.optimizer.lr)}"


def resolve_run_identity(cfg: Any, log: Any = print) -> RunIdentity:
    """Checkpoint directory, W&B name, group and tags of the run described by ``cfg``.

    ``cfg.output_dir`` is the base directory; ``cfg`` is not modified. ``log`` receives one line
    per suffix added (the console summary printed at the start of every run).
    """
    split_cfg = cfg.data.split
    kfold_enabled = split_cfg.strategy == "kfold"
    fold_index = int(split_cfg.get("fold_index", 0)) if kfold_enabled else None

    output_dir = str(cfg.output_dir)
    name = cfg.logging.experiment_name
    group = cfg.logging.wandb.get("group")
    tags = list(cfg.logging.tags)

    def add_suffix(suffix: str, *new_tags: str) -> None:
        nonlocal output_dir, name, group
        output_dir = f"{output_dir}/{suffix}"
        name = f"{name}_{suffix}"
        if group:
            group = f"{group}_{suffix}"
        tags.extend(new_tags)

    # Classes the model is TRAINED on (CholecSeg8k): "all" (13) or "evaluated" (the 9 of
    # Grammatikopoulou / de Jong: data.excluded_classes are ignored in the loss and never predicted).
    training_classes = str(cfg.data.get("training_classes", "all"))
    if training_classes not in TRAINING_CLASSES:
        raise ValueError(f"data.training_classes must be 'all' or 'evaluated', got '{training_classes}'.")
    if training_classes == "evaluated" and not cfg.data.get("excluded_classes"):
        raise ValueError("data.training_classes=evaluated needs data.excluded_classes.")
    if cfg.data.get("excluded_classes"):
        # only datasets with excluded classes (CholecSeg8k) get the suffix: the others keep their names
        n_trained = int(cfg.data.num_classes) - (
            len(cfg.data.excluded_classes) if training_classes == "evaluated" else 0
        )
        add_suffix(f"train{n_trained}cls", f"train_classes:{n_trained}")
    log(f"Classes : training on '{training_classes}' | tags: {tags}")

    # campaign tag: own checkpoint directory too, never overwrite (or auto-resume from) older runs
    run_tag = cfg.logging.get("run_tag")
    if run_tag:
        add_suffix(str(run_tag), f"run:{run_tag}")

    # Subsampled train set (added before the fold/seed suffixes, which build on it)
    sub_cfg = cfg.data.get("train_subsampling", None)
    sub_stride = int(sub_cfg.get("stride", 1)) if sub_cfg is not None else 1
    if sub_stride > 1:
        add_suffix(f"stride{sub_stride}", "subsampled", f"stride:{sub_stride}")

    if kfold_enabled:
        n_folds = int(split_cfg.get("n_folds", 4))
        if not 0 <= fold_index < n_folds:
            raise ValueError(f"data.split.fold_index must be in [0, {n_folds - 1}], got {fold_index}.")
        output_dir = f"{output_dir}/fold{fold_index}"
        # the learning rate is part of the name: LR sweeps must not share a group
        group = group or f"{name}_{_lr_tag(cfg)}_cv"
        name = f"{name}_{_lr_tag(cfg)}_fold{fold_index}"
        tags += ["kfold", f"fold:{fold_index}"]
        log(f"K-fold  : fold {fold_index}/{n_folds - 1} | run: {name} | group: {group}")

    # Fixed split from the literature (e.g. CholecSeg8k, Grammatikopoulou et al. test videos)
    if split_cfg.strategy == "fixed":
        fixed_name = str((split_cfg.get("fixed") or {}).get("name", "fixed"))
        output_dir = f"{output_dir}/{fixed_name}"
        name = f"{name}_{_lr_tag(cfg)}_{fixed_name}"
        tags += ["fixed_split", f"split:{fixed_name}"]
        log(f"Split   : fixed '{fixed_name}' | run: {name}")

    # Seed runs: fixed official split, variance estimated over training seeds
    if bool(cfg.experiment.get("seed_runs", False)):
        if kfold_enabled:
            raise ValueError("experiment.seed_runs cannot be combined with data.split.strategy=kfold.")
        seed = int(cfg.experiment.seed)
        output_dir = f"{output_dir}/seed{seed}"
        group = group or f"{name}_{_lr_tag(cfg)}_seeds"
        name = f"{name}_{_lr_tag(cfg)}_seed{seed}"
        tags += ["seeds", f"seed:{seed}"]
        log(f"Seeds   : seed {seed} | run: {name} | group: {group}")

    return RunIdentity(
        output_dir=output_dir,
        name=name,
        group=group,
        tags=tags,
        training_classes=training_classes,
        kfold=kfold_enabled,
        fold_index=fold_index,
    )


def artifact_base_name(cfg: Any, lr: float) -> str:
    """Base name of the W&B model artifacts of a run (``<name>_best`` / ``<name>_last``).

    Kept as it was when the runs were trained: dataset, model, LR, fold and seed only (not the
    training classes, campaign tag or stride, which live in the checkpoint directory).
    """
    name = f"{cfg.data.name}_{cfg.model.name}_lr_{format_lr_str(lr)}"
    split_cfg = (cfg.get("data") or {}).get("split") or {}
    if split_cfg.get("strategy") == "kfold":
        name += f"_fold{int(split_cfg.get('fold_index', 0))}"
    experiment_cfg = cfg.get("experiment") or {}
    if experiment_cfg.get("seed_runs"):
        name += f"_seed{int(experiment_cfg.get('seed', 0))}"
    return sanitize_artifact_name(name)
