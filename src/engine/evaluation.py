"""Checks on the split and final evaluation run after the training.

Every experiment has a held-out test set. The test set is never seen during the training: early
stopping and the choice of the best checkpoint use the validation set only. After the training,
validation and test are evaluated with the full metric set (HD95 included), first with the LAST
weights and then with the BEST checkpoint:

* validation -> ``final/last/*``, ``final/best/*``
* test       -> ``final/test_last/*``, ``final/test_best/*`` (+ qualitative table and confusion
  matrix: ``qualitative/test_<tag>``, ``test/<tag>/confusion_matrix``)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Sequence

from torch.utils.data import DataLoader, Subset

from src.utils.checkpoint import load_checkpoint_file


# ----------------------------------------------------------------------
# Split checks
# ----------------------------------------------------------------------
def _group_key(samples: Sequence[dict], group_by: str | None) -> str | None:
    """Sample key holding the split group ('video', 'surgery' -> 'surgery_id', ...)."""
    if not group_by or not samples:
        return None
    for key in (group_by, f"{group_by}_id"):
        if key in samples[0]:
            return key
    return None


def check_split(
    dataset: Any,
    train: Subset | None,
    validation: Subset | None,
    test: Subset | None,
    group_by: str | None = None,
    allow_no_validation: bool = False,
) -> None:
    """Fail fast (before any training) when the split cannot give a clean test result.

    * the test set must exist and be non-empty;
    * train / validation / test must not share frames;
    * they must not share groups (videos / surgeries), when the samples carry the group key:
      frames of the same video are near duplicates, so a shared group is leakage.
    """
    if test is None or len(test) == 0:
        raise ValueError(
            "The split has no test set. Every experiment must have a held-out test set, "
            "evaluated once after the training (never used for early stopping or for the best "
            "checkpoint). Use a split that defines one (e.g. data.split.test_ratio > 0 with "
            "strategy=kfold)."
        )
    if (validation is None or len(validation) == 0) and not allow_no_validation:
        raise ValueError("The split has no validation set: it is needed for early stopping.")

    splits = {"train": train, "validation": validation, "test": test}
    indices = {
        name: set(int(i) for i in subset.indices)
        for name, subset in splits.items()
        if isinstance(subset, Subset) and subset.dataset is dataset
    }
    for a, b in combinations(indices, 2):
        shared = indices[a] & indices[b]
        if shared:
            raise ValueError(f"{len(shared)} frames are both in {a} and in {b}.")

    samples = getattr(dataset, "samples", None)
    key = _group_key(samples, group_by)
    if key is None:
        print(
            f"[Split check] group key '{group_by}' not found in the samples: "
            "only the frame-level overlap was checked.",
            flush=True,
        )
        return

    groups = {name: {samples[i][key] for i in idx} for name, idx in indices.items()}
    for a, b in combinations(groups, 2):
        shared = groups[a] & groups[b]
        if shared:
            raise ValueError(
                f"Groups ('{key}') both in {a} and in {b}: {sorted(map(str, shared))}"
            )
    print(f"[Split check] train / validation / test are disjoint by '{key}'.", flush=True)


# ----------------------------------------------------------------------
# Final evaluation
# ----------------------------------------------------------------------
@dataclass
class EvalTarget:
    """A set evaluated after the training.

    ``prefix`` is prepended to the result keys ('' for validation, 'test_' for test).
    ``evaluable_classes`` is the class mask used for this set (None = every class with ground
    truth), e.g. in K-fold the validation fold mask and, for the test, the train-fold classes.
    """

    prefix: str
    name: str
    loader: DataLoader
    evaluable_classes: Sequence[bool] | None = None


def run_final_evaluation(
    trainer: Any,
    targets: Sequence[EvalTarget],
    best_checkpoint_path: str | Path,
    logger: Any | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Evaluate every target with the LAST weights, then with the BEST checkpoint.

    The model must hold the last weights when this is called (end of ``Trainer.fit``). When the
    best checkpoint file is missing, the ``best`` results are not produced: the last weights are
    never reported as best.

    Returns ``{<prefix><tag>_metrics: ..., <prefix><tag>_per_class: ...}`` for tag in
    (last, best), plus ``best_evaluated`` (bool).
    """
    metric_manager = trainer.metric_manager
    original_mask = metric_manager.evaluable_classes
    class_labels = getattr(trainer, "class_labels", {}) or {}
    epoch = max(int(getattr(trainer, "last_epoch", 0)), 1)
    results: dict[str, Any] = {}

    def evaluate(tag: str) -> None:
        for target in targets:
            log(f"Final evaluation ({tag} weights, {target.name} set, all metrics)...")
            metric_manager.set_evaluable_classes(target.evaluable_classes)
            loss, metrics, per_class, qualitative = trainer.validate(
                epoch, extra=True, loader=target.loader, desc=f"Final [{target.name}, {tag}]"
            )
            metrics["loss"] = loss
            results[f"{target.prefix}{tag}_metrics"] = metrics
            results[f"{target.prefix}{tag}_per_class"] = per_class
            if target.prefix == "test_" and logger is not None:
                logger.log_final_test_artifacts(tag, qualitative, class_labels)

    try:
        evaluate("last")

        best_path = Path(best_checkpoint_path)
        results["best_evaluated"] = best_path.is_file()
        if best_path.is_file():
            checkpoint = load_checkpoint_file(best_path)
            trainer.model.load_state_dict(checkpoint["model_state_dict"])
            log(f"Best checkpoint loaded from {best_path} (epoch {checkpoint.get('epoch', '?')}).")
            evaluate("best")
        else:
            log(f"Best checkpoint not found at {best_path}: no 'best' results are reported.")
    finally:
        metric_manager.set_evaluable_classes(original_mask)

    return results


# ----------------------------------------------------------------------
# Final results on disk
# ----------------------------------------------------------------------
# results key prefix -> name in the file (validation and test, best and last weights)
_FINAL_SETS = {"": "val", "test_": "test"}


def _json_safe(value: Any) -> Any:
    """NaN / inf -> None (strict JSON), numpy / torch scalars -> Python numbers."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (ValueError, RuntimeError):
            return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def save_final_results(
    results: dict[str, Any],
    path: str | Path,
    run_name: str | None = None,
) -> Path:
    """Write the final validation AND test results, with the epoch history, to a JSON file.

    W&B keeps them in the run summary (``final/...``); this file is the copy on disk, next to the
    checkpoints, so a run whose W&B sync fails still has its test result. Layout::

        {"run_name", "best_epoch", "last_epoch", "best_score", "stopped_early", "best_evaluated",
         "final": {"val_best" | "val_last" | "test_best" | "test_last":
                   {"metrics": {...}, "per_class": {...}}},
         "history": [per-epoch train / val metrics]}

    NaN (N/A classes or metrics) is written as null. Sets that were not evaluated (e.g. best
    weights missing) are absent.
    """
    final: dict[str, Any] = {}
    for prefix, set_name in _FINAL_SETS.items():
        for tag in ("best", "last"):
            metrics = results.get(f"{prefix}{tag}_metrics")
            if not metrics:
                continue
            final[f"{set_name}_{tag}"] = {
                "metrics": metrics,
                "per_class": results.get(f"{prefix}{tag}_per_class") or {},
            }

    payload = {
        "run_name": run_name,
        **{key: results.get(key) for key in
           ("best_epoch", "last_epoch", "best_score", "stopped_early", "best_evaluated")},
        "final": final,
        "history": results.get("history") or [],
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False))
    tmp.replace(path)
    return path
