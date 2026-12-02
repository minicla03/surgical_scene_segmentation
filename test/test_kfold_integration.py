"""Integration pieces of the K-fold: NaN masking and create_split hooks.

The aggregation of fold / seed runs is tested in test_cv_summary.py (cv_summary.py).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from monai.metrics import DiceMetric

from src.datasets.cholecseg8k import CholecSeg8kDataset
from src.datasets.dsad_dataset import DSADDataset
from src.metrics.metric_manager import MetricManager


# ------------------------------------------------------------------
# MetricManager: non-evaluable classes -> NaN, excluded from the macro
# ------------------------------------------------------------------

def _manager(evaluable):
    return MetricManager(
        metrics={"dice": DiceMetric(include_background=True, reduction="mean")},
        num_classes=3,
        class_names={0: "bg", 1: "liver", 2: "rare"},
        evaluable_classes=evaluable,
    )


def _batch():
    target = torch.zeros(2, 4, 4, dtype=torch.long)
    target[:, :2, :2] = 1
    target[0, 3, 3] = 2           # class 2 present in the ground truth
    prediction = target.clone()
    prediction[0, 3, 3] = 0       # ...but never predicted: Dice 0 for that class
    return prediction, target


def test_non_evaluable_class_is_nan_and_excluded_from_macro():
    pred, target = _batch()

    full = _manager(None)
    full.update(pred, target)
    macro_full = full.compute()["dice"]

    masked = _manager([True, True, False])
    masked.update(pred, target)
    per_class = masked.compute_per_class()
    macro_masked = masked.compute()["dice"]

    assert math.isnan(per_class["dice_class_rare"])
    expected = (per_class["dice_class_bg"] + per_class["dice_class_liver"]) / 2
    assert macro_masked == pytest.approx(expected)  # only bg and liver count
    assert macro_full < macro_masked                # the unmasked macro is dragged down by class 2


def test_class_absent_from_ground_truth_is_nan():
    manager = _manager(None)
    target = torch.zeros(1, 4, 4, dtype=torch.long)
    manager.update(target.clone(), target)
    per_class = manager.compute_per_class()
    assert math.isnan(per_class["dice_class_liver"])
    assert math.isnan(per_class["dice_class_rare"])
    assert manager.compute()["dice"] == pytest.approx(1.0)


def test_wrong_mask_length_raises():
    with pytest.raises(ValueError):
        _manager([True, False])


# ------------------------------------------------------------------
# create_split hooks (no real data: the instances are built by hand)
# ------------------------------------------------------------------

def _fake(cls, group_key, group_prefix):
    presence = np.zeros((8, 3), dtype=bool)
    presence[:, 0] = True
    presence[:6, 1] = True
    presence[[0, 3, 5], 2] = True

    dataset = cls.__new__(cls)
    dataset.CLASS_NAMES = ["bg", "a", "b"]
    dataset.samples = []
    dataset._masks = []
    for g in range(8):
        for _ in range(2):
            dataset.samples.append({group_key: f"{group_prefix}{g}"})
            mask = np.zeros((2, 2), dtype=np.int64)
            for c in np.flatnonzero(presence[g]):
                mask[c // 2, c % 2] = c
            dataset._masks.append(mask)
    dataset._load_sample = lambda i, d=dataset: {"mask": d._masks[i]}
    return dataset


@pytest.mark.parametrize(
    "cls,group_by,key,prefix",
    [(CholecSeg8kDataset, "video", "video", "video"), (DSADDataset, "surgery", "surgery_id", "s")],
)
def test_create_split_kfold_dispatch(cls, group_by, key, prefix):
    dataset = _fake(cls, key, prefix)
    train, val, test = dataset.create_split(
        strategy="kfold", group_by=group_by, n_folds=4, fold_index=2, test_ratio=0.0, seed=0
    )
    assert test is None
    assert set(train.indices).isdisjoint(val.indices)
    assert len(train.indices) + len(val.indices) == len(dataset.samples)
    plan = dataset.kfold_plan
    assert plan.n_folds == 4 and dataset.kfold_fold_index == 2
    assert plan.evaluable_classes(2).dtype == bool
