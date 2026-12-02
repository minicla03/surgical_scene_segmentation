"""K-fold with an inner validation (fold = test, validation carved out of the fold's train),
pin exemptions, and metrics with excluded classes (CholecSeg8k, 9-class evaluation)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.datasets.kfold import plan_kfold
from src.metrics.metric_manager import MetricManager

NAMES = ["bg", "a", "b", "rare", "single"]


def _data(n_groups: int = 14, seed: int = 0):
    """Groups g00..g13; 'single' only in g00, 'rare' in g00 and g07 (like Connective Tissue)."""
    rng = np.random.default_rng(seed)
    pixels = np.zeros((n_groups, len(NAMES)), dtype=np.int64)
    pixels[:, 0] = rng.integers(5000, 9000, n_groups)
    pixels[:, 1] = rng.integers(500, 3000, n_groups)
    pixels[::2, 2] = rng.integers(100, 900, len(pixels[::2]))
    pixels[[0, 7], 3] = 50
    pixels[0, 4] = 30
    ids = [f"g{i:02d}" for i in range(n_groups)]
    sizes = rng.integers(100, 600, n_groups)
    return pixels, ids, sizes


def _plan(**kwargs):
    pixels, ids, sizes = _data()
    return plan_kfold(pixels > 0, ids, NAMES, n_folds=4, seed=42, group_sizes=sizes,
                      group_pixels=pixels, n_restarts=5, **kwargs)


# ---------------------------------------------------------------------------
# pin exemption
# ---------------------------------------------------------------------------

def test_single_group_class_pins_its_group_by_default():
    plan = _plan()
    assert [plan.group_ids[g] for g in plan.pinned] == ["g00"]


def test_exempt_class_does_not_pin():
    plan = _plan(pin_exempt_classes=["single"])
    assert plan.pinned == []
    # g00 can now be held out, so 'rare' (g00, g07) becomes evaluable in a fold
    assert plan.evaluable_matrix()[:, NAMES.index("rare")].any()


def test_unknown_exempt_class_fails():
    with pytest.raises(ValueError, match="pin_exempt_classes"):
        _plan(pin_exempt_classes=["nope"])


# ---------------------------------------------------------------------------
# inner validation
# ---------------------------------------------------------------------------

def test_inner_validation_partitions_every_fold():
    plan = _plan(inner_validation={"n_groups": 2})
    all_ids = set(plan.group_ids)
    for k in range(plan.n_folds):
        g = plan.groups_for(k)
        train, val, test = set(g["train"]), set(g["validation"]), set(g["test"])
        assert test == {plan.group_ids[i] for i in plan.val_folds[k]}   # the fold is the test
        assert len(val) == 2
        assert not (train & val) and not (train & test) and not (val & test)
        assert train | val | test == all_ids
        assert "g00" in train                                           # pinned group stays in train


def test_inner_validation_masks():
    plan = _plan(inner_validation={"n_groups": 2})
    presence = plan.presence
    index = {g: i for i, g in enumerate(plan.group_ids)}
    for k in range(plan.n_folds):
        g = plan.groups_for(k)
        tr = [index[x] for x in g["train"]]
        va = [index[x] for x in g["validation"]]
        np.testing.assert_array_equal(plan.evaluable_classes(k), presence[va].any(0) & presence[tr].any(0))
        np.testing.assert_array_equal(plan.train_classes(k), presence[tr].any(0))


def test_inner_validation_is_deterministic():
    a = _plan(inner_validation={"n_groups": 2})
    b = _plan(inner_validation={"n_groups": 2})
    assert [a.groups_for(k) for k in range(4)] == [b.groups_for(k) for k in range(4)]


def test_inner_validation_ignores_excluded_classes():
    # 'b' would drive the balance; ignoring it must still give a valid partition
    plan = _plan(inner_validation={"n_groups": 2, "ignore_classes": ["b"]})
    for k in range(plan.n_folds):
        assert len(plan.groups_for(k)["validation"]) == 2


def test_inner_validation_distinct_never_reuses_a_validation_group():
    plan = _plan(inner_validation={"n_groups": 2, "distinct": True})
    vals = [plan.groups_for(k)["validation"] for k in range(plan.n_folds)]
    flat = [g for v in vals for g in v]
    assert all(len(v) == 2 for v in vals)
    assert len(flat) == len(set(flat))
    assert plan.inner_params["distinct"] is True
    for k in range(plan.n_folds):                       # still a partition, pinned stays in train
        g = plan.groups_for(k)
        assert "g00" in g["train"]
        assert not set(g["validation"]) & set(g["test"])


def test_inner_validation_distinct_defaults_to_off():
    assert _plan(inner_validation={"n_groups": 2}).inner_params["distinct"] is False


def test_inner_validation_and_test_ratio_are_exclusive():
    with pytest.raises(ValueError, match="inner_validation"):
        _plan(inner_validation={"n_groups": 2}, test_ratio=0.2)


def test_without_inner_validation_nothing_changes():
    plan = _plan()
    for k in range(plan.n_folds):
        g = plan.groups_for(k)
        assert g["test"] == []
        assert set(g["validation"]) == {plan.group_ids[i] for i in plan.val_folds[k]}


# ---------------------------------------------------------------------------
# metrics: excluded classes are N/A and their ground-truth pixels are ignored
# ---------------------------------------------------------------------------

def _manager(excluded=None):
    return MetricManager(metrics={}, num_classes=3, excluded_classes=excluded)


def _batch():
    target = torch.zeros(1, 1, 4, 4, dtype=torch.long)
    target[..., :2, :] = 1        # class 1 on the top half
    target[..., 3, :] = 2         # class 2 (excluded) on the last row
    pred = target.clone()
    pred[..., 3, :] = 1           # the model calls class 2 "class 1"
    return pred, target


def test_excluded_pixels_do_not_count_as_errors():
    pred, target = _batch()
    plain, masked = _manager(), _manager(excluded=[2])
    plain.update(pred, target, extra=False)
    masked.update(pred, target, extra=False)

    dice_plain = plain.accumulated_per_class()["dice_acc"]
    dice_masked = masked.accumulated_per_class()["dice_acc"]
    assert dice_plain[1] < 1.0                     # false positives on the class-2 row
    assert dice_masked[1] == pytest.approx(1.0)    # ignored there
    assert math.isnan(float(dice_masked[2]))       # excluded class: N/A
    assert int(masked.confusion_matrix().sum()) == 12   # 4 ignored pixels out of 16


def test_exclusion_survives_mask_changes():
    m = _manager(excluded=[2])
    m.set_evaluable_classes([True, False, True])
    assert m.effective_evaluable_classes() == [True, False, False]
    m.set_evaluable_classes(None)
    assert m.effective_evaluable_classes() == [True, True, False]
    assert m.evaluable_classes is None             # the caller's mask is returned unchanged


def test_out_of_range_excluded_class_fails():
    with pytest.raises(ValueError, match="excluded_classes"):
        _manager(excluded=[5])


# ---------------------------------------------------------------------------
# class-wise mean (Grammatikopoulou et al.): per class over images, then over classes
# ---------------------------------------------------------------------------

def test_classwise_mean_differs_from_image_first_mean():
    from monai.metrics import MeanIoU

    m = MetricManager(metrics={"iou": MeanIoU(include_background=True, reduction="mean")},
                      num_classes=3, excluded_classes=[2])
    # image 1: classes 0 and 1, both perfect; image 2: class 0 perfect, class 1 absent;
    # image 3: classes 0 and 1, class 1 completely missed
    t1 = torch.zeros(1, 1, 4, 4, dtype=torch.long); t1[..., :2, :] = 1
    t2 = torch.zeros(1, 1, 4, 4, dtype=torch.long)
    t3 = t1.clone(); p3 = torch.zeros_like(t3)
    for p, t in ((t1, t1), (t2, t2), (p3, t3)):
        m.update(p, t, extra=False)
    out = m.compute()
    per_class = m.compute_per_class()
    iou0, iou1 = per_class[m._metric_name("iou", 0)], per_class[m._metric_name("iou", 1)]
    assert out["iou_classwise"] == pytest.approx((iou0 + iou1) / 2)
    assert out["iou_classwise"] != pytest.approx(out["iou"])
    assert "iou_classwise" in m.names


# ---------------------------------------------------------------------------
# fixed split (published test videos + validation carved out of the rest)
# ---------------------------------------------------------------------------

def test_fixed_split_keeps_the_test_and_carves_the_validation():
    from src.datasets.holdout import plan_fixed_split

    pixels, ids, sizes = _data()
    test = ["g03", "g07", "g10"]
    split = plan_fixed_split(pixels, ids, NAMES, test_ids=test, n_val_groups=3,
                             group_sizes=sizes, seed=42, n_restarts=5)
    assert split["test"] == sorted(test)
    assert len(split["validation"]) == 3
    assert "g00" in split["train"]                         # single-group class -> pinned to train
    assert set(split["train"]) | set(split["validation"]) | set(split["test"]) == set(ids)
    assert not set(split["train"]) & set(split["validation"])
    assert not (set(split["train"]) | set(split["validation"])) & set(test)
    again = plan_fixed_split(pixels, ids, NAMES, test_ids=test, n_val_groups=3,
                             group_sizes=sizes, seed=42, n_restarts=5)
    assert again == split


def test_fixed_split_unknown_test_group_fails():
    from src.datasets.holdout import plan_fixed_split

    pixels, ids, sizes = _data()
    with pytest.raises(ValueError, match="test"):
        plan_fixed_split(pixels, ids, NAMES, test_ids=["nope"], n_val_groups=2)
