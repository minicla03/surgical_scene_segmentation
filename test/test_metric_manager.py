"""MetricManager: per-image vs accumulated Dice/IoU, N/A convention and HD95."""
from __future__ import annotations

import math

import pytest
import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric, MeanIoU

from src.metrics.metric_manager import MetricManager

NAMES = {0: "bg", 1: "tool", 2: "rare"}


def manager(evaluable=None, with_hd95=False):
    metrics = {
        "dice": DiceMetric(include_background=True, reduction="mean"),
        "iou": MeanIoU(include_background=True, reduction="mean"),
    }
    if with_hd95:
        metrics["hd95"] = HausdorffDistanceMetric(
            include_background=True, percentile=95, reduction="mean"
        )
    return MetricManager(metrics, num_classes=3, class_names=NAMES, evaluable_classes=evaluable)


def square(size=8, box=None, label=1):
    mask = torch.zeros(size, size, dtype=torch.long)
    if box is not None:
        r0, r1, c0, c1 = box
        mask[r0:r1, c0:c1] = label
    return mask


def test_accumulated_dice_iou_match_hand_computation():
    # image 1: tool GT 4 px, predicted exactly 4 px (TP=4)
    # image 2: no tool in GT, 4 px predicted as tool (FP=4)
    target = torch.stack([square(box=(0, 2, 0, 2)), square()])
    pred = torch.stack([square(box=(0, 2, 0, 2)), square(box=(4, 6, 4, 6))])
    m = manager()
    m.update(pred, target)

    per_class = m.compute_per_class()
    assert per_class["dice_acc_class_tool"] == pytest.approx(2 * 4 / (2 * 4 + 4 + 0))   # 0.667
    assert per_class["iou_acc_class_tool"] == pytest.approx(4 / (4 + 4 + 0))            # 0.5
    # per image: image 2 has no GT tool -> NaN, the false positives are ignored
    assert per_class["dice_class_tool"] == pytest.approx(1.0)
    assert per_class["iou_class_tool"] == pytest.approx(1.0)


def test_class_absent_from_ground_truth_is_nan_in_both_conventions():
    target = torch.stack([square(box=(0, 2, 0, 2)), square()])
    m = manager()
    m.update(target.clone(), target)
    per_class = m.compute_per_class()
    for key in ("dice", "iou", "dice_acc", "iou_acc"):
        assert math.isnan(per_class[f"{key}_class_rare"])   # never 0
    # and the macro ignores it
    assert m.compute()["dice_acc"] == pytest.approx(1.0)


def test_non_evaluable_class_is_nan_in_accumulated_metrics_too():
    target = torch.stack([square(box=(0, 2, 0, 2), label=2), square(box=(0, 2, 0, 2))])
    m = manager([True, True, False])
    m.update(target.clone(), target)
    per_class = m.compute_per_class()
    assert math.isnan(per_class["dice_acc_class_rare"])
    assert not math.isnan(per_class["dice_acc_class_tool"])


def test_confusion_matrix_accumulates_across_batches_and_resets():
    target = square(box=(0, 4, 0, 4)).unsqueeze(0)
    m = manager()
    m.update(target.clone(), target)
    m.update(target.clone(), target)
    cm = m.confusion_matrix()
    assert cm.sum().item() == 2 * 64 and cm[1, 1].item() == 2 * 16
    m.reset()
    assert m.confusion_matrix().sum().item() == 0


# ------------------------------------------------------------------
# HD95
# ------------------------------------------------------------------

def test_hd95_perfect_prediction_is_zero_and_absent_classes_are_nan():
    target = square(box=(2, 6, 2, 6)).unsqueeze(0)
    m = manager(with_hd95=True)
    m.update(target.clone(), target)
    per_class = m.compute_per_class()
    assert per_class["hd95_class_tool"] == pytest.approx(0.0)
    assert math.isnan(per_class["hd95_class_rare"])          # absent from GT -> N/A, not inf
    assert m.compute()["hd95"] == pytest.approx(0.0)


def test_hd95_missed_class_is_penalised_with_image_diagonal():
    target = square(box=(2, 6, 2, 6)).unsqueeze(0)
    pred = square().unsqueeze(0)                              # tool never predicted
    m = manager(with_hd95=True)
    m.update(pred, target)
    assert m.compute_per_class()["hd95_class_tool"] == pytest.approx(math.hypot(8, 8))


def test_hd95_skipped_when_extra_is_false():
    target = square(box=(2, 6, 2, 6)).unsqueeze(0)
    m = manager(with_hd95=True)
    m.update(target.clone(), target, extra=False)
    assert "hd95" not in m.compute()
    assert not any(k.startswith("hd95") for k in m.compute_per_class())
    assert "dice_acc" in m.compute()                          # cheap metrics still there


def test_hd95_respects_evaluable_mask():
    target = square(box=(2, 6, 2, 6)).unsqueeze(0)
    m = manager([True, False, True], with_hd95=True)
    m.update(target.clone(), target)
    assert math.isnan(m.compute_per_class()["hd95_class_tool"])


def test_pred_pixels_reported_for_every_class_even_when_not_evaluable():
    # 'rare' is absent from the GT (N/A) but the model assigns 5 pixels to it
    target = torch.zeros(1, 4, 4, dtype=torch.long)
    pred = target.clone()
    pred[0, :1, :] = 2
    pred[0, 1, 0] = 2
    m = manager([True, True, False])
    m.update(pred, target)
    per_class = m.compute_per_class()
    assert math.isnan(per_class["dice_acc_class_rare"])            # N/A: excluded from the averages
    assert per_class["pred_pixels_class_rare"] == 5                # ...but the assigned pixels are reported
    assert per_class["pred_pixel_percentage_class_rare"] == pytest.approx(100 * 5 / 16)
    assert per_class["pred_pixels_class_bg"] == 11


# ---------------------------------------------------------------------------
# ASSD and per-image standard deviation (de Jong et al.: Dice / ASSD, mean ± SD over images)
# ---------------------------------------------------------------------------

def manager_with_assd(evaluable=None):
    from monai.metrics import SurfaceDistanceMetric

    metrics = {
        "dice": DiceMetric(include_background=True, reduction="mean"),
        "hd95": HausdorffDistanceMetric(include_background=True, percentile=95, reduction="mean"),
        "assd": SurfaceDistanceMetric(include_background=True, symmetric=True, reduction="mean"),
    }
    return MetricManager(metrics, num_classes=3, class_names=NAMES, evaluable_classes=evaluable)


def test_assd_perfect_prediction_is_zero_and_absent_classes_are_nan():
    target = square(box=(0, 4, 0, 4)).unsqueeze(0)
    m = manager_with_assd()
    m.update(target.clone(), target)
    per_class = m.compute_per_class()
    assert per_class["assd_class_tool"] == pytest.approx(0.0)
    assert math.isnan(per_class["assd_class_rare"])
    assert m.compute()["assd"] == pytest.approx(0.0)


def test_assd_missed_class_is_penalised_with_image_diagonal():
    target = square(box=(0, 4, 0, 4)).unsqueeze(0)
    m = manager_with_assd()
    m.update(torch.zeros_like(target), target)
    assert m.compute_per_class()["assd_class_tool"] == pytest.approx(math.hypot(8, 8))


def test_assd_is_positive_and_not_above_hd95_for_a_shifted_prediction():
    target = square(box=(0, 4, 0, 4)).unsqueeze(0)
    pred = square(box=(0, 4, 2, 6)).unsqueeze(0)
    m = manager_with_assd()
    m.update(pred, target)
    per_class = m.compute_per_class()
    assert 0.0 < per_class["assd_class_tool"] <= per_class["hd95_class_tool"]


def test_assd_skipped_when_extra_is_false():
    target = square(box=(0, 4, 0, 4)).unsqueeze(0)
    m = manager_with_assd()
    m.update(target.clone(), target, extra=False)
    out = m.compute()
    assert "assd" not in out and "assd_std" not in out
    assert not any(k.startswith("assd") for k in m.compute_per_class())


def test_std_over_images_of_the_per_image_macro():
    target = torch.stack([square(box=(0, 4, 0, 4)), square(box=(0, 4, 0, 4))])
    pred = torch.stack([square(box=(0, 4, 0, 4)), square()])        # image 2 misses the tool
    m = manager_with_assd()
    m.update(pred, target)
    per_image = m._metric_buffer(m.metrics["dice"]).float().nanmean(dim=1)
    out = m.compute()
    assert out["dice_std"] == pytest.approx(per_image.std().item())
    assert out["dice_std"] > 0
    assert "assd_std" in out and "hd95_std" in out


def test_std_is_zero_for_identical_images_and_nan_for_one_image():
    target = square(box=(0, 4, 0, 4)).unsqueeze(0)
    m = manager_with_assd()
    m.update(target.clone(), target)
    assert math.isnan(m.compute()["dice_std"])                       # one image: undefined
    m.reset()
    m.update(torch.cat([target, target]), torch.cat([target, target]))
    assert m.compute()["dice_std"] == pytest.approx(0.0)


def test_std_keys_are_listed_and_nan_when_empty():
    m = manager_with_assd()
    for key in ("dice_std", "assd", "assd_std", "hd95_std"):
        assert key in m.names
    assert math.isnan(m.compute()["dice_std"])
