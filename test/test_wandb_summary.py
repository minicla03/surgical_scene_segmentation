"""Keys of the final W&B summary (validation and test, new metrics ASSD and *_std)."""
from __future__ import annotations

import math

from src.utils.wandb_logging import final_summary


def _results():
    return {
        "best_epoch": 7, "last_epoch": 12, "stopped_early": True, "best_score": 0.81,
        "best_metrics": {"dice": 0.8, "assd": 12.5, "dice_std": 0.1},
        "best_per_class": {"assd_class_liver": 9.0},
        "last_metrics": {"dice": 0.78},
        "test_best_metrics": {"dice": 0.7, "assd": 15.0, "dice_std": 0.12, "iou_classwise": 0.6,
                              "hd95_std": float("nan")},
        "test_best_per_class": {"assd_class_liver": 11.0, "dice_class_fat": 0.5},
        "test_last_metrics": {"dice": 0.69},
    }


def test_test_metrics_and_new_metrics_reach_the_summary():
    s = final_summary(_results())
    assert s["final/test_best/assd"] == 15.0
    assert s["final/test_best/dice_std"] == 0.12
    assert s["final/test_best/iou_classwise"] == 0.6
    assert math.isnan(s["final/test_best/hd95_std"])
    assert s["final/test_best_per_class/assd/liver"] == 11.0
    assert s["final/test_best_per_class/dice/fat"] == 0.5
    assert s["final/test_last/dice"] == 0.69
    assert s["final/best/assd"] == 12.5 and s["final/best_per_class/assd/liver"] == 9.0


def test_test_results_carry_the_epoch_of_their_weights():
    s = final_summary(_results())
    assert s["final/best_epoch"] == 7 and s["final/test_best_epoch"] == 7
    assert s["final/last_epoch"] == 12 and s["final/test_last_epoch"] == 12
    assert s["final/stopped_early"] is True


def test_sets_not_evaluated_are_absent():
    results = _results()
    del results["test_last_metrics"]
    s = final_summary(results)
    assert not any(k.startswith("final/test_last/") for k in s)
