"""Helpers of the diagnostics on finished runs (CPU)."""
from __future__ import annotations

import pandas as pd
import pytest
import torch

from src.insid3.replay import coverage, patch_classes, restore, spread_frames
from src.insid3.tables import paper_iou


def test_spread_frames_takes_the_same_number_from_every_video():
    table = pd.DataFrame({"frame_id": [f"a{i}" for i in range(10)] + ["b0", "b1"], "group": ["a"] * 10 + ["b"] * 2})
    assert list(spread_frames(table, 6).frame_id) == ["a0", "a4", "a9", "b0", "b1"]    # 4.5 rounds to even
    assert spread_frames(table, 0) is table


def test_coverage_and_restore_of_a_perfect_grid_mask():
    mask = torch.zeros(8, 8, dtype=torch.bool)
    mask[:4, :4] = True
    cov = coverage(mask, size=16, grid=2)
    assert cov.tolist() == [[1.0, 0.0], [0.0, 0.0]]
    assert torch.equal(restore(cov >= 0.5, (8, 8), "block"), mask)
    assert restore(cov >= 0.5, (8, 8), "bilinear").sum() > 0
    with pytest.raises(ValueError):
        restore(cov >= 0.5, (8, 8), "other")


def test_patch_classes_is_the_majority_label_and_marks_ignored_patches():
    gt = torch.zeros(4, 4, dtype=torch.int64)
    gt[:2, 2:] = 1
    valid = torch.ones(4, 4, dtype=torch.bool)
    valid[2:, 2:] = False
    assert patch_classes(gt, valid, num_classes=3, size=4, grid=2).tolist() == [[0, 1], [0, 3]]


def test_paper_iou_sums_the_counts_over_the_frames():
    t = pd.DataFrame({"class_id": [1, 1, 2], "tp": [1, 3, 0], "fp": [1, 0, 2], "fn": [0, 3, 2]})
    assert paper_iou(t, "class_id").to_dict() == {1: 0.5, 2: 0.0}
