"""INSID3 evaluation on a synthetic run directory (CPU)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.insid3.evaluation import (correct_empty, evaluate_run, image_confusion, paper_iou, per_class_counts,
                                   qualitative_frames, wandb_run_id)
from src.insid3.runner import METHODS, atomic_save_npz, target_file

CLASSES = ["background", "a", "b", "excl"]
BCFG = OmegaConf.create({"evaluation": {"metrics": {
    "dice": {"_target_": "monai.metrics.DiceMetric", "include_background": True, "reduction": "mean"},
    "iou": {"_target_": "monai.metrics.MeanIoU", "include_background": True, "reduction": "mean"},
    "hd95": {"_target_": "monai.metrics.HausdorffDistanceMetric", "include_background": True, "percentile": 95,
             "reduction": "mean"}}}})


def test_confusion_and_counts():
    gt = torch.tensor([[0, 1], [1, 2]])
    pred = torch.tensor([[0, 1], [2, 2]])
    valid = torch.ones_like(gt, dtype=torch.bool)
    conf = image_confusion(pred, gt, valid, 3)
    assert conf.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
    assert per_class_counts(conf).tolist() == [[1, 0, 0], [1, 0, 1], [1, 1, 0]]


def test_paper_iou_accumulates_over_frames_with_the_class():
    # class 1: frame0 tp=2 fp=1 fn=1 ; frame1 absent from gt (fp=5, ignored) ; class 2 never queried
    binary = np.array([[[0, 0, 0], [2, 1, 1], [-1, -1, -1]],
                       [[0, 0, 0], [0, 5, 0], [-1, -1, -1]]])
    iou = paper_iou(binary)
    assert set(iou) == {0, 1} and iou[1] == pytest.approx(2 / 4) and math.isnan(iou[0])
    assert correct_empty(binary)[1] == (0, 1)       # frame1 lacks class 1 and is not empty
    assert correct_empty(binary)[0] == (2, 2)


def test_qualitative_frames_fixed_and_per_group():
    ids = [f"v{g}/f{t}" for g in range(3) for t in range(10)]
    groups = [i.split("/")[0] for i in ids]
    q = qualitative_frames(ids, groups, per_group=2)
    assert len(q) == 6 and q == qualitative_frames(list(reversed(ids)), list(reversed(groups)), per_group=2)
    assert {x.split("/")[0] for x in q} == {"v0", "v1", "v2"}


def test_wandb_run_id_is_safe():
    rid = wandb_run_id("dsad_official_test", "per_class/d0/n16", "insid3", "0123456789abcdef")
    assert all(ch.isalnum() or ch in "-_" for ch in rid) and "n16" in rid


def _fake_run(tmp_path, n_frames=4, size=(8, 8), seed=0, metric_size=None, conflicts_all=False):
    rng = np.random.default_rng(seed)
    cells = ["per_class/d0/n1", "frame_budget/d0/n1"]
    layout = {"fingerprint_id": "f" * 16, "methods": list(METHODS), "cells": cells, "class_names": CLASSES,
              "background": 0, "excluded_classes": [3], "metric_size": list(metric_size) if metric_size else None,
              "queries": {"per_class/d0/n1": {"a": ["r1"], "b": ["r2"]}, "frame_budget/d0/n1": {"a": ["r1"]}},
              "targets": [f"v{i % 2}/f{i}" for i in range(n_frames)]}
    gts = {}
    for f in layout["targets"]:
        gt = torch.from_numpy(rng.integers(0, 4, size=size))
        gts[f] = gt
        maps = rng.integers(0, 3, size=(len(cells), len(METHODS), *(metric_size or size))).astype(np.uint8)
        conflicts = np.zeros((2, 3, 3), np.int32)
        if conflicts_all:   # every evaluated native pixel claimed by two classes
            conflicts[:, :, 0] = int(((gt >= 0) & (gt < 4) & (gt != 3)).sum())
        binary = np.full((len(cells), len(METHODS), 4, 3), -1, np.int32)
        for ci, cell in enumerate(cells):
            for c in [CLASSES.index(x) for x in layout["queries"][cell]]:
                binary[ci, :, c] = rng.integers(0, 5, size=(len(METHODS), 3))
        path = target_file(tmp_path, f)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save_npz(path, maps=maps, binary=binary, candidates=np.zeros((2, 4), np.int32),
                        forward_fallback=np.zeros((2, 4), np.int8), seed_score=np.zeros((2, 4), np.float32),
                        merged_clusters=np.ones((2, 4), np.int16), conflicts=conflicts,
                        num_clusters=np.array(5))
    groups = {f: f.split("/")[0] for f in layout["targets"]}
    return layout, gts, groups


def test_evaluate_run_matches_metric_manager_and_na_rules(tmp_path):
    layout, gts, groups = _fake_run(tmp_path)
    results, tables = evaluate_run(run_dir=tmp_path, layout=layout, gts=gts, groups=groups, bcfg=BCFG, device="cpu")
    assert len(results) == 2 * len(METHODS)
    for r in results:
        # accumulated Dice of our confusion == MetricManager dice_acc per evaluable class
        counts = per_class_counts(torch.from_numpy(r.confusion))
        for c, name in enumerate(CLASSES):
            key = f"dice_acc_class_{name}"
            value = r.per_class[key]
            evaluable = c == 0 or c in r.queried
            if not evaluable or c == 3:
                assert math.isnan(value), (r.cell, name)
            else:
                tp, fp, fn = counts[c]
                assert value == pytest.approx(2 * tp / (2 * tp + fp + fn))
        # frame budget queried only "a": "b" is N/A everywhere
        if r.cell.startswith("frame_budget"):
            assert math.isnan(r.per_class["dice_class_b"]) and "b" not in r.paper["iou"]
        assert "hd95" not in r.metrics
    img = tables["image_counts"]
    assert (img.class_id != 3).all()                      # excluded class never in the per-image table
    assert set(tables["frames"].group) == {"v0", "v1"}


def test_conflict_fraction_uses_native_pixels(tmp_path):
    # metric grid smaller than the native frames (DSAD / SAR-RARP50): conflicts are counted on the native
    # maps, so the denominator must be native too and "every pixel in conflict" gives exactly 1
    layout, gts, groups = _fake_run(tmp_path, size=(8, 8), metric_size=(4, 4), conflicts_all=True)
    results, _ = evaluate_run(run_dir=tmp_path, layout=layout, gts=gts, groups=groups, bcfg=BCFG, device="cpu")
    fractions = [r.extra["conflict_pixel_fraction"] for r in results if "conflict_pixel_fraction" in r.extra]
    assert fractions and all(f == pytest.approx(1.0) for f in fractions)
