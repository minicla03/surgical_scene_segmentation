"""Pre-registered INSID3 analysis: recomputation, grid check, bootstrap (CPU, synthetic)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.insid3.analysis import (bootstrap_dataset, check_grid, comparison_table, metrics_from_weights,
                                 split_data)
from src.insid3.evaluation import evaluate_run
from test.test_insid3_evaluation import BCFG, _fake_run


def _split(tmp_path, seed=0, n_frames=12):
    layout, gts, groups = _fake_run(tmp_path, n_frames=n_frames, seed=seed)
    results, tables = evaluate_run(run_dir=tmp_path, layout=layout, gts=gts, groups=groups, bcfg=BCFG, device="cpu")
    return split_data("toy", "s0", layout, tables["image_counts"], tables["paper_counts"], tables["frames"]), results


def test_recomputed_metrics_equal_evaluation(tmp_path):
    d, results = _split(tmp_path)
    p = metrics_from_weights(d, np.ones(len(d.videos)))
    for r in results:
        ci, mi = d.cells.index(r.cell), d.methods.index(r.method)
        for metric, ref in (("dice_classwise", r.metrics["dice_classwise"]), ("dice_acc", r.metrics["dice_acc"]),
                            ("paper_miou", r.paper["miou"])):
            ours = p[metric][ci, mi]
            assert (math.isnan(ours) and math.isnan(ref)) or ours == pytest.approx(ref, abs=1e-5), (r.cell, metric)


def test_weights_duplicate_videos_like_resampling(tmp_path):
    d, _ = _split(tmp_path)
    w = np.zeros(len(d.videos))
    w[0] = 2
    p2 = metrics_from_weights(d, w)
    p1 = metrics_from_weights(d, np.eye(len(d.videos))[0])
    # duplicating one video does not change ratio metrics
    for m in p1:
        np.testing.assert_allclose(p1[m], p2[m], equal_nan=True)


def test_check_grid_reports_missing(tmp_path):
    d, _ = _split(tmp_path)
    assert check_grid([d], {"toy": ["s0"]}, ["per_class", "frame_budget"], [1], 1) == []
    missing = check_grid([d], {"toy": ["s0", "s1"]}, ["per_class"], [1, 2], 1)
    assert "toy/s1/per_class/n1/d0" in missing and "toy/s0/per_class/n2/d0" in missing


def test_bootstrap_deterministic_and_identical_methods_give_zero_difference(tmp_path):
    d, _ = _split(tmp_path)
    d.dice_sum[:, 2] = d.dice_sum[:, 1]
    d.dice_n[:, 2] = d.dice_n[:, 1]
    d.acc[:, 2] = d.acc[:, 1]
    d.paper[:, 2] = d.paper[:, 1]
    point, boot, methods = bootstrap_dataset([d], b=200)
    point2, boot2, _ = bootstrap_dataset([d], b=200)
    key = next(iter(boot["dice_classwise"]))
    np.testing.assert_array_equal(boot["dice_classwise"][key], boot2["dice_classwise"][key])
    t = comparison_table("toy", point, boot, methods, methods[2], methods[1], "x")
    assert np.allclose(t.difference, 0, equal_nan=True) and np.allclose(t.ci_low.fillna(0), 0)
