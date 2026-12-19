"""INSID3 calibration pieces (src/insid3/calibration.py) on CPU."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.insid3 import calibration as C
from src.insid3.model_factory import import_official


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_one_tree_cut_at_every_tau_equals_the_official_clustering(seed):
    official = import_official()["agglomerative_clustering"]
    g = torch.Generator().manual_seed(seed)
    centres = F.normalize(torch.randn(6, 32, generator=g), dim=1)
    x = F.normalize(centres[torch.randint(0, 6, (300,), generator=g)] + 0.4 * torch.randn(300, 32, generator=g), dim=1)
    taus = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    ours = C.cluster_labels_multi(x, taus)
    for tau, lab in zip(taus, ours):
        assert torch.equal(lab, official(x, tau)), tau


def test_grid_contains_the_paper_defaults_and_scales_ranks():
    grid = C.Grid()
    ti, si, ai = C.paper_cell(grid)
    assert grid.taus[ti] == 0.6 and grid.alphas[ai] == 0.2
    assert grid.ranks(1024)[si] == 500
    assert grid.ranks(384) == (0, 77, 154, 188, 230, 307)
    assert max(grid.ranks(384)) < 384


def _toy_classwise():
    return {c: [f"train2014/img_{c}_{i}.jpg" for i in range(3 + c % 4)] for c in range(C.N_CLASSES)}


def test_episodes_are_deterministic_and_folds_class_disjoint():
    a = C.sample_episodes(_toy_classwise(), k=3, per_fold=20, seed=0)
    b = C.sample_episodes(_toy_classwise(), k=3, per_fold=20, seed=0)
    assert a == b
    folds = [set(f) for f in a["folds"]]
    assert sum(len(f) for f in folds) == 80 and set().union(*folds) == set(range(80))
    assert all(not (folds[i] & folds[j]) for i in range(3) for j in range(i + 1, 3))
    for ep in a["episodes"]:
        assert ep["class_id"] in folds[ep["fold"]]
        assert ep["target"] != ep["reference"]
        assert f"img_{ep['class_id']}_" in ep["target"] and f"img_{ep['class_id']}_" in ep["reference"]
    assert len(a["episodes"]) == 60
    assert C.sample_episodes(_toy_classwise(), k=3, per_fold=20, seed=1) != a


def test_class_miou_matches_average_meter():
    # two classes, two episodes each, one grid cell
    inter = np.array([10, 0, 5, 5]).reshape(4, 1, 1, 1)
    union = np.array([20, 10, 5, 15]).reshape(4, 1, 1, 1)
    cls = np.array([3, 3, 7, 7])
    got = C.class_miou(inter, union, cls, [3, 7, 9])          # class 9 has no episode: IoU 0
    assert np.isclose(got.item(), (10 / 30 + 10 / 20 + 0) / 3 * 100)


def test_selection_and_cross_validation():
    grid = C.Grid(taus=(0.5, 0.6), s_fracs=(0.0,), alphas=(0.1, 0.2))
    folds = [[0], [1], [2]]
    cls = np.array([0, 1, 2])
    inter = np.zeros((3, 2, 1, 2), dtype=np.int64)
    union = np.full((3, 2, 1, 2), 10, dtype=np.int64)
    inter[:, 1, 0, 1] = 8                     # (tau 0.6, alpha 0.2) best on every class
    inter[2, 0, 0, 0] = 10                    # (tau 0.5, alpha 0.1) best on class 2 only
    sel = C.select(inter, union, cls, folds, grid)
    assert (sel["best"]["tau"], sel["best"]["alpha"]) == (0.6, 0.2)
    assert np.isclose(sel["best"]["miou"], 80.0)
    held = {r["held_out"]: r for r in sel["cv"]}
    assert held[2]["selected"] == {"tau": 0.6, "s_frac": 0.0, "alpha": 0.2}
    assert np.isclose(held[2]["held_out_miou"], 80.0)
    assert np.isclose(sel["cv_miou"], 80.0)


def test_extended_grid_contains_the_first_grid_and_the_paper_cell():
    v1, ext = C.GRIDS["v1"], C.GRIDS["ext"]
    assert set(v1.taus) <= set(ext.taus) and set(v1.alphas) <= set(ext.alphas) and v1.s_fracs == ext.s_fracs
    assert min(ext.alphas) == 0.0 and max(ext.taus) == 0.95
    ti, si, ai = C.paper_cell(ext)
    assert (ext.taus[ti], ext.alphas[ai], ext.ranks(1024)[si]) == (0.6, 0.2, 500)
