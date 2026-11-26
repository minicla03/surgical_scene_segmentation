"""Tests for the group-level K-fold with class-coverage guarantees."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.datasets.kfold import (
    build_kfold_plan,
    kfold_indices,
    plan_kfold,
    resolve_kfold_splits,
)

# Videos per class, taken from the dataset statistics tables.
CHOLEC_COUNTS = [17, 16, 17, 13, 17, 16, 2, 1, 3, 9, 16, 1, 1]  # 17 videos
DSAD_COUNTS = [23, 13, 22, 10, 13, 6, 5, 23]                    # 23 videos


def make_presence(counts: list[int], n_groups: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    presence = np.zeros((n_groups, len(counts)), dtype=bool)
    for c, n in enumerate(counts):
        presence[rng.choice(n_groups, size=n, replace=False), c] = True
    return presence


def plan_for(counts, n_groups, seed=0, **kwargs):
    presence = make_presence(counts, n_groups, seed)
    names = [f"c{i}" for i in range(len(counts))]
    ids = [f"v{i}" for i in range(n_groups)]
    return plan_kfold(presence, ids, names, **kwargs), presence


@pytest.mark.parametrize("counts,n_groups", [(CHOLEC_COUNTS, 17), (DSAD_COUNTS, 23)])
@pytest.mark.parametrize("seed", range(5))
def test_partition_is_disjoint_and_complete(counts, n_groups, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan, _ = plan_for(counts, n_groups, seed=seed, n_folds=4)

    seen_val: list[str] = []
    for k in range(plan.n_folds):
        groups = plan.groups_for(k)
        assert set(groups["train"]).isdisjoint(groups["validation"])
        assert set(groups["train"]) | set(groups["validation"]) | set(groups["test"]) == set(
            plan.group_ids
        )
        seen_val += groups["validation"]
    # every free group is validated exactly once, pinned groups never
    assert len(seen_val) == len(set(seen_val))
    assert set(seen_val).isdisjoint(plan.group_ids[g] for g in plan.pinned)
    assert len(seen_val) == n_groups - len(plan.pinned)


@pytest.mark.parametrize("seed", range(5))
def test_dsad_like_every_class_evaluable_in_all_folds(seed):
    plan, _ = plan_for(DSAD_COUNTS, 23, seed=seed, n_folds=4)
    assert plan.pinned == []
    assert plan.evaluable_matrix().all()


@pytest.mark.parametrize("seed", range(5))
def test_cholec_like_rules(seed):
    plan, presence = plan_for(CHOLEC_COUNTS, 17, seed=seed, n_folds=4)
    single = np.flatnonzero(presence.sum(0) == 1)
    evaluable = plan.evaluable_matrix()

    # single-video classes: video pinned to train, never evaluable
    for c in single:
        video = plan.group_ids.index(f"v{int(np.flatnonzero(presence[:, c])[0])}")  # plan indices follow sorted ids
        assert video in plan.pinned
        assert all(video not in val for val in plan.val_folds)
        assert not evaluable[:, c].any()

    # every other class reaches its achievable coverage target
    assert (evaluable.sum(0) >= plan.targets).all()


def test_two_video_class_is_train_val_on_different_videos():
    presence = make_presence([10, 2], 10, seed=3)
    plan = plan_kfold(presence, [f"v{i}" for i in range(10)], ["bg", "rare"], n_folds=4)
    videos = [plan.group_ids.index(f"v{i}") for i in np.flatnonzero(presence[:, 1])]
    folds_with = [k for k, val in enumerate(plan.val_folds) if set(val) & set(videos)]
    assert len(folds_with) == 2                      # the two videos sit in different folds
    assert plan.evaluable_matrix()[:, 1].sum() == 2  # and the class is evaluable twice


def test_test_split_never_starves_rare_classes():
    for seed in range(5):
        plan, presence = plan_for(
            CHOLEC_COUNTS, 17, seed=seed, n_folds=4, test_ratio=0.2
        )
        assert len(plan.test) > 0
        assert set(plan.test).isdisjoint(plan.pinned)
        for val in plan.val_folds:
            assert set(val).isdisjoint(plan.test)
        # classes in >= 2 videos keep a train and a validation video
        counts = presence.sum(0)
        achieved = plan.evaluable_matrix().sum(0)
        assert (achieved[counts >= 2] >= 1).all()


def test_deterministic_for_same_seed():
    a, _ = plan_for(DSAD_COUNTS, 23, seed=1, n_folds=4)
    b, _ = plan_for(DSAD_COUNTS, 23, seed=1, n_folds=4)
    assert a.val_folds == b.val_folds


def test_reports_and_json(tmp_path):
    plan, _ = plan_for(CHOLEC_COUNTS, 17, seed=0, n_folds=4)
    coverage = plan.coverage_table()
    assert len(coverage) == len(CHOLEC_COUNTS)
    assert {"fold0", "fold3", "valid_folds", "single_video"} <= set(coverage.columns)
    assert len(plan.fold_table()) == 4
    path = plan.save(tmp_path / "folds.json")
    assert path.exists()


def test_too_few_groups_raises():
    presence = make_presence([3, 3], 3)
    with pytest.raises(ValueError):
        plan_kfold(presence, ["a", "b", "c"], ["x", "y"], n_folds=4)


class FakeDataset:
    """Frames of 2 per video; class k present in the videos given by ``presence``."""

    def __init__(self, presence: np.ndarray):
        self.class_names = [f"c{i}" for i in range(presence.shape[1])]
        self.samples = []
        self.masks = []
        for g in range(presence.shape[0]):
            for _ in range(2):
                self.samples.append({"video": f"v{g}"})
                mask = np.zeros((2, 2), dtype=np.int64)
                for c in np.flatnonzero(presence[g]):
                    mask[c % 2, (c // 2) % 2] = c
                self.masks.append(mask)

    def __getitem__(self, i):
        return {"mask": self.masks[i]}


def test_dataset_adapter_returns_sample_indices():
    presence = np.zeros((8, 3), dtype=bool)
    presence[:, 0] = True
    presence[:6, 1] = True
    presence[[0, 3, 5], 2] = True
    dataset = FakeDataset(presence)
    config = {"group_by": "video", "n_folds": 4, "fold_index": 1, "seed": 0}

    indices, plan = resolve_kfold_splits(dataset, config)
    all_indices = set(range(len(dataset.samples)))
    assert set(indices["train"]) | set(indices["validation"]) == all_indices
    assert set(indices["train"]).isdisjoint(indices["validation"])
    assert indices["test"] == []
    # frames of one video stay together
    val_videos = {dataset.samples[i]["video"] for i in indices["validation"]}
    assert len(indices["validation"]) == 2 * len(val_videos)

    plan2, groups = build_kfold_plan(dataset, config)
    assert kfold_indices(plan2, groups, 1) == indices


@pytest.mark.parametrize("counts,n_groups", [(CHOLEC_COUNTS, 17), (DSAD_COUNTS, 23)])
def test_result_does_not_depend_on_group_order(counts, n_groups):
    presence = make_presence(counts, n_groups, seed=4)
    names = [f"c{i}" for i in range(len(counts))]
    ids = [f"v{i:02d}" for i in range(n_groups)]

    reference = plan_kfold(presence, ids, names, n_folds=4, seed=42)
    perm = np.random.default_rng(0).permutation(n_groups)
    shuffled = plan_kfold(presence[perm], [ids[i] for i in perm], names, n_folds=4, seed=42)

    for k in range(4):
        assert reference.groups_for(k) == shuffled.groups_for(k)



# ------------------------------------------------------------------
# Distribution balance (pixel share of the populous classes per validation fold)
# ------------------------------------------------------------------

from src.datasets.kfold import _balance_cost_fn  # noqa: E402


def make_pixels(presence: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = rng.lognormal(mean=8.0, sigma=1.0, size=presence.shape)   # heterogeneous videos
    return (presence * scale).astype(np.int64) + presence.astype(np.int64)


def _plans(counts, n_groups, seed=0, **kwargs):
    presence = make_presence(counts, n_groups, seed)
    pixels = make_pixels(presence, seed)
    names = [f"c{i}" for i in range(len(counts))]
    ids = [f"v{i:02d}" for i in range(n_groups)]
    plain = plan_kfold(presence, ids, names, n_folds=4, seed=42, group_sizes=np.ones(n_groups, int))
    balanced = plan_kfold(presence, ids, names, n_folds=4, seed=42, group_sizes=np.ones(n_groups, int),
                          group_pixels=pixels, **kwargs)
    return presence, pixels, ids, names, plain, balanced


@pytest.mark.parametrize("seed", range(4))
def test_balancing_keeps_coverage_and_lowers_the_cost(seed):
    presence, pixels, ids, names, plain, balanced = _plans(CHOLEC_COUNTS, 17, seed=seed)
    # coverage is the first criterion: never worse than without balancing
    assert (balanced.evaluable_matrix().sum(0) >= plain.evaluable_matrix().sum(0)).all()
    assert (balanced.evaluable_matrix().sum(0) >= balanced.targets).all()
    # and the distribution is at least as close to the dataset's as the unbalanced assignment
    order = [ids.index(g) for g in balanced.group_ids]
    free = [g for g in range(17) if g not in balanced.pinned]
    cost_fn = _balance_cost_fn(pixels[order], np.ones(17), free, balanced.targets, 4, 1.0, 0.5)
    assert balanced.balance_cost <= cost_fn(plain.val_folds) + 1e-9
    assert plain.balance_cost is None


def test_balanced_plan_is_deterministic_and_independent_of_group_order():
    presence = make_presence(DSAD_COUNTS, 23, seed=3)
    pixels = make_pixels(presence, 3)
    names = [f"c{i}" for i in range(len(DSAD_COUNTS))]
    ids = [f"v{i:02d}" for i in range(23)]
    a = plan_kfold(presence, ids, names, n_folds=4, seed=42, group_pixels=pixels)
    b = plan_kfold(presence, ids, names, n_folds=4, seed=42, group_pixels=pixels)
    perm = np.random.default_rng(1).permutation(23)
    c = plan_kfold(presence[perm], [ids[i] for i in perm], names, n_folds=4, seed=42, group_pixels=pixels[perm])
    for k in range(4):
        assert a.groups_for(k) == b.groups_for(k) == c.groups_for(k)


def test_group_pixels_shape_is_validated():
    presence = make_presence([5, 5], 5)
    with pytest.raises(ValueError):
        plan_kfold(presence, list("abcde"), ["x", "y"], n_folds=2, group_pixels=np.ones((3, 2)))
