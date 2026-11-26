"""kfold_class_distribution: frames / pixels / videos per class in every fold and split."""
from __future__ import annotations

import numpy as np
import pytest

from src.datasets.kfold import build_kfold_plan, plan_kfold
from src.datasets.validation import (
    _group_indices,
    compute_sample_counts,
    kfold_class_distribution,
    kfold_distribution_deviation,
)


class FakeDataset:
    """10 videos x 2 frames, 3 classes: bg everywhere, 'a' in 8 videos, 'rare' in video v0 only."""

    class_names = ["bg", "a", "rare"]

    def __init__(self):
        self.samples, self.masks = [], []
        for v in range(10):
            for f in range(2):
                mask = np.zeros((4, 4), dtype=np.int64)
                if v < 8:
                    mask[:2, :2] = 1                  # 4 pixels of class 'a' in every frame
                if v == 0 and f == 0:
                    mask[3, 3] = 2                    # a single 'rare' pixel, only video v0, frame 0
                self.samples.append({"video": f"v{v}"})
                self.masks.append(mask)

    def __getitem__(self, i):
        return {"mask": self.masks[i]}


def _setup(n_folds=4):
    dataset = FakeDataset()
    cache = compute_sample_counts(dataset, range(len(dataset.samples)))
    plan, groups = build_kfold_plan(
        dataset, {"group_by": "video", "n_folds": n_folds, "seed": 0}, cache=cache
    )
    return dataset, cache, plan, groups


def test_columns_and_one_row_per_fold_split_class():
    dataset, cache, plan, _ = _setup()
    df = kfold_class_distribution(dataset, plan, cache=cache)
    assert set(df["split"]) == {"train", "validation"}
    assert len(df) == plan.n_folds * 2 * 3
    assert {"frames", "pixels", "videos", "evaluable", "frame_percentage"} <= set(df.columns)


def test_train_plus_validation_equals_the_whole_dataset():
    dataset, cache, plan, _ = _setup()
    df = kfold_class_distribution(dataset, plan, cache=cache)
    total_pixels = np.sum([c[0] for c in cache.values()], axis=0)
    total_frames = np.sum([c[0] > 0 for c in cache.values()], axis=0)
    for fold, part in df.groupby("fold"):
        per_class = part.groupby("class_id")[["frames", "pixels"]].sum()
        assert per_class["pixels"].tolist() == total_pixels.tolist()
        assert per_class["frames"].tolist() == total_frames.tolist()
        assert part.groupby("split")["pixel_percentage"].sum().round(6).eq(100).all()


def test_single_video_class_is_always_in_train_and_never_evaluable():
    dataset, cache, plan, _ = _setup()
    df = kfold_class_distribution(dataset, plan, cache=cache)
    rare = df[df["class"] == "rare"]
    assert (rare[rare["split"] == "train"]["pixels"] == 1).all()       # the single pixel is in train
    assert (rare[rare["split"] == "validation"]["pixels"] == 0).all()
    assert not rare["evaluable"].any()


def test_exact_values_for_a_known_fold():
    dataset, cache, plan, groups = _setup()
    df = kfold_class_distribution(dataset, plan, cache=cache)
    val_ids = plan.groups_for(0)["validation"]
    row = df[(df["fold"] == 0) & (df["split"] == "validation") & (df["class"] == "a")].iloc[0]
    videos_with_a = [g for g in val_ids if int(g[1:]) < 8]
    assert row["videos"] == len(videos_with_a)
    assert row["frames"] == 2 * len(videos_with_a)
    assert row["pixels"] == 4 * 2 * len(videos_with_a)
    assert row["total_videos"] == len(val_ids) and row["total_frames"] == 2 * len(val_ids)


def test_cache_gives_the_same_plan_as_reading_the_masks():
    dataset, cache, plan, _ = _setup()
    plan_masks, _ = build_kfold_plan(dataset, {"group_by": "video", "n_folds": 4, "seed": 0})
    assert all(plan.groups_for(k) == plan_masks.groups_for(k) for k in range(4))


def test_distribution_deviation_columns_and_reference():
    dataset, cache, plan, _ = _setup()
    dist = kfold_class_distribution(dataset, plan, cache=cache)
    dev = kfold_distribution_deviation(dist, min_pixel_percentage=1.0)
    assert len(dev) == plan.n_folds * 3
    # the reference pool is the set of validated videos: its class shares add up to 100
    assert dev[dev["fold"] == 0]["pool_pct"].sum() == pytest.approx(100.0)
    assert dev[dev["fold"] == 0]["global_pct"].sum() == pytest.approx(100.0)
    # the pinned video (single-video class 'rare') is not in the pool, so 'rare' has no pool share
    assert (dev[dev["class"] == "rare"]["pool_pct"] == 0).all()
    assert dev[dev["class"] == "rare"]["rel_dev"].isna().all()
    # deviation is val share minus pool share
    row = dev[(dev["fold"] == 1) & (dev["class"] == "a")].iloc[0]
    assert row["abs_dev"] == pytest.approx(row["val_pct"] - row["pool_pct"])


def test_distribution_deviation_is_zero_when_every_fold_is_a_copy_of_the_pool():
    class Identical:
        class_names = ["bg", "a"]

        def __init__(self):
            self.samples = [{"video": f"v{v}"} for v in range(8) for _ in range(2)]

        def __getitem__(self, i):
            mask = np.zeros((4, 4), dtype=np.int64)
            mask[:2, :2] = 1
            return {"mask": mask}

    ds = Identical()
    cache = compute_sample_counts(ds, range(len(ds.samples)))
    plan, _ = build_kfold_plan(ds, {"group_by": "video", "n_folds": 4, "seed": 0}, cache=cache)
    dev = kfold_distribution_deviation(kfold_class_distribution(ds, plan, cache=cache))
    assert dev["rel_dev"].abs().max() == pytest.approx(0.0, abs=1e-9)
