"""resolve_splits / validate_dataset with K-fold partitions (fold<k>/<split>)."""
from __future__ import annotations

import numpy as np
import pytest

from src.datasets.kfold import build_kfold_plan, kfold_indices
from src.datasets.validation import (
    compute_sample_counts,
    is_kfold_partition,
    resolution_summary,
    resolve_splits,
    split_partition,
    validate_dataset,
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
                    mask[:2, :2] = 1
                if v == 0 and f == 0:
                    mask[3, 3] = 2
                self.samples.append({"video": f"v{v}"})
                self.masks.append(mask)

    def __getitem__(self, i):
        mask = self.masks[i]
        return {"mask": mask, "image": np.zeros((*mask.shape, 3), dtype=np.uint8)}


INNER = {"enabled": True, "n_groups": 2, "seed": 0}


def _cfg(**split):
    return {"data": {"split": {
        "strategy": "kfold", "group_by": "video", "n_folds": 4, "seed": 0, **split,
    }}}


# ---------------- resolve_splits ----------------

def test_kfold_keys_and_order():
    splits = resolve_splits(FakeDataset(), _cfg())
    assert list(splits) == [f"fold{k}/{s}" for k in range(4) for s in ("train", "validation")]


def test_kfold_partitions_cover_dataset_once_per_fold():
    ds = FakeDataset()
    splits = resolve_splits(ds, _cfg())
    for k in range(4):
        train, val = (set(splits[f"fold{k}/{s}"]) for s in ("train", "validation"))
        assert train.isdisjoint(val)
        assert train | val == set(range(len(ds.samples)))


def test_kfold_matches_training_plan():
    ds = FakeDataset()
    cfg = _cfg()
    plan, groups = build_kfold_plan(ds, cfg["data"]["split"])
    assert resolve_splits(ds, cfg)["fold1/validation"] == kfold_indices(plan, groups, 1)["validation"]


def test_kfold_inner_validation_gives_test_partitions():
    splits = resolve_splits(FakeDataset(), _cfg(inner_validation=INNER))
    assert all(f"fold{k}/{s}" in splits for k in range(4) for s in ("train", "validation", "test"))


def test_kfold_reuses_cache():
    ds = FakeDataset()
    cache = compute_sample_counts(ds, range(len(ds.samples)))
    ds.masks = None                     # any mask read would now fail
    assert resolve_splits(ds, _cfg(), cache=cache)


def test_split_partition():
    assert split_partition("fold2/test") == (2, "test")
    assert split_partition("train") == (None, "train")
    assert is_kfold_partition("fold0/train")
    assert not is_kfold_partition("validation")


# ---------------- validate_dataset ----------------

def test_validate_kfold_columns_and_global_once():
    ds = FakeDataset()
    out = validate_dataset(ds, _cfg())
    assert out["kfold"] is True
    cs = out["class_statistics"]
    assert set(cs["part"]) == {"train", "validation"}
    assert set(cs["fold"]) == {0, 1, 2, 3}
    assert out["global_statistics"]["total_samples"].iloc[0] == len(ds.samples)
    # one row per video and class, not one per partition
    assert len(out["video_statistics"]) == 10 * 3


def test_validate_fixed_split_has_no_fold():
    ds = FakeDataset()
    for i, s in enumerate(ds.samples):
        s["split"] = "train" if i < 14 else "test"
    out = validate_dataset(ds)
    assert out["kfold"] is False
    assert out["class_statistics"]["fold"].isna().all()
    assert set(out["class_statistics"]["part"]) == {"train", "test"}


def test_video_table_labels_pinned_video():
    out = validate_dataset(FakeDataset(), _cfg(inner_validation=INNER))
    labels = {v: s for s, v in out["video_class_table"].index}
    assert labels["v0"] == "pinned"          # 'rare' only in v0 -> pinned to train
    assert all(l == "pinned" or l.endswith("/test") for l in labels.values())
    assert sum(l != "pinned" for l in labels.values()) == 9


def test_excluded_classes_flag_and_unknown_name():
    out = validate_dataset(FakeDataset(), _cfg(), excluded_classes=["rare"])
    g = out["global_statistics"].set_index("class")["evaluated"]
    assert not g["rare"] and g["a"]
    assert not out["class_statistics"].query("`class` == 'rare'")["evaluated"].any()
    with pytest.raises(ValueError, match="nope"):
        validate_dataset(FakeDataset(), _cfg(), excluded_classes=["nope"])


def test_resolution_summary_lists_distinct_shapes():
    ds = FakeDataset()
    ds.masks[0] = np.zeros((2, 4), dtype=np.int64)
    cache = compute_sample_counts(ds, range(len(ds.samples)))
    r = resolution_summary(ds, cache).set_index(["height", "width"])["frames"]
    assert r[(4, 4)] == 19 and r[(2, 4)] == 1


def test_validate_returns_cache_and_group_key():
    ds = FakeDataset()
    out = validate_dataset(ds, _cfg())
    assert set(out["cache"]) == set(range(len(ds.samples)))
    assert out["group_key"] == "video"
    assert list(out["resolution"]["frames"]) == [20]
