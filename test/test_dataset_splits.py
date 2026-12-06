"""create_split argument handling shared by the datasets (no data on disk needed)."""
from __future__ import annotations

import pytest

from src.datasets.dsad_dataset import DSADDataset


def _dsad(monkeypatch):
    dataset = object.__new__(DSADDataset)          # no parquet files: only the split logic
    dataset.samples = [
        {"surgery_id": s, "split": split}
        for s, split in [(3, "train"), (1, "train"), (2, "validation"), (4, "test")]
    ]
    calls = []
    monkeypatch.setattr(dataset, "create_kfold_split", lambda **kw: calls.append(kw) or "kfold",
                        raising=False)
    return dataset, calls


def test_dsad_kfold_forwards_every_option(monkeypatch):
    dataset, calls = _dsad(monkeypatch)
    inner = {"n_groups": 2}
    assert dataset.create_split("kfold", "surgery", n_folds=5, fold_index=1,
                                pin_exempt_classes=["a"], inner_validation=inner) == "kfold"
    # previously pin_exempt_classes / inner_validation were silently dropped for DSAD
    assert calls == [{"group_by": "surgery", "n_folds": 5, "fold_index": 1,
                      "pin_exempt_classes": ["a"], "inner_validation": inner}]


def test_dsad_kfold_rejects_unknown_options(monkeypatch):
    dataset, _ = _dsad(monkeypatch)
    with pytest.raises(ValueError, match="balance_typo"):
        dataset.create_split("kfold", "surgery", balance_typo=True)


def test_dsad_official_rejects_extra_options(monkeypatch):
    dataset, _ = _dsad(monkeypatch)
    with pytest.raises(ValueError, match="Unexpected arguments"):
        dataset.create_split("official", "surgery", validation={"ratio": 0.2})


def test_dsad_official_split(monkeypatch):
    dataset, _ = _dsad(monkeypatch)
    train, val, test = dataset.create_split("official", "surgery")
    assert (list(train.indices), list(val.indices), list(test.indices)) == ([0, 1], [2], [3])


def test_groups_of_is_sorted_and_unique(monkeypatch):
    dataset, _ = _dsad(monkeypatch)
    assert dataset.groups_of([0, 1, 0, 3], "surgery_id") == [1, 3, 4]
