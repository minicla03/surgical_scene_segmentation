"""Fixed split without validation (CholecSeg8k, Grammatikopoulou protocol): fixed number of
epochs, no best checkpoint, only the last weights are evaluated on the test set."""
from __future__ import annotations

import pytest
import torch
from torch.utils.data import Subset

from src.datasets.cholecseg8k import CholecSeg8kDataset
from src.engine.evaluation import check_split
from test.test_resume import _build_components


def _fake_cholec(video_ids):
    dataset = object.__new__(CholecSeg8kDataset)
    dataset.samples = [{"video_id": v} for v in video_ids for _ in range(2)]
    dataset.video_ids = list(video_ids)
    return dataset


def test_fixed_split_without_validation_trains_on_every_other_video():
    dataset = _fake_cholec([1, 9, 12, 20, 48, 55])
    train, validation, test = dataset.create_split(
        strategy="fixed", fixed={"name": "x", "test_videos": [12, 20], "validation": None})
    videos = lambda subset: sorted({dataset.samples[i]["video_id"] for i in subset.indices})
    assert validation is None
    assert videos(train) == [1, 9, 48, 55]
    assert videos(test) == [12, 20]


def test_missing_validation_is_rejected_unless_allowed():
    data = list(range(4))
    train, test = Subset(data, [0, 1]), Subset(data, [2, 3])
    with pytest.raises(ValueError, match="validation"):
        check_split(data, train, None, test)
    check_split(data, train, None, test, allow_no_validation=True)


def _trainer(tmp_path, early_stopping_enabled=False, max_epochs=3):
    return _build_components(tmp_path, max_epochs=max_epochs,
                             early_stopping_enabled=early_stopping_enabled)


def test_training_without_validation_runs_all_epochs_and_keeps_no_best(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.val_loader = None
    results = trainer.fit()
    assert results["last_epoch"] == 3
    assert results["best_epoch"] == 0
    assert not trainer.best_checkpoint_path.exists()
    assert trainer.last_checkpoint_path.is_file()
    assert trainer.last_weights_path.is_file()
    assert [row["epoch"] for row in results["history"]] == [1, 2, 3]
    assert "loss" in results["last_metrics"]


def test_plateau_scheduler_follows_the_train_loss_without_validation(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.val_loader = None
    seen = []

    class Recording(torch.optim.lr_scheduler.ReduceLROnPlateau):
        def step(self, metrics, *args):
            seen.append(metrics)
            super().step(metrics, *args)

    trainer.scheduler = Recording(trainer.optimizer, patience=10)
    trainer.scheduler_monitor = "loss"
    results = trainer.fit()
    assert seen == [row["train"]["loss"] for row in results["history"]]


def test_early_stopping_without_validation_fails(tmp_path):
    trainer = _trainer(tmp_path, early_stopping_enabled=True)
    trainer.val_loader = None
    with pytest.raises(ValueError, match="early_stopping"):
        trainer.fit()
