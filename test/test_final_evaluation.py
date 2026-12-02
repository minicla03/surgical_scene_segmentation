"""Split checks and final evaluation (validation + test, last + best weights) after the training."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset

from src.datasets.kfold import KFoldPlan
from src.engine.evaluation import EvalTarget, check_split, run_final_evaluation
from src.metrics.metric_manager import MetricManager
from src.utils.checkpoint import load_checkpoint_file
from test.test_resume import DeterministicSegDataset, _build_components


# ---------------------------------------------------------------------------
# check_split
# ---------------------------------------------------------------------------

class GroupedDataset(torch.utils.data.Dataset):
    """Six frames, two per group; the group key name is configurable."""

    def __init__(self, key: str = "video"):
        self.samples = [{key: f"g{i // 2}"} for i in range(6)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def _split(ds, train, val, test):
    return (
        Subset(ds, train),
        Subset(ds, val),
        Subset(ds, test) if test is not None else None,
    )


class TestCheckSplit:
    def test_clean_split_passes(self):
        ds = GroupedDataset()
        check_split(ds, *_split(ds, [0, 1], [2, 3], [4, 5]), group_by="video")

    def test_missing_test_fails(self):
        ds = GroupedDataset()
        with pytest.raises(ValueError, match="no test set"):
            check_split(ds, *_split(ds, [0, 1], [2, 3], None), group_by="video")

    def test_empty_test_fails(self):
        ds = GroupedDataset()
        with pytest.raises(ValueError, match="no test set"):
            check_split(ds, *_split(ds, [0, 1], [2, 3], []), group_by="video")

    def test_missing_validation_fails(self):
        ds = GroupedDataset()
        with pytest.raises(ValueError, match="no validation set"):
            check_split(ds, *_split(ds, [0, 1], [], [4, 5]), group_by="video")

    def test_shared_frame_fails(self):
        ds = GroupedDataset()
        with pytest.raises(ValueError, match="frames are both in validation and in test"):
            check_split(ds, *_split(ds, [0, 1], [2, 3], [3, 4, 5]), group_by="video")

    def test_shared_group_fails(self):
        ds = GroupedDataset()
        # frame 3 (group g1) in test, frame 2 (group g1) in validation
        with pytest.raises(ValueError, match=r"both in validation and in test: \['g1'\]"):
            check_split(ds, *_split(ds, [0, 1], [2], [3, 4, 5]), group_by="video")

    def test_group_by_surgery_uses_surgery_id(self):
        ds = GroupedDataset(key="surgery_id")
        with pytest.raises(ValueError, match="'surgery_id'"):
            check_split(ds, *_split(ds, [0, 2], [1], [4, 5]), group_by="surgery")


# ---------------------------------------------------------------------------
# MetricManager.set_evaluable_classes / KFoldPlan.train_classes
# ---------------------------------------------------------------------------

def test_set_evaluable_classes_masks_and_restores():
    mm = MetricManager(metrics={}, num_classes=3)
    target = torch.tensor([[[[0, 1], [2, 2]]]])
    mm.update(target.clone(), target, extra=False)

    mm.set_evaluable_classes([True, False, True])
    per_class = mm.compute_per_class()
    assert np.isnan(per_class["dice_acc_class_class_1"])
    assert mm.evaluable_classes == [True, False, True]

    mm.set_evaluable_classes(None)
    assert mm.compute_per_class()["dice_acc_class_class_1"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        mm.set_evaluable_classes([True, True])


def test_kfold_train_classes_excludes_validation_and_test_groups():
    # 4 groups x 3 classes; group 3 is test, fold 0 validates on group 0
    presence = np.array([
        [1, 0, 1],
        [1, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
    ], dtype=bool)
    plan = KFoldPlan(
        n_folds=2, seed=0, test_ratio=0.25, group_ids=["a", "b", "c", "d"],
        class_names=["c0", "c1", "c2"], presence=presence, group_sizes=np.ones(4),
        pinned=[], pinned_reasons={}, test=[3], val_folds=[[0], [1, 2]],
        targets=np.zeros(3),
    )
    # class 1 only in the test group, class 2 only in the validation group of fold 0
    assert plan.train_classes(0).tolist() == [True, False, False]
    assert plan.train_classes(1).tolist() == [True, False, True]


# ---------------------------------------------------------------------------
# run_final_evaluation
# ---------------------------------------------------------------------------

class RecordingLogger:
    def __init__(self):
        self.test_artifacts = []

    def log_final_test_artifacts(self, tag, batch, class_labels=None):
        self.test_artifacts.append((tag, batch))


def _test_loader():
    return DataLoader(DeterministicSegDataset(num_samples=4, num_classes=4, seed=30), batch_size=2)


def _targets(trainer, test_mask=None):
    return [
        EvalTarget("", "validation", trainer.val_loader),
        EvalTarget("test_", "test", _test_loader(), evaluable_classes=test_mask),
    ]


class TestRunFinalEvaluation:
    def test_reports_last_and_best_on_validation_and_test(self, tmp_path: Path):
        trainer = _build_components(tmp_path, max_epochs=3)
        trainer.fit()
        last_state = {k: v.clone() for k, v in trainer.model.state_dict().items()}

        results = run_final_evaluation(
            trainer, _targets(trainer), trainer.best_checkpoint_path, log=lambda _: None
        )

        for key in ("last_metrics", "best_metrics", "test_last_metrics", "test_best_metrics",
                    "last_per_class", "test_best_per_class"):
            assert key in results, key
        assert results["best_evaluated"] is True
        assert "loss" in results["test_best_metrics"]

        # 'last' was computed with the last weights: recompute and compare
        best_state = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        trainer.model.load_state_dict(last_state)
        _, test_last, _, _ = trainer.validate(1, extra=True, loader=_test_loader())
        assert test_last["dice_acc"] == pytest.approx(results["test_last_metrics"]["dice_acc"])

        # 'best' was computed with the weights of the best checkpoint
        ckpt = load_checkpoint_file(trainer.best_checkpoint_path)
        for k, v in ckpt["model_state_dict"].items():
            assert torch.equal(best_state[k], v)

    def test_missing_best_checkpoint_is_not_reported_as_best(self, tmp_path: Path):
        trainer = _build_components(tmp_path, max_epochs=1)
        trainer.fit()
        trainer.best_checkpoint_path.unlink()

        results = run_final_evaluation(
            trainer, _targets(trainer), trainer.best_checkpoint_path, log=lambda _: None
        )
        assert results["best_evaluated"] is False
        assert "test_last_metrics" in results
        assert "best_metrics" not in results and "test_best_metrics" not in results

    def test_test_mask_applied_only_to_test_and_then_restored(self, tmp_path: Path):
        trainer = _build_components(tmp_path, max_epochs=1)
        trainer.fit()
        trainer.metric_manager.set_evaluable_classes([True, True, True, True])

        results = run_final_evaluation(
            trainer, _targets(trainer, test_mask=[True, False, True, True]),
            trainer.best_checkpoint_path, log=lambda _: None,
        )
        assert np.isnan(results["test_last_per_class"]["dice_acc_class_cls_1"])
        assert not np.isnan(results["last_per_class"]["dice_acc_class_cls_1"])
        assert trainer.metric_manager.evaluable_classes == [True, True, True, True]

    def test_test_artifacts_logged_for_both_weights(self, tmp_path: Path):
        trainer = _build_components(tmp_path, max_epochs=1)
        trainer.fit()
        trainer.qualitative_enabled = True
        trainer.qualitative_cfg = {"num_worst": 1, "num_best": 1, "num_random": 0}
        logger = RecordingLogger()

        run_final_evaluation(
            trainer, _targets(trainer), trainer.best_checkpoint_path, logger=logger,
            log=lambda _: None,
        )
        assert [tag for tag, _ in logger.test_artifacts] == ["last", "best"]
        batch = logger.test_artifacts[0][1]
        assert batch["confusion_matrix"].shape == (4, 4)
        # the confusion matrix covers the whole test set (4 images of 16x16 pixels)
        assert int(batch["confusion_matrix"].sum()) == 4 * 16 * 16


# ---------------------------------------------------------------------------
# Trainer.validate as the test pass (checks moved from the removed Tester tests)
# ---------------------------------------------------------------------------

class FakeMask2FormerWrapper(torch.nn.Module):
    """Mask2FormerWrapper contract: (images, masks=None) -> (scores, native loss)."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.is_mask2former = True
        self.conv = torch.nn.Conv2d(3, num_classes, kernel_size=1)
        self.received_masks = []

    def forward(self, images, masks=None):
        self.received_masks.append(masks is not None)
        logits = self.conv(images)
        loss = None
        if masks is not None:
            loss = torch.nn.functional.cross_entropy(logits, masks.squeeze(1)) * 0 + 7.0
        return torch.softmax(logits, dim=1), loss


class FailingLoss(torch.nn.Module):
    def forward(self, *_):
        raise AssertionError("the configured loss must not be used when the model returns one")


class TestValidateAsTestPass:
    def test_mask2former_native_loss_is_used(self, tmp_path: Path):
        trainer = _build_components(tmp_path, max_epochs=1)
        trainer.model = FakeMask2FormerWrapper()
        trainer.loss_fn = FailingLoss()

        loss, metrics, _, _ = trainer.validate(1, extra=True, loader=_test_loader())
        assert loss == pytest.approx(7.0)
        assert all(trainer.model.received_masks)
        assert not trainer.model.training
        assert np.isfinite(metrics["dice_acc"])

    def test_missing_loss_raises(self, tmp_path: Path):
        trainer = _build_components(tmp_path, max_epochs=1)
        trainer.loss_fn = None
        with pytest.raises(RuntimeError, match="no loss function"):
            trainer.validate(1, loader=_test_loader())

    @pytest.mark.parametrize("shape", [(2, 4, 16, 16), (16, 16)])
    def test_invalid_mask_shapes_raise(self, tmp_path: Path, shape):
        trainer = _build_components(tmp_path, max_epochs=1)
        batch = {"image": torch.randn(2, 3, 16, 16), "mask": torch.zeros(shape, dtype=torch.long)}
        with pytest.raises(ValueError, match="Invalid mask"):
            trainer._prepare_batch(batch)

    def test_3d_masks_are_accepted(self, tmp_path: Path):
        trainer = _build_components(tmp_path, max_epochs=1)
        images, masks = trainer._prepare_batch(
            {"image": torch.randn(2, 3, 16, 16), "mask": torch.zeros(2, 16, 16, dtype=torch.long)}
        )
        assert masks.shape == (2, 1, 16, 16)

    def test_empty_loader_gives_nan_metrics(self, tmp_path: Path):
        trainer = _build_components(tmp_path, max_epochs=1)
        empty = DataLoader(DeterministicSegDataset(num_samples=0), batch_size=2)
        loss, metrics, _, _ = trainer.validate(1, extra=True, loader=empty)
        assert loss == 0.0
        assert np.isnan(metrics["dice_acc"])


# ---------------------------------------------------------------------------
# final results on disk (validation AND test, like the train/val history in the checkpoint)
# ---------------------------------------------------------------------------

def _fake_results():
    return {
        "best_epoch": 3, "last_epoch": 5, "best_score": 0.7, "stopped_early": True,
        "best_evaluated": True,
        "history": [{"epoch": 1, "train": {"loss": 1.0}, "val": {"loss": 1.2, "dice": 0.5}}],
        "best_metrics": {"dice": 0.7},
        "best_metrics_ignored": "not a split",
        "best_per_class": {"dice_class_liver": 0.8},
        "last_metrics": {"dice": 0.6, "loss": 0.9},
        "last_per_class": {"dice_class_liver": 0.7},
        "test_best_metrics": {"dice": 0.65, "iou_classwise": 0.55, "assd": float("nan")},
        "test_best_per_class": {"dice_class_liver": 0.75, "dice_class_rare": float("nan")},
        "test_last_metrics": {"dice": 0.6},
        "test_last_per_class": {"dice_class_liver": 0.7},
    }


def test_save_final_results_writes_validation_and_test(tmp_path):
    import json

    from src.engine.evaluation import save_final_results

    path = save_final_results(_fake_results(), tmp_path / "out" / "final_results.json",
                              run_name="run_fold0")
    data = json.loads(path.read_text())          # strict JSON: NaN must have become null

    assert data["run_name"] == "run_fold0"
    assert data["best_epoch"] == 3 and data["last_epoch"] == 5 and data["stopped_early"] is True
    assert data["final"]["test_best"]["metrics"]["iou_classwise"] == 0.55
    assert data["final"]["test_best"]["metrics"]["assd"] is None
    assert data["final"]["test_best"]["per_class"]["dice_class_rare"] is None
    assert data["final"]["test_last"]["metrics"]["dice"] == 0.6
    assert data["final"]["val_best"]["metrics"]["dice"] == 0.7
    assert data["final"]["val_last"]["per_class"]["dice_class_liver"] == 0.7
    assert data["history"][0]["val"]["dice"] == 0.5


def test_save_final_results_without_best_has_no_best_entries(tmp_path):
    import json

    from src.engine.evaluation import save_final_results

    results = {k: v for k, v in _fake_results().items() if not k.startswith(("test_best", "best_"))}
    results["best_evaluated"] = False
    data = json.loads(save_final_results(results, tmp_path / "r.json").read_text())
    assert "test_best" not in data["final"] and "val_best" not in data["final"]
    assert data["best_evaluated"] is False


# ---------------------------------------------------------------------------
# train metrics use the train classes, not the validation mask
# ---------------------------------------------------------------------------

def test_train_epoch_uses_train_mask_and_restores_validation_mask(tmp_path):
    import math

    trainer = _build_components(tmp_path, max_epochs=1)
    val_mask = [True, False, True, True]              # class 1 not evaluable in validation
    trainer.metric_manager.set_evaluable_classes(val_mask)
    trainer.train_evaluable_classes = [True, True, True, True]

    _, _, train_per_class = trainer.train_epoch(1)
    assert not math.isnan(train_per_class["dice_acc_class_cls_1"])     # evaluated in train
    assert trainer.metric_manager.evaluable_classes == val_mask          # restored

    _, _, val_per_class, _ = trainer.validate(1)
    assert math.isnan(val_per_class["dice_acc_class_cls_1"])


def test_train_mask_defaults_to_every_class_with_ground_truth(tmp_path):
    import math

    trainer = _build_components(tmp_path, max_epochs=1)
    trainer.metric_manager.set_evaluable_classes([True, False, True, True])
    _, _, train_per_class = trainer.train_epoch(1)
    assert not math.isnan(train_per_class["dice_acc_class_cls_1"])
