"""Early stopping (monitor + min_delta), fixed /255 normalization and baseline config consistency."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.datasets.transformation.factory import TransformFactory
from test.test_resume import _build_components

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
DATASETS = ["cholec_seg8k", "dsad", "sarrarp50"]


# ---------------------------------------------------------------------------
# Early stopping: min_delta
# ---------------------------------------------------------------------------

class TestMinDelta:
    def _trainer(self, tmp_path: Path, mode: str, min_delta: float):
        trainer = _build_components(tmp_path, early_stopping_enabled=True)
        trainer.monitor = "dice_acc"
        trainer.monitor_mode = mode
        trainer.min_delta = min_delta
        trainer.best_score = float("inf") if mode == "min" else -float("inf")
        return trainer

    def test_max_mode_ignores_gains_below_min_delta(self, tmp_path: Path):
        trainer = self._trainer(tmp_path, "max", 0.01)
        assert trainer._update_best(1, {"dice_acc": 0.500}) is True      # first finite score
        assert trainer._update_best(2, {"dice_acc": 0.505}) is False     # +0.005 < min_delta
        assert trainer.best_score == pytest.approx(0.500)
        assert trainer.best_epoch == 1
        assert trainer._update_best(3, {"dice_acc": 0.520}) is True      # +0.020 > min_delta
        assert trainer.best_score == pytest.approx(0.520)
        assert trainer.best_epoch == 3

    def test_gain_equal_to_min_delta_is_not_an_improvement(self, tmp_path: Path):
        trainer = self._trainer(tmp_path, "max", 0.25)
        trainer._update_best(1, {"dice_acc": 0.5})
        assert trainer._update_best(2, {"dice_acc": 0.75}) is False

    def test_min_mode(self, tmp_path: Path):
        trainer = self._trainer(tmp_path, "min", 0.1)
        assert trainer._update_best(1, {"dice_acc": 1.0}) is True
        assert trainer._update_best(2, {"dice_acc": 0.95}) is False
        assert trainer._update_best(3, {"dice_acc": 0.8}) is True

    def test_zero_min_delta_keeps_strict_improvement(self, tmp_path: Path):
        trainer = self._trainer(tmp_path, "max", 0.0)
        trainer._update_best(1, {"dice_acc": 0.5})
        assert trainer._update_best(2, {"dice_acc": 0.5}) is False
        assert trainer._update_best(3, {"dice_acc": 0.5001}) is True

    def test_nan_is_never_an_improvement(self, tmp_path: Path):
        trainer = self._trainer(tmp_path, "max", 0.01)
        assert trainer._update_best(1, {"dice_acc": float("nan")}) is False


# ---------------------------------------------------------------------------
# HD95 during the training: every hd95_freq epochs + every epoch that may be the last one
# ---------------------------------------------------------------------------

class TestHD95Schedule:
    def _trainer(self, tmp_path: Path, hd95_freq=10, patience=10, max_epochs=50, eval_freq=1,
                 early_stopping=True):
        trainer = _build_components(tmp_path, early_stopping_enabled=early_stopping)
        trainer.hd95_freq = hd95_freq
        trainer.patience = patience
        trainer.max_epochs = max_epochs
        trainer.eval_freq = eval_freq
        trainer.epochs_without_improvement = 0
        return trainer

    def test_periodic_epochs(self, tmp_path: Path):
        trainer = self._trainer(tmp_path)
        assert trainer._hd95_due(10) and trainer._hd95_due(20)
        assert not trainer._hd95_due(7)

    def test_epoch_that_can_trigger_early_stopping(self, tmp_path: Path):
        # 9 epochs without improvement: if epoch 27 does not improve either, training stops there
        trainer = self._trainer(tmp_path)
        trainer.epochs_without_improvement = 9
        assert trainer._hd95_due(27)
        trainer.epochs_without_improvement = 8
        assert not trainer._hd95_due(27)

    def test_no_early_stopping_means_no_extra_epoch(self, tmp_path: Path):
        trainer = self._trainer(tmp_path, early_stopping=False)
        trainer.early_stopping_enabled = False
        trainer.epochs_without_improvement = 9
        assert not trainer._hd95_due(27)

    def test_last_validated_epoch(self, tmp_path: Path):
        assert self._trainer(tmp_path)._hd95_due(49) is False
        assert self._trainer(tmp_path)._hd95_due(50) is True
        # eval_freq=4, max_epochs=50: epoch 48 is the last validated one
        assert self._trainer(tmp_path, eval_freq=4)._hd95_due(48) is True

    def test_zero_frequency_disables_hd95_during_training(self, tmp_path: Path):
        trainer = self._trainer(tmp_path, hd95_freq=0)
        trainer.epochs_without_improvement = 9
        assert not trainer._hd95_due(50)
        assert not trainer._hd95_due(27)


# ---------------------------------------------------------------------------
# ReduceLROnPlateau: stepped with the monitored validation metric
# ---------------------------------------------------------------------------

class TestPlateauScheduler:
    def test_lr_halved_when_validation_loss_does_not_improve(self, tmp_path: Path):
        from test.test_resume import NonImprovingLoss

        ref: dict = {}
        trainer = _build_components(tmp_path, max_epochs=4, loss_fn=NonImprovingLoss(ref))
        ref["trainer"] = trainer
        trainer.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            trainer.optimizer, mode="min", factor=0.5, patience=0
        )
        trainer.fit()
        # val loss: best at epoch 1, worse at 2, 3, 4 -> halved three times
        assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(1e-3 / 8)

    def test_unknown_scheduler_monitor_fails(self, tmp_path: Path):
        trainer = _build_components(tmp_path)
        with pytest.raises(ValueError, match="scheduler_monitor"):
            trainer._resolve_scheduler_monitor("not_a_metric")


# ---------------------------------------------------------------------------
# Resize interpolation: configurable for the image, always nearest for the mask
# ---------------------------------------------------------------------------

class TestResizeInterpolation:
    @pytest.mark.parametrize("interpolation", ["bilinear", "bicubic"])
    def test_mask_keeps_only_existing_labels(self, interpolation):
        cfg = OmegaConf.create({
            "preprocessing": {
                "image": {"size": [16, 24], "channel_first": True, "dtype": "float32",
                          "normalize": True, "interpolation": interpolation},
                "mask": {"channel_first": True, "dtype": "int64"},
            },
            "model": {"pretrained": {"enabled": False}},
        })
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
        mask = rng.integers(0, 3, size=(37, 53)).astype(np.int64) * 5      # labels 0, 5, 10
        out = TransformFactory(cfg).build_test_transform()({"image": image, "mask": mask})
        assert set(np.unique(np.asarray(out["mask"]))) <= {0, 5, 10}
        assert tuple(np.asarray(out["image"]).shape[-2:]) == (16, 24)

    def test_unknown_interpolation_fails(self):
        cfg = OmegaConf.create({
            "preprocessing": {"image": {"size": [16, 24], "interpolation": "lanczos"}, "mask": {}},
            "model": {"pretrained": {"enabled": False}},
        })
        with pytest.raises(ValueError, match="interpolation"):
            TransformFactory(cfg).build_test_transform()


# ---------------------------------------------------------------------------
# Normalization: fixed x / 255, independent of the content of the frame
# ---------------------------------------------------------------------------

def _factory(size=(8, 8)) -> TransformFactory:
    cfg = OmegaConf.create({
        "preprocessing": {
            "image": {"size": list(size), "channel_first": True, "dtype": "float32", "normalize": True},
            "mask": {"channel_first": True, "dtype": "long"},
        },
        "augmentation": {"train": {"enabled": False}},
    })
    return TransformFactory(cfg)


class TestNormalization:
    def test_image_is_divided_by_255(self):
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
        mask = rng.integers(0, 3, size=(8, 8), dtype=np.uint8)
        out = _factory().build_val_transform()({"image": image, "mask": mask})
        expected = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
        assert out["image"].shape == (3, 8, 8)
        assert torch.allclose(torch.as_tensor(out["image"]), expected, atol=1e-6)

    def test_result_does_not_depend_on_the_dynamic_range_of_the_frame(self):
        """A dark frame must stay dark (a per-image min-max would stretch it to [0, 1])."""
        mask = np.zeros((8, 8), dtype=np.uint8)
        dark = np.full((8, 8, 3), 40, dtype=np.uint8)
        dark[0, 0] = 60
        out = _factory().build_val_transform()({"image": dark, "mask": mask})
        image = torch.as_tensor(out["image"])
        assert image.max().item() == pytest.approx(60 / 255.0, abs=1e-6)
        assert image.min().item() == pytest.approx(40 / 255.0, abs=1e-6)

    def test_mask_is_untouched(self):
        mask = np.arange(64, dtype=np.uint8).reshape(8, 8) % 5
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        out = _factory().build_val_transform()({"image": image, "mask": mask})
        assert torch.equal(torch.as_tensor(out["mask"]).squeeze(0).long(), torch.from_numpy(mask).long())


# ---------------------------------------------------------------------------
# Baseline configs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dataset", DATASETS)
class TestBaselineConfigs:
    def _training(self, dataset):
        # composed with Hydra: the recipe is inherited from training/baseline/default.yaml
        with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
            return compose("config", overrides=[f"training=baseline/{dataset}"]).train

    def test_effective_batch_12_with_accumulation(self, dataset):
        train = self._training(dataset)
        assert train.batch_size == 4
        assert train.accumulation_steps == 3

    def test_dice_loss_is_per_image(self, dataset):
        # batch=False: the loss does not depend on the micro-batch size
        assert self._training(dataset).loss.batch is False

    def test_early_stopping_monitors_accumulated_dice_with_min_delta(self, dataset):
        stopping = self._training(dataset).early_stopping
        assert stopping.enabled is True
        assert stopping.monitor == "dice_acc"
        assert stopping.mode == "max"
        assert stopping.min_delta > 0


class TestSarrarp50Size:
    def test_size_keeps_the_16_9_aspect_ratio_and_is_divisible_by_32(self):
        cfg = OmegaConf.load(CONFIG_DIR / "dataset" / "baseline" / "sarrarp50.yaml")
        height, width = cfg.preprocessing.image.size
        assert (height, width) == (384, 672)
        assert height % 32 == 0 and width % 32 == 0
        assert abs(width / height - 1920 / 1080) < 0.03


# ---------------------------------------------------------------------------
# RandColorJitterd: seeded by the MONAI random state
# ---------------------------------------------------------------------------

class TestColorJitterSeeding:
    def _run(self, seed):
        from src.datasets.transformation.factory import RandColorJitterd

        transform = RandColorJitterd(
            keys=["image"], brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05, prob=1.0
        )
        transform.set_random_state(seed=seed)
        image = torch.rand(3, 8, 8, generator=torch.Generator().manual_seed(0))
        return [transform({"image": image})["image"] for _ in range(3)], image

    def test_same_seed_same_output_and_different_seed_differs(self):
        a, _ = self._run(1)
        b, _ = self._run(1)
        c, _ = self._run(2)
        assert all(torch.equal(x, y) for x, y in zip(a, b))
        assert not torch.equal(a[0], c[0])

    def test_output_stays_in_range_and_prob_zero_is_identity(self):
        from src.datasets.transformation.factory import RandColorJitterd

        outputs, image = self._run(3)
        assert all(0.0 <= float(o.min()) and float(o.max()) <= 1.0 for o in outputs)
        off = RandColorJitterd(keys=["image"], brightness=0.5, prob=0.0)
        assert torch.equal(off({"image": image})["image"], image)


# ---------------------------------------------------------------------------
# monitor must be a metric produced at EVERY validation epoch
# ---------------------------------------------------------------------------

def _distance_metrics():
    from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric

    return {
        "dice": DiceMetric(include_background=True, reduction="mean"),
        "hd95": HausdorffDistanceMetric(include_background=True, percentile=95, reduction="mean"),
        "assd": SurfaceDistanceMetric(include_background=True, symmetric=True, reduction="mean"),
    }


@pytest.mark.parametrize("monitor", ["fps", "hd95", "assd", "hd95_std", "assd_std"])
def test_monitor_not_produced_every_epoch_fails_at_init(tmp_path, monitor):
    from test.test_resume import _build_components

    with pytest.raises(ValueError, match="not available"):
        _build_components(tmp_path, monitor=monitor, metrics=_distance_metrics())


@pytest.mark.parametrize("monitor", ["loss", "dice", "dice_std", "dice_classwise", "dice_acc"])
def test_per_epoch_monitor_is_accepted(tmp_path, monitor):
    from test.test_resume import _build_components

    trainer = _build_components(tmp_path, monitor=monitor, metrics=_distance_metrics())
    assert trainer.monitor == monitor
