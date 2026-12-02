"""Evaluation at the native frame resolution (evaluation.native_resolution)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.datasets.transformation.factory import TransformFactory
from src.engine.trainer import to_native_resolution
from src.metrics.metric_manager import MetricManager, ValidRegion


def _cfg(native: bool, padding: bool = False):
    return OmegaConf.create({
        "preprocessing": {
            "image": {"size": [20, 30], "channel_first": True, "dtype": "float32", "normalize": True},
            "mask": {"channel_first": True, "dtype": "int64"},
            "padding": {"enabled": padding, "divisor": 16},
        },
        "augmentation": {"train": {"enabled": False}},
        "evaluation": {"native_resolution": native},
        "model": {"pretrained": {"enabled": False}},
    })


def _sample():
    rng = np.random.default_rng(0)
    return {"image": rng.integers(0, 256, (48, 85, 3), dtype=np.uint8),
            "mask": rng.integers(0, 4, (48, 85)).astype(np.int64)}


def test_val_and_test_keep_the_native_mask():
    factory = TransformFactory(_cfg(native=True))
    for transform in (factory.build_val_transform(), factory.build_test_transform()):
        sample = _sample()
        out = transform(dict(sample))
        native = torch.as_tensor(out["mask_native"])
        assert tuple(native.shape) == (1, 48, 85)
        assert native.dtype == torch.long
        np.testing.assert_array_equal(native[0].numpy(), sample["mask"])
        assert tuple(np.asarray(out["mask"]).shape[-2:]) == (20, 30)


def test_train_and_default_have_no_native_mask():
    assert "mask_native" not in TransformFactory(_cfg(native=True)).build_train_transform()(_sample())
    assert "mask_native" not in TransformFactory(_cfg(native=False)).build_val_transform()(_sample())


def test_to_native_resolution_crops_padding_then_upsamples():
    region = ValidRegion(padded_size=(32, 32), top=6, left=1, height=20, width=30)
    scores = torch.zeros(2, 3, 32, 32)
    scores[:, 2, 6:26, 1:31] = 1.0          # class 2 everywhere inside the frame
    scores[:, 1, :6] = 5.0                  # padding rows say class 1: must be cropped away
    out = to_native_resolution(scores, (48, 85), region)
    assert tuple(out.shape) == (2, 3, 48, 85)
    assert bool((out.argmax(1) == 2).all())


def test_metric_manager_skips_the_crop_on_native_tensors():
    region = ValidRegion(padded_size=(32, 32), top=6, left=1, height=20, width=30)
    m = MetricManager(metrics={}, num_classes=3, valid_region=region)
    target = torch.randint(0, 3, (1, 1, 48, 85))
    m.update(target.clone(), target, extra=False, native=True)
    assert int(m.confusion_matrix().sum()) == 48 * 85
    with pytest.raises(ValueError):
        m.update(target.clone(), target, extra=False)   # not padded-size: the crop refuses it


def test_trainer_validates_against_the_native_masks(tmp_path):
    from torch.utils.data import DataLoader, Dataset

    from test.test_resume import DeterministicSegDataset, _build_components

    class WithNative(Dataset):
        """16x16 inputs; the native annotation is 3x larger (48x48, nearest)."""

        def __init__(self, base):
            self.base = base

        def __len__(self):
            return len(self.base)

        def __getitem__(self, i):
            s = dict(self.base[i])
            s["mask_native"] = s["mask"].repeat_interleave(3, -1).repeat_interleave(3, -2)
            return s

    trainer = _build_components(tmp_path)
    loader = DataLoader(WithNative(DeterministicSegDataset(num_samples=4, seed=20)), batch_size=2)
    trainer.validate(1, extra=False, loader=loader)
    assert int(trainer.metric_manager.confusion_matrix().sum()) == 4 * 48 * 48
