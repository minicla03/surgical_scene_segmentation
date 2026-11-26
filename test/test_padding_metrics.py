"""Padding added by the preprocessing never enters the metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.datasets.transformation.factory import TransformFactory
from src.metrics.metric_manager import MetricManager, ValidRegion

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _cfg(size, enabled=True, divisor=16):
    return OmegaConf.create({
        "preprocessing": {
            "image": {"size": list(size), "channel_first": True, "dtype": "float32", "normalize": True},
            "mask": {"channel_first": True, "dtype": "long"},
            "padding": {"enabled": enabled, "divisor": divisor},
        },
        "augmentation": {"train": {"enabled": False}},
        "model": {},
    })


@pytest.mark.parametrize("size", [(240, 427), (237, 421), (100, 33)])
def test_valid_region_matches_the_real_padding_transform(size):
    factory = TransformFactory(_cfg(size))
    region = factory.valid_region()
    assert region is not None

    # a frame of ones: after resize + pad, the ones are exactly the valid region
    raw = {"image": np.full((*size, 3), 255, dtype=np.uint8), "mask": np.ones(size, dtype=np.int64)}
    out = factory.build_test_transform()(raw)
    mask = torch.as_tensor(out["mask"])
    assert tuple(mask.shape[-2:]) == region.padded_size
    assert torch.all(region.crop(mask) == 1)
    assert int(mask.sum()) == size[0] * size[1]   # nothing outside the region


@pytest.mark.parametrize("size,enabled", [((240, 432), True), ((240, 427), False)])
def test_no_region_without_padding(size, enabled):
    assert TransformFactory(_cfg(size, enabled=enabled)).valid_region() is None


def test_cholecseg8k_config_adds_no_padding():
    cfg = OmegaConf.load(CONFIG_DIR / "dataset/baseline/cholec_seg8k.yaml")
    assert list(cfg.preprocessing.image.size) == [240, 432]
    assert TransformFactory(cfg).valid_region() is None


def test_padded_pixels_do_not_count():
    region = ValidRegion(padded_size=(4, 6), top=0, left=1, height=4, width=4)
    target = torch.zeros(1, 1, 4, 6, dtype=torch.long)
    target[..., 1:5] = 1                      # real frame is all class 1, padding is class 0
    pred = target.clone()
    pred[..., 0] = 1                          # wrong on a padded column

    with_region = MetricManager(metrics={}, num_classes=2, valid_region=region)
    with_region.update(pred, target, extra=False)
    per_class = with_region.compute_per_class()
    assert per_class["dice_acc_class_class_1"] == pytest.approx(1.0)
    assert np.isnan(per_class["dice_acc_class_class_0"])     # background only in the padding
    assert int(with_region.confusion_matrix().sum()) == 16

    without = MetricManager(metrics={}, num_classes=2)
    without.update(pred, target, extra=False)
    assert without.compute_per_class()["dice_acc_class_class_1"] < 1.0


def test_crop_rejects_unexpected_size():
    region = ValidRegion(padded_size=(4, 6), top=0, left=1, height=4, width=4)
    with pytest.raises(ValueError, match="Expected spatial size"):
        region.crop(torch.zeros(1, 1, 4, 5))
