"""Training on the 9 evaluated CholecSeg8k classes: the excluded classes are ignored in the loss
and can never be predicted (data.training_classes=evaluated)."""
from __future__ import annotations

import pytest
import torch
from monai.losses import DiceFocalLoss

from src.engine.losses import IGNORE_LABEL, IgnoreLabelDiceFocalLoss

KW = dict(include_background=True, to_onehot_y=True, softmax=True, gamma=2.0, batch=False,
          lambda_dice=0.5, lambda_focal=0.5, reduction="mean")


def _data(c=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(2, c, 8, 8, generator=g)
    target = torch.randint(0, c, (2, 1, 8, 8), generator=g)
    return logits, target


def test_equals_monai_dice_focal_without_ignored_pixels():
    logits, target = _data()
    assert IgnoreLabelDiceFocalLoss(**KW)(logits, target).item() == pytest.approx(
        DiceFocalLoss(**KW)(logits, target).item(), rel=1e-5)


def test_ignored_pixels_do_not_change_the_loss():
    logits, target = _data()
    target[:, :, :2, :] = IGNORE_LABEL
    loss_fn = IgnoreLabelDiceFocalLoss(**KW)
    other = logits.clone()
    other[:, :, :2, :] = torch.randn_like(other[:, :, :2, :]) * 10   # change only ignored pixels
    assert loss_fn(logits, target).item() == pytest.approx(loss_fn(other, target).item(), rel=1e-6)


def test_ignored_pixels_get_no_gradient():
    logits, target = _data()
    target[:, :, :2, :] = IGNORE_LABEL
    logits.requires_grad_(True)
    IgnoreLabelDiceFocalLoss(**KW)(logits, target).backward()
    assert torch.all(logits.grad[:, :, :2, :] == 0)
    assert logits.grad[:, :, 2:, :].abs().sum() > 0


def test_rejects_unsupported_options():
    with pytest.raises(ValueError, match="softmax"):
        IgnoreLabelDiceFocalLoss(**{**KW, "softmax": False, "sigmoid": True})


# ---------------------------------------------------------------------------
# Trainer: loss targets and logit masking
# ---------------------------------------------------------------------------

def test_trainer_masks_excluded_channels_and_loss_targets(tmp_path):
    from test.test_resume import _build_components

    trainer = _build_components(tmp_path, max_epochs=1)
    trainer.train_ignored_classes = [2]
    masks = torch.tensor([[[[0, 1], [2, 3]]]])
    targets = trainer._loss_targets(masks)
    assert targets.tolist() == [[[[0, 1], [IGNORE_LABEL, 3]]]]
    assert masks.tolist() == [[[[0, 1], [2, 3]]]]                       # metrics keep the GT
    logits = torch.zeros(1, 4, 2, 2)
    logits[:, 2] = 100.0                                                 # would win the argmax
    assert 2 not in trainer._mask_excluded(logits).argmax(1).unique().tolist()


def test_trainer_without_ignored_classes_is_unchanged(tmp_path):
    from test.test_resume import _build_components

    trainer = _build_components(tmp_path, max_epochs=1)
    masks = torch.tensor([[[[0, 1], [2, 3]]]])
    logits = torch.randn(1, 4, 2, 2)
    assert trainer._loss_targets(masks) is masks
    assert trainer._mask_excluded(logits) is logits


def test_trainer_trains_one_epoch_with_ignored_class(tmp_path):
    from test.test_resume import _build_components

    trainer = _build_components(tmp_path, max_epochs=1, loss_fn=None)
    trainer.loss_fn = IgnoreLabelDiceFocalLoss(**KW)
    trainer.train_ignored_classes = [3]
    loss, _, _ = trainer.train_epoch(1)
    assert torch.isfinite(torch.tensor(loss))


# ---------------------------------------------------------------------------
# Mask2Former: ignored pixels are in no target mask
# ---------------------------------------------------------------------------

def test_mask2former_targets_skip_ignore_label():
    from src.models.mask2former_wrapper import Mask2FormerWrapper

    wrapper = Mask2FormerWrapper.__new__(Mask2FormerWrapper)
    target = torch.tensor([[[[0, 1], [IGNORE_LABEL, 1]]]])
    masks, classes = Mask2FormerWrapper._build_targets(wrapper, target)
    assert classes[0].tolist() == [0, 1]
    assert masks[0].sum().item() == 3                                    # the ignored pixel is in no mask
