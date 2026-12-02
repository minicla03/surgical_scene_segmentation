"""Losses with an ignore label (training on a subset of the classes).

``data.training_classes=evaluated`` (CholecSeg8k, 9 classes of Grammatikopoulou et al. and
de Jong et al.): the ground-truth pixels of ``data.excluded_classes`` are set to ``IGNORE_LABEL``
for the loss only. They give no loss and no gradient; the metrics still see the original masks
(and ignore those pixels, see src/metrics/metric_manager.py).
"""
from __future__ import annotations

import torch
from monai.losses import DiceLoss, FocalLoss
from monai.networks.utils import one_hot

# Label of the pixels that must not contribute to the loss (outside every class id).
IGNORE_LABEL = 255


class IgnoreLabelDiceFocalLoss(torch.nn.Module):
    """``monai.losses.DiceFocalLoss`` (softmax, one-hot target) with an ignore label.

    Identical to DiceFocalLoss when no pixel carries ``ignore_label``. Ignored pixels are removed
    from both terms: the softmax probabilities and the one-hot target are zeroed there before the
    Dice sums, and the focal term is averaged over the valid pixels only.
    """

    def __init__(
        self,
        include_background: bool = True,
        to_onehot_y: bool = True,
        softmax: bool = True,
        sigmoid: bool = False,
        gamma: float = 2.0,
        batch: bool = False,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
        reduction: str = "mean",
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
        ignore_label: int = IGNORE_LABEL,
    ) -> None:
        super().__init__()
        if not softmax or sigmoid or not to_onehot_y or reduction != "mean":
            raise ValueError(
                "IgnoreLabelDiceFocalLoss supports only softmax=True, sigmoid=False, "
                "to_onehot_y=True and reduction='mean' (the baseline loss)."
            )
        self.ignore_label = int(ignore_label)
        self.lambda_dice = float(lambda_dice)
        self.lambda_focal = float(lambda_focal)
        # same terms as DiceFocalLoss; the softmax is applied here, before the masking
        self.dice = DiceLoss(
            include_background=include_background, to_onehot_y=False, softmax=False,
            batch=batch, smooth_nr=smooth_nr, smooth_dr=smooth_dr, reduction="mean",
        )
        self.focal = FocalLoss(
            include_background=include_background, to_onehot_y=False, gamma=gamma, reduction="none",
        )

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == input.ndim - 1:
            target = target.unsqueeze(1)
        valid = (target != self.ignore_label)                               # [B,1,H,W]
        labels = target.masked_fill(~valid, 0).long()
        onehot = one_hot(labels, num_classes=input.shape[1]) * valid        # [B,C,H,W]
        validf = valid.to(input.dtype)

        probs = torch.softmax(input.float(), dim=1) * validf
        dice = self.dice(probs, onehot.float())

        focal = self.focal(input.float(), onehot.float())                   # [B,C',H,W]
        weight = validf.expand_as(focal)
        focal = (focal * weight).sum() / weight.sum().clamp(min=1.0)

        return self.lambda_dice * dice + self.lambda_focal * focal
