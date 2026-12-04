"""Evaluation pass of a segmentation model on a data loader.

Used by the Trainer (validation epochs, final evaluation) and by the scripts that re-evaluate a
trained checkpoint (scripts/eval_*.py), so both compute the forward pass, the loss and the metrics
in exactly the same way: no optimizer or Trainer is needed to evaluate a checkpoint.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

import torch
from tqdm import tqdm

from src.engine.losses import IGNORE_LABEL
from src.utils.qualitative import QualitativeSampler

# called once per batch with (predictions, masks, batch): class scores at the model input size,
# [B, 1, H, W] masks and the raw batch (e.g. "mask_native"), before the metrics are updated
BatchHook = Callable[[torch.Tensor, torch.Tensor, dict[str, Any]], None]


def to_native_resolution(
    scores: torch.Tensor, native_size: tuple[int, int], valid_region=None
) -> torch.Tensor:
    """Class scores at the model input -> class scores at the native frame size.

    The padding added by the preprocessing is cropped first (it is not part of the frame), then
    the scores are upsampled bilinearly; the argmax is taken by the metrics afterwards.
    """
    if valid_region is not None:
        scores = valid_region.crop(scores)
    if tuple(scores.shape[-2:]) == tuple(native_size):
        return scores
    return torch.nn.functional.interpolate(
        scores.float(), size=tuple(int(v) for v in native_size), mode="bilinear", align_corners=False
    )


def prepare_batch(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Images and [B, 1, H, W] class-index masks of a batch, on ``device``."""
    images = batch["image"].to(device, non_blocking=True)
    masks = batch["mask"].to(device, non_blocking=True)

    # Semantic segmentation masks: [B, H, W] -> [B, 1, H, W]
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)
    if masks.ndim != 4:
        raise ValueError(
            f"Invalid mask shape: {tuple(masks.shape)}. "
            "Expected [B, 1, H, W] for multiclass semantic segmentation."
        )
    if masks.shape[1] != 1:
        raise ValueError(
            f"Invalid mask channel dimension: {tuple(masks.shape)}. "
            "Expected [B, 1, H, W], not one-hot [B, C, H, W]."
        )
    return images, masks


class Evaluator:
    """Forward pass, loss and metric accumulation of ``model`` over a data loader.

    ``ignored_classes`` (data.training_classes=evaluated): classes left out of the training,
    removed from the loss targets and never predicted. ``qualitative_cfg`` enables the sampler of
    the qualitative examples (None = disabled).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        metric_manager: Any,
        precision: str = "32",
        loss_fn: Any = None,
        ignored_classes: Iterable[int] = (),
        qualitative_cfg: Any = None,
        seed: int = 0,
        num_classes: int | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.metric_manager = metric_manager
        self.precision = str(precision)
        self.loss_fn = loss_fn
        self.ignored_classes = [int(c) for c in ignored_classes]
        self.qualitative_cfg = qualitative_cfg
        self.seed = int(seed)
        self.num_classes = int(num_classes if num_classes is not None else metric_manager.num_classes)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def prepare_batch(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        return prepare_batch(batch, self.device)

    def autocast(self):
        enabled = self.precision == "16-mixed" and self.device.type == "cuda"
        return torch.amp.autocast(device_type="cuda", enabled=enabled)

    def loss_targets(self, masks: torch.Tensor) -> torch.Tensor:
        """Masks for the loss: pixels of the ignored training classes -> IGNORE_LABEL.

        The original masks are left untouched (the metrics use them)."""
        if not self.ignored_classes:
            return masks
        ignored = torch.isin(masks, torch.as_tensor(self.ignored_classes, device=masks.device))
        return masks.masked_fill(ignored, IGNORE_LABEL)

    def mask_excluded(self, scores: torch.Tensor) -> torch.Tensor:
        """Class scores with the ignored training classes pushed to a very low value, so the
        softmax is over the trained classes only and they are never predicted."""
        if not self.ignored_classes:
            return scores
        scores = scores.clone()
        scores[:, self.ignored_classes] = -1.0e4      # representable in float16
        return scores

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Class scores [B, C, H, W] and, for Mask2Former with masks, its own loss."""
        if getattr(self.model, "is_mask2former", False):
            targets = self.loss_targets(masks) if masks is not None else None
            predictions, loss = self.model(images, targets)
            return self.mask_excluded(predictions), loss
        return self.mask_excluded(self.model(images)), None

    def forward_with_loss(
        self, images: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Class scores and loss: the model's own (Mask2Former) or ``loss_fn``."""
        predictions, loss = self.forward(images, masks)
        if loss is None:
            if self.loss_fn is None:
                raise RuntimeError("Model returned no loss and no loss function is configured.")
            loss = self.loss_fn(predictions, self.loss_targets(masks))
        return predictions, loss

    # ------------------------------------------------------------------
    # Evaluation pass
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(
        self,
        loader: Any,
        extra: bool = True,
        desc: str = "Eval",
        batch_hook: BatchHook | None = None,
    ) -> tuple[float, dict[str, float], dict[str, float], dict[str, Any] | None]:
        """Loss, metrics, per-class metrics and qualitative examples of ``model`` on ``loader``.

        ``extra`` enables the expensive metrics (HD95 / ASSD). Batches holding ``mask_native``
        (evaluation.native_resolution) are scored against the native-size annotation.
        """
        self.model.eval()
        self.metric_manager.reset()

        running_loss = 0.0
        num_batches = 0

        sampler = None
        if self.qualitative_cfg is not None:
            sampler = QualitativeSampler.from_config(
                self.qualitative_cfg, self.num_classes, seed=self.seed,
                # same classes left out of the evaluation as the metrics (data.excluded_classes)
                ignore_classes=getattr(self.metric_manager, "excluded_classes", ()),
            )

        progress = tqdm(loader, desc=desc, leave=False)
        for batch in progress:
            images, masks = self.prepare_batch(batch)

            with self.autocast():
                predictions, loss = self.forward_with_loss(images, masks)

            if batch_hook is not None:
                batch_hook(predictions.detach(), masks, batch)

            if "mask_native" in batch:
                # evaluation.native_resolution: metrics against the original annotation
                native_masks = batch["mask_native"].to(self.device, non_blocking=True).long()
                if native_masks.ndim == 3:
                    native_masks = native_masks.unsqueeze(1)
                native_scores = to_native_resolution(
                    predictions.detach(), native_masks.shape[-2:], self.metric_manager.valid_region
                )
                self.metric_manager.update(native_scores, native_masks, extra=extra, native=True)
            else:
                self.metric_manager.update(predictions.detach(), masks.detach(), extra=extra)

            running_loss += loss.detach().item()
            num_batches += 1

            if sampler is not None:
                sampler.update(images, masks, predictions.detach())

            progress.set_postfix(loss=f"{loss.item():.4f}")

        metrics = self.metric_manager.compute()
        loss_value = running_loss / max(num_batches, 1)
        per_class = self.metric_manager.compute_per_class()

        qualitative_batch = sampler.result() if sampler is not None else None
        if qualitative_batch is not None:
            # same matrix the accumulated Dice/IoU are computed from
            qualitative_batch["confusion_matrix"] = self.metric_manager.confusion_matrix().numpy()

        return loss_value, metrics, per_class, qualitative_batch
