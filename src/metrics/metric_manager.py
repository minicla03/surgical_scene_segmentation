"""Segmentation metrics shared by every model (see docs/metrics_convention.md).

Three families are computed from the same predictions:

* ``dice`` / ``iou`` (and any other MONAI metric in the config): **per image**, then averaged
  over the images in which the class is present in the ground truth.
* ``dice_acc`` / ``iou_acc``: **accumulated** over the whole evaluated set through a
  confusion matrix (TP / FP / FN summed over all pixels of all images).
* ``dice_classwise`` / ``iou_classwise``: the same per-image values averaged per class first
  (over the images where the class is present), then over the evaluable classes.
* ``hd95`` (``HausdorffDistanceMetric``) and ``assd`` (``SurfaceDistanceMetric`` with
  ``symmetric=True``, the average symmetric surface distance of de Jong et al.): per image, in
  pixels, with the conventions below. They are expensive, so they are skipped when
  ``update(..., extra=False)`` is used.
* ``<metric>_std`` for every per-image metric: standard deviation over the images of the
  per-image value (mean over the evaluable classes of the image), i.e. the "± SD" of de Jong et
  al.; sample SD (n-1), NaN with fewer than two images.

Besides the metrics, ``compute_per_class`` also reports ``pred_pixels`` and
``pred_pixel_percentage``: how many pixels are assigned to each class, for ALL classes. They are
the figure to report for the classes that are N/A (absent from the validation ground truth), whose
Dice is excluded from the averages even when the model predicts them.

Common rule: a class with no ground-truth pixels is N/A (NaN), never 0, and it is left out of
every average. Classes flagged as not evaluable (``evaluable_classes``, e.g. a K-fold fold in
which the class is missing from train or validation) are NaN as well.

Padding added by the preprocessing (``valid_region``) is cropped away before every metric.

``excluded_classes`` (e.g. the four low-prevalence CholecSeg8k classes, to evaluate on the nine
classes of the literature) are N/A in every metric, whatever the evaluable mask, and their
ground-truth pixels are ignored like the padding: a prediction on them is neither a true nor a
false positive of any class (pixels removed from the confusion matrix, zeroed in the one-hot
maps of the per-image metrics).
"""
from __future__ import annotations

import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from monai.metrics import HausdorffDistanceMetric, SurfaceDistanceMetric
from monai.networks.utils import one_hot

ACCUMULATED_METRICS = ("dice_acc", "iou_acc")
# Class-wise mean of a per-image metric: per class over the images where it is present, then
# over the evaluable classes (the mIoU of Grammatikopoulou et al.). The plain key (``iou``) is
# the image-first mean (classes of each image, then images), like MONAI ``reduction="mean"``.
CLASSWISE_SUFFIX = "_classwise"
# Standard deviation over the images of the per-image macro (de Jong et al.: mean ± SD).
STD_SUFFIX = "_std"
DISTANCE_METRICS = (HausdorffDistanceMetric, SurfaceDistanceMetric)


@dataclass(frozen=True)
class ValidRegion:
    """Region of the (padded) network input that holds the real frame.

    Padding added by the preprocessing is not part of the frame: predictions and targets are
    cropped to this region before any metric, so the padded pixels never count (they would
    otherwise be free background pixels).
    """

    padded_size: tuple[int, int]   # (H, W) of the tensors the metrics receive
    top: int
    left: int
    height: int
    width: int

    def crop(self, tensor: torch.Tensor) -> torch.Tensor:
        if tuple(tensor.shape[-2:]) != tuple(self.padded_size):
            raise ValueError(
                f"Expected spatial size {tuple(self.padded_size)} (padded input), "
                f"got {tuple(tensor.shape[-2:])}."
            )
        return tensor[..., self.top:self.top + self.height, self.left:self.left + self.width]


class MetricManager:
    def __init__(
        self,
        metrics: dict[str, Any],
        num_classes: int,
        dataset_name: str | None = None,
        class_names: dict[int, str] | None = None,
        evaluable_classes: Sequence[bool] | None = None,
        valid_region: ValidRegion | None = None,
        excluded_classes: Sequence[int] | None = None,
    ) -> None:
        """
        ``evaluable_classes`` (length ``num_classes``) marks the classes that can be
        evaluated in this run (e.g. in a K-fold fold). The others are reported as NaN
        per class and excluded from the macro average.

        ``valid_region``: when the preprocessing pads the frames, the region holding the real
        frame; every metric is computed on it only (None = no padding, whole tensor).
        """

        self.metrics = metrics
        self.num_classes = num_classes
        self.valid_region = valid_region
        excluded = sorted({int(c) for c in (excluded_classes or [])})
        if any(not 0 <= c < num_classes for c in excluded):
            raise ValueError(f"excluded_classes {excluded} out of range for {num_classes} classes.")
        self.excluded_classes = excluded
        self._excluded_ids = torch.as_tensor(excluded, dtype=torch.long)
        self._requested_mask: list[bool] | None = None
        self._eval_mask: torch.Tensor | None = None
        self.set_evaluable_classes(evaluable_classes)
        self.dataset_name = dataset_name
        self.class_names = class_names or {i: f"class_{i}" for i in range(num_classes)}

        # metrics that are expensive and need special handling (HD95, ASSD)
        self._distance_names = {
            name for name, metric in metrics.items() if isinstance(metric, DISTANCE_METRICS)
        }

        self._num_updates = 0
        self._confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
        self._distance_gt_present: list[torch.Tensor] = []
        self._image_diagonal = 0.0

    # ------------------------------------------------------------------
    # Bookkeeping
    # ------------------------------------------------------------------
    @property
    def names(self) -> list[str]:
        names = list(self.metrics)
        names.extend(ACCUMULATED_METRICS)
        names.extend(f"{n}{CLASSWISE_SUFFIX}" for n in self.metrics if n not in self._distance_names)
        names.extend(f"{n}{STD_SUFFIX}" for n in self.metrics)
        return names

    @property
    def per_epoch_names(self) -> list[str]:
        """Names produced by EVERY ``compute`` (the distance metrics and their ``_std`` only when
        ``update(..., extra=True)`` ran): the only valid early-stopping / scheduler monitors."""
        distance = set(self._distance_names) | {f"{n}{STD_SUFFIX}" for n in self._distance_names}
        return [n for n in self.names if n not in distance]

    @property
    def evaluable_classes(self) -> list[bool] | None:
        """The mask set by the caller (without the excluded classes), so it can be restored."""
        return None if self._requested_mask is None else list(self._requested_mask)

    def effective_evaluable_classes(self) -> list[bool] | None:
        """The mask actually applied: caller's mask AND not excluded (None = no mask)."""
        return None if self._eval_mask is None else self._eval_mask.tolist()

    def set_evaluable_classes(self, evaluable_classes: Sequence[bool] | None) -> None:
        """Replace the evaluable-class mask (None = every class with ground truth is evaluated).

        Used to evaluate sets with different evaluable classes (e.g. validation fold and test)
        with the same manager. Takes effect on the next ``compute``. The excluded classes stay
        excluded whatever the mask.
        """
        if evaluable_classes is None:
            self._requested_mask = None
            mask = torch.ones(self.num_classes, dtype=torch.bool)
        else:
            mask = torch.as_tensor([bool(v) for v in evaluable_classes], dtype=torch.bool)
            if mask.numel() != self.num_classes:
                raise ValueError(
                    f"evaluable_classes has {mask.numel()} entries, expected {self.num_classes}."
                )
            self._requested_mask = mask.tolist()
        if self.excluded_classes:
            mask = mask.clone()
            mask[self.excluded_classes] = False
        elif evaluable_classes is None:
            self._eval_mask = None
            return
        self._eval_mask = mask

    @property
    def has_data(self) -> bool:
        return self._num_updates > 0

    def reset(self) -> None:
        for metric in self.metrics.values():
            metric.reset()
        self._num_updates = 0
        self._confusion.zero_()
        self._distance_gt_present = []
        self._image_diagonal = 0.0

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(
        self, predictions: torch.Tensor, targets: torch.Tensor, extra: bool = True,
        native: bool = False,
    ) -> None:
        """Accumulate one batch.

        ``extra=False`` skips the expensive metrics (HD95): use it in the training loop.
        The accumulated Dice/IoU are always updated (a bincount per batch).
        ``native=True``: predictions and targets are at the native frame size (the padding was
        removed before upsampling), so no crop is applied.
        """
        predictions = self._class_map(predictions)
        targets = self._class_map(targets)
        if self.valid_region is not None and not native:
            predictions = self.valid_region.crop(predictions)
            targets = self.valid_region.crop(targets)

        ignored = None
        if self.excluded_classes:
            ignored = torch.isin(targets, self._excluded_ids.to(targets.device))   # [B,1,H,W]

        self._update_confusion(predictions, targets if ignored is None else targets.masked_fill(ignored, -1))

        predictions_one_hot = one_hot(predictions, num_classes=self.num_classes)
        targets_one_hot = one_hot(targets, num_classes=self.num_classes)
        if ignored is not None:
            keep = (~ignored).to(predictions_one_hot.dtype)
            predictions_one_hot = predictions_one_hot * keep
            targets_one_hot = targets_one_hot * keep

        distance_updated = False
        for name, metric in self.metrics.items():
            if name in self._distance_names:
                if not extra:
                    continue
                with warnings.catch_warnings():
                    # MONAI warns for every image where a class is empty; those cases are
                    # handled explicitly in _distance_buffer.
                    warnings.simplefilter("ignore")
                    metric(y_pred=predictions_one_hot, y=targets_one_hot)
                distance_updated = True
            else:
                metric(y_pred=predictions_one_hot, y=targets_one_hot)

        if distance_updated:
            self._distance_gt_present.append(
                (targets_one_hot.flatten(start_dim=2).sum(dim=2) > 0).cpu()
            )
            height, width = targets_one_hot.shape[-2:]
            self._image_diagonal = max(self._image_diagonal, math.hypot(height, width))

        self._num_updates += 1

    def class_map(self, tensor: torch.Tensor) -> torch.Tensor:
        """Class scores [B,C,H,W] (argmax) or class maps [B,H,W] / [B,1,H,W] -> [B,1,H,W] long."""
        if tensor.ndim == 3:
            return tensor.unsqueeze(1).long()

        if tensor.ndim != 4:
            raise ValueError(
                f"Expected [B,H,W], [B,1,H,W] or [B,C,H,W], got {tuple(tensor.shape)}."
            )

        if tensor.shape[1] == 1:
            return tensor.long()

        if tensor.shape[1] != self.num_classes:
            raise ValueError(
                f"Expected 1 or {self.num_classes} channels, got {tensor.shape[1]}."
            )

        return tensor.argmax(dim=1, keepdim=True).long()

    _class_map = class_map

    def _update_confusion(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        """Add the batch to the confusion matrix (rows: ground truth, columns: prediction)."""
        pred = predictions.flatten()
        target = targets.flatten()
        valid = (pred >= 0) & (pred < self.num_classes) & (target >= 0) & (target < self.num_classes)
        index = target[valid] * self.num_classes + pred[valid]
        counts = torch.bincount(index, minlength=self.num_classes**2)
        self._confusion += counts.reshape(self.num_classes, self.num_classes).cpu()

    # ------------------------------------------------------------------
    # Accumulated Dice / IoU
    # ------------------------------------------------------------------
    def confusion_matrix(self) -> torch.Tensor:
        """Confusion matrix of everything accumulated since ``reset`` (rows: GT)."""
        return self._confusion.clone()

    def accumulated_per_class(self) -> dict[str, torch.Tensor]:
        """Per-class accumulated Dice and IoU; NaN where the class has no GT pixels
        or is not evaluable."""
        confusion = self._confusion.double()
        true_positive = confusion.diag()
        false_negative = confusion.sum(dim=1) - true_positive
        false_positive = confusion.sum(dim=0) - true_positive
        has_gt = confusion.sum(dim=1) > 0
        nan = torch.full_like(true_positive, float("nan"))

        dice = torch.where(
            has_gt, 2 * true_positive / (2 * true_positive + false_positive + false_negative).clamp(min=1), nan
        )
        iou = torch.where(
            has_gt, true_positive / (true_positive + false_positive + false_negative).clamp(min=1), nan
        )
        out = {"dice_acc": dice, "iou_acc": iou}
        if self._eval_mask is not None:
            for key, value in out.items():
                out[key] = torch.where(self._eval_mask, value, nan)
        return out

    def prediction_pixels(self) -> dict[str, torch.Tensor]:
        """Pixels the model assigns to each class (column sums of the confusion matrix).

        Not masked: it is meant to be read next to the N/A classes.
        """
        predicted = self._confusion.double().sum(dim=0)
        total = predicted.sum()
        percentage = 100.0 * predicted / total if total > 0 else torch.full_like(predicted, float("nan"))
        return {"pred_pixels": predicted, "pred_pixel_percentage": percentage}

    # ------------------------------------------------------------------
    # Distance metrics (HD95, ASSD)
    # ------------------------------------------------------------------
    def _distance_buffer(self, metric: Any) -> torch.Tensor | None:
        """Per-image / per-class HD95 or ASSD with the project convention.

        * class absent from the image ground truth -> NaN (N/A, left out of the average);
        * class present but not predicted (MONAI returns inf) -> image diagonal, the largest
          possible error, so that predicting nothing is never rewarded.
        """
        if not self._distance_gt_present:
            return None
        buffer = self._metric_buffer(metric)
        if buffer is None:
            return None

        buffer = buffer.float().cpu()
        gt_present = torch.cat(self._distance_gt_present)
        if buffer.shape != gt_present.shape:
            raise RuntimeError(
                f"Distance buffer {tuple(buffer.shape)} does not match the ground-truth "
                f"presence {tuple(gt_present.shape)} (include_background=False is not supported)."
            )

        nan = torch.tensor(float("nan"))
        diagonal = torch.tensor(float(self._image_diagonal))
        buffer = torch.where(gt_present & ~torch.isfinite(buffer), diagonal, buffer)
        return torch.where(gt_present, buffer, nan)

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------
    def compute(self) -> dict[str, float]:
        if not self.has_data:
            return self._empty_metrics()

        results = {}
        for name, metric in self.metrics.items():
            if name in self._distance_names:
                buffer = self._distance_buffer(metric)
                if buffer is not None:
                    results[name] = self._masked_macro(buffer)
                    results[f"{name}{STD_SUFFIX}"] = self._masked_std(buffer)
                continue

            buffer = self._metric_buffer(metric)
            if buffer is None:
                results[name] = float("nan")
                results[f"{name}{CLASSWISE_SUFFIX}"] = float("nan")
                results[f"{name}{STD_SUFFIX}"] = float("nan")
                continue
            if buffer.shape[1] != self.num_classes:
                raise RuntimeError(
                    f"Metric '{name}' buffer has {buffer.shape[1]} class columns, expected "
                    f"{self.num_classes} (include_background=False is not supported)."
                )
            results[name] = self._masked_macro(buffer)
            results[f"{name}{CLASSWISE_SUFFIX}"] = self._classwise_macro(buffer)
            results[f"{name}{STD_SUFFIX}"] = self._masked_std(buffer)

        for name, values in self.accumulated_per_class().items():
            results[name] = float(values.nanmean().item()) if not values.isnan().all() else float("nan")

        return results

    def compute_per_class(self) -> dict[str, float]:
        results = {}

        for name, metric in self.metrics.items():
            if name in self._distance_names:
                buffer = self._distance_buffer(metric)
                if buffer is None:
                    continue  # not computed in this pass (extra=False)
            else:
                buffer = self._metric_buffer(metric)

            if buffer is None:
                self._add_nan_classes(results, name)
                continue

            values = buffer.float().nanmean(dim=0)

            for class_idx in range(self.num_classes):
                value = (
                    values[class_idx].item() if class_idx < values.shape[0] else float("nan")
                )
                if self._eval_mask is not None and not bool(self._eval_mask[class_idx]):
                    value = float("nan")
                results[self._metric_name(name, class_idx)] = value

        for name, values in {**self.accumulated_per_class(), **self.prediction_pixels()}.items():
            for class_idx in range(self.num_classes):
                results[self._metric_name(name, class_idx)] = float(values[class_idx].item())

        return results

    def _classwise_macro(self, buffer: torch.Tensor) -> float:
        """Mean over the images per class (NaN = class absent), then over the evaluable classes."""
        per_class = buffer.float().nanmean(dim=0)
        if self._eval_mask is not None:
            per_class = per_class[self._eval_mask.to(per_class.device)]
        if per_class.numel() == 0 or per_class.isnan().all():
            return float("nan")
        return per_class.nanmean().item()

    def _masked_macro(self, buffer: torch.Tensor) -> float:
        """Macro average over the evaluable classes only.

        Mirrors MONAI's ``reduction='mean'``: mean over the (non-NaN) classes of each
        image first, then mean over the images.
        """
        values = buffer.float()
        if self._eval_mask is not None:
            values = values[:, self._eval_mask.to(values.device)]
        if values.numel() == 0:
            return float("nan")
        return values.nanmean(dim=1).nanmean().item()

    def _masked_std(self, buffer: torch.Tensor) -> float:
        """Sample SD over the images of the per-image macro (same classes as ``_masked_macro``).

        Images with no evaluable class (all NaN) are left out; NaN with fewer than two images.
        """
        values = buffer.float()
        if self._eval_mask is not None:
            values = values[:, self._eval_mask.to(values.device)]
        if values.numel() == 0:
            return float("nan")
        per_image = values.nanmean(dim=1)
        per_image = per_image[~per_image.isnan()]
        if per_image.numel() < 2:
            return float("nan")
        return per_image.std().item()

    def _metric_buffer(self, metric: Any) -> torch.Tensor | None:
        try:
            buffer = metric.get_buffer()
        except AttributeError:
            return None

        if not torch.is_tensor(buffer) or buffer.ndim < 2:
            return None

        return buffer

    def _empty_metrics(self) -> dict[str, float]:
        results = {name: float("nan") for name in self.metrics if name not in self._distance_names}
        plain = list(results)
        results.update({f"{n}{CLASSWISE_SUFFIX}": float("nan") for n in plain})
        results.update({f"{n}{STD_SUFFIX}": float("nan") for n in plain})
        results.update({name: float("nan") for name in ACCUMULATED_METRICS})
        return results

    def _add_nan_classes(self, results: dict[str, float], metric_name: str) -> None:
        for class_idx in range(self.num_classes):
            results[self._metric_name(metric_name, class_idx)] = float("nan")

    def _metric_name(self, metric: str, class_idx: int) -> str:
        name = self.class_names.get(class_idx, f"class_{class_idx}")
        name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name)).strip("_")
        return f"{metric}_class_{name or class_idx}"
