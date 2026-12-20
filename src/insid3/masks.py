"""Which pixels are evaluated, and on which grid: shared by runner, evaluation and analyses."""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F


def valid_mask(gt: torch.Tensor, num_classes: int, excluded: Iterable[int]) -> torch.Tensor:
    """Evaluated pixels: label inside the class range and not of an excluded class."""
    valid = (gt >= 0) & (gt < num_classes)
    for c in excluded:
        valid &= gt != c
    return valid


def resize_labels(labels: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """(H, W) class map -> ``size``, nearest as ``load_mask`` of INSID3 and the benchmark's resize."""
    return F.interpolate(labels[None, None].float(), size=tuple(size), mode="nearest")[0, 0].long()


def to_metric_resolution(class_map: torch.Tensor, metric_size: tuple[int, int] | None) -> torch.Tensor:
    """Native class map -> metric grid (None = native). The same resize the benchmark applies to the masks."""
    if metric_size is None or tuple(class_map.shape[-2:]) == tuple(metric_size):
        return class_map
    return resize_labels(class_map, metric_size)


def binary_counts(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> tuple[int, int, int]:
    """TP, FP, FN of a binary mask on the evaluated pixels."""
    p, g = pred & valid, gt & valid
    tp = int((p & g).sum())
    return tp, int(p.sum()) - tp, int(g.sum()) - tp
