"""Input normalization that matches the pretrained weights actually loaded.

The mean/std come from the ``preprocessor_config.json`` of the checkpoint whose weights see the
pixels first:

- ``source: ade20k``   -> ``pretrained.checkpoint`` (the full Mask2Former model);
- ``source: imagenet`` -> ``pretrained.backbone_checkpoint`` (the ImageNet backbone only).

``normalization.mean`` / ``normalization.std`` set to ``null`` means "use the checkpoint values".
Explicit values are accepted only when they agree with the checkpoint, so the config cannot
silently contradict the weights.

The pipeline rescales 8-bit images to [0, 1] (``preprocessing.image.normalize``) before this step,
like the HF image processors (``rescale_factor = 1/255``), so the values must be on the [0, 1] scale.
"""
from __future__ import annotations

import json
import math
from typing import Any, Optional

PRETRAINED_SOURCES = ("ade20k", "imagenet")
_TOLERANCE = 1e-3


def _get(cfg: Any, key: str, default=None):
    if cfg is None:
        return default
    getter = getattr(cfg, "get", None)
    return getter(key, default) if getter is not None else getattr(cfg, key, default)


def normalization_source(pretrained_cfg: Any) -> str:
    """Repo id or local path whose preprocessor_config.json defines the normalization."""
    source = str(_get(pretrained_cfg, "source", "ade20k")).lower()
    if source not in PRETRAINED_SOURCES:
        raise ValueError(f"model.pretrained.source must be one of {PRETRAINED_SOURCES}, got '{source}'.")
    key = "checkpoint" if source == "ade20k" else "backbone_checkpoint"
    repo = _get(pretrained_cfg, key)
    if not repo:
        raise ValueError(f"model.pretrained.source={source} requires model.pretrained.{key}.")
    return str(repo)


def load_checkpoint_normalization(repo: str) -> tuple[list[float], list[float]]:
    """Read image_mean / image_std from a hub repo id or a local directory."""
    from transformers.utils import cached_file

    path = cached_file(repo, "preprocessor_config.json")
    with open(path, encoding="utf-8") as handle:
        processor = json.load(handle)

    try:
        mean = [float(v) for v in processor["image_mean"]]
        std = [float(v) for v in processor["image_std"]]
    except KeyError as exc:
        raise ValueError(f"{repo}: preprocessor_config.json has no {exc.args[0]}.") from exc

    rescale = processor.get("rescale_factor", 1 / 255)  # HF default when the key is absent
    if processor.get("do_rescale", True) is False or not math.isclose(float(rescale), 1 / 255, rel_tol=1e-4):
        raise ValueError(
            f"{repo}: the processor does not rescale by 1/255 (do_rescale={processor.get('do_rescale')}, "
            f"rescale_factor={rescale}); the pipeline cannot reproduce it."
        )
    if max(mean + std) > 1.0:
        raise ValueError(f"{repo}: mean/std {mean}/{std} are not on the [0, 1] scale used by the pipeline.")
    return mean, std


def _matches(a, b) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= _TOLERANCE for x, y in zip(a, b))


def resolve_pretrained_normalization(pretrained_cfg: Any) -> Optional[tuple[list[float], list[float]]]:
    """(mean, std) to apply after the [0, 1] rescaling, or None when no normalization applies."""
    norm_cfg = _get(pretrained_cfg, "normalization") or {}
    if not (_get(pretrained_cfg, "enabled", False) and _get(norm_cfg, "enabled", False)):
        return None

    repo = normalization_source(pretrained_cfg)
    mean, std = load_checkpoint_normalization(repo)

    for name, expected in (("mean", mean), ("std", std)):
        explicit = _get(norm_cfg, name)
        if explicit is not None and not _matches(list(explicit), expected):
            raise ValueError(
                f"model.pretrained.normalization.{name}={list(explicit)} does not match {repo} "
                f"({expected}). Set it to null to use the checkpoint values."
            )

    print(f"[normalization] {_get(pretrained_cfg, 'source', 'ade20k')} weights ({repo}): mean={mean} std={std}", flush=True)
    return mean, std
