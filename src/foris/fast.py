"""The official ``FoRIS.predict``, run as it is, without repeating the same computations.

Nothing of the algorithm is rewritten: every prediction is a call of the official ``predict``. During the call two pure
functions return a stored result when they have already been computed on the same input:

- ``_extract_features``: the DINOv3 features of an image (the references are the same for every target);
- ``agglomerative_clustering`` (CPU, ~0.3 s on a target): see ``ClusterMemo``.

``_binarize_response`` is observed (score map and mask before the refinement), not changed.
``scripts/foris/check_equivalence.py`` compares the masks with the untouched official ``segment``.
"""
from __future__ import annotations

import contextlib
from collections import Counter
from dataclasses import dataclass

import torch

from src.foris.model import import_official


class ClusterMemo:
    """``agglomerative_clustering`` with memory. A stored result is used if the input tokens are

    - bit-identical (shape and 64-bit hash): foreground tokens of a reference list, target tokens;
    - equal up to rounding (``ROUNDING``), only among the inputs of the current target. It is the clustering of Part 4:
      its input is the target multiplied by a positive gate per patch and then L2-normalised, so the gate cancels out
      and only the rounding changes from query to query.
    """

    ROUNDING = 1e-6      # largest absolute difference; L2-normalised tokens of 1024 values are ~0.03 each

    def __init__(self, function) -> None:
        self.function = function
        self.labels: dict[tuple, torch.Tensor] = {}
        self.target_inputs: list[tuple[torch.Tensor, float, torch.Tensor]] = []
        self.target_keys: set[tuple] = set()
        self.weights = torch.empty(0, dtype=torch.long)
        self.target_tokens: int | None = None
        self.count = Counter()
        self.largest_rounding = 0.0

    def new_target(self, tokens: int) -> None:
        """Forget the inputs of the previous target. ``tokens``: patches of a target."""
        for key in self.target_keys:
            self.labels.pop(key, None)
        self.target_keys.clear()
        self.target_inputs.clear()
        self.target_tokens = tokens

    def _key(self, x: torch.Tensor, tau: float) -> tuple:
        bits = x.detach().float().contiguous().view(-1).view(torch.int32).long()
        if self.weights.numel() < bits.numel() or self.weights.device != bits.device:
            g = torch.Generator().manual_seed(0)
            n = max(bits.numel(), 2 * self.weights.numel())
            self.weights = torch.randint(-2 ** 62, 2 ** 62, (n,), generator=g).to(bits.device) | 1
        return tuple(x.shape), float(tau), int((bits * self.weights[:bits.numel()]).sum())      # modulo 2^64

    def __call__(self, X: torch.Tensor, tau: float) -> torch.Tensor:
        key = self._key(X, tau)
        if key in self.labels:
            self.count["same input"] += 1
            return self.labels[key].clone()
        is_target = X.shape[0] == self.target_tokens
        if is_target:
            for x, t, labels in self.target_inputs:
                if t == tau and x.shape == X.shape:
                    diff = float((x - X).abs().max())
                    if diff <= self.ROUNDING:
                        self.count["same up to rounding"] += 1
                        self.largest_rounding = max(self.largest_rounding, diff)
                        return labels.clone()
        self.count["computed"] += 1
        labels = self.function(X, tau=tau)
        self.labels[key] = labels
        if is_target:
            self.target_keys.add(key)
            self.target_inputs.append((X.clone(), tau, labels))
        return labels.clone()


@dataclass
class Target:
    image: torch.Tensor            # (3, S, S), as ``set_target`` stores it
    orig_size: tuple[int, int]
    features: torch.Tensor         # (1, C, h, w), output of the encoder


@dataclass
class Prediction:
    masks: dict[str, torch.Tensor]  # {refiner: (H, W) bool at the frame size}
    score: torch.Tensor             # (h, w) final response S, before min-max and threshold
    debiased: bool                  # Adaptive Positional Debiasing applied to this query


class FastFoRIS:
    def __init__(self, model) -> None:
        self.model = model
        self.module = import_official().foris
        self.memo = ClusterMemo(self.module.agglomerative_clustering)

    # ------------------------------------------------------------------ inputs, through the official setters
    def load_image(self, image) -> tuple[torch.Tensor, tuple[int, int]]:
        m = self.model
        m.set_target(image)
        out = m._tgt_image, m._orig_tgt_size
        m._tgt_image = m._orig_tgt_size = None
        return out

    def load_reference(self, image, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(3, S, S) image and (S, S) bool mask."""
        m = self.model
        m._ref_images = m._ref_masks = None
        m.set_reference(image, mask)
        out = m._ref_images[0], m._ref_masks[0]
        m._ref_images = m._ref_masks = None
        return out

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """(T, 3, S, S) -> (T, C, h, w)."""
        return self.model._extract_features(images.unsqueeze(0))[0]

    def prepare_target(self, image) -> Target:
        tensor, size = self.load_image(image)
        return self.target(tensor, size, self.encode(tensor[None]))

    def target(self, image: torch.Tensor, orig_size, features: torch.Tensor) -> Target:
        self.memo.new_target(features.shape[-2] * features.shape[-1])
        return Target(image, tuple(orig_size), features)

    # ------------------------------------------------------------------ prediction
    @contextlib.contextmanager
    def _stored_results(self, features: torch.Tensor, seen: dict):
        """During the official ``predict``: stored features and clusterings; score and mask copied to ``seen``."""
        m, official = self.model, self.model._binarize_response

        def binarize(score, *, target_hw):
            seen["score"], seen["mask"] = score.clone(), official(score, target_hw=target_hw)
            return seen["mask"]

        m._extract_features = lambda imgs: features
        m._binarize_response = binarize
        self.module.agglomerative_clustering = self.memo
        try:
            yield
        finally:
            del m._extract_features, m._binarize_response          # the methods of the class are visible again
            self.module.agglomerative_clustering = self.memo.function

    @torch.no_grad()
    def predict(self, target: Target, ref_features: torch.Tensor, ref_masks: torch.Tensor) -> Prediction:
        """One class. ``ref_features`` (N, C, h, w), ``ref_masks`` (N, S, S) bool, in the order of the references."""
        m, seen = self.model, {}
        m._tgt_image, m._orig_tgt_size = target.image, target.orig_size
        # predict() only concatenates the reference images for the encoder, whose output is already known
        images = target.image.new_zeros(()).expand(len(ref_features), *target.image.shape)
        with self._stored_results(torch.cat([ref_features, target.features]).unsqueeze(0), seen):
            out = m.predict(images, ref_masks, target.image)
        refiner = m.mask_refiner
        masks = {refiner: out}
        if refiner != "bilinear":                                   # the same mask without the CRF
            m.mask_refiner = "bilinear"
            try:
                masks["bilinear"] = m._finalize_mask(seen["mask"], target.image[None])
            finally:
                m.mask_refiner = refiner
        m._tgt_image = m._orig_tgt_size = None
        return Prediction(masks=masks, score=seen["score"], debiased=bool(m.should_debiass))
