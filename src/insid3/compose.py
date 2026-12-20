"""Multi-class composition of per-class predictions (design doc, section 8.2).

Our post-processing on top of INSID3; INSID3 itself is not modified.

- INSID3: each queried class gives its final binary mask (official bilinear or CRF output, at the
  native frame size) and the per-cluster score ``combined`` of ``_seed_and_aggregate`` (on the
  feature grid, see ``fast.Prediction.pixel_score``). A pixel claimed by one class takes it; a
  pixel claimed by several takes the class whose score at that pixel is the highest; a pixel
  claimed by none is background. The score of a native pixel is the score of the feature patch it
  falls in (nearest mapping of the 1024x1024 resize, which is anisotropic like INSID3's input).
  Equal scores (including two -inf) go to the class listed first, i.e. the lowest class id.
- Binary linear probes (per-class protocol): same rule with the class probabilities: argmax among
  the classes with probability > 0.5, background where none is.
- Multi-class probe (frame-budget protocol): plain argmax (``probe.probe_logits``).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def patch_scores_to_pixels(score: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """(h, w) patch scores -> (H, W): every pixel takes the score of its patch (nearest)."""
    return F.interpolate(score[None, None].float(), size=tuple(size), mode="nearest")[0, 0]


def compose_by_score(claims: dict[int, torch.Tensor], scores: dict[int, torch.Tensor],
                     background: int) -> torch.Tensor:
    """Class map (H, W) long from per-class claims (H, W bool) and scores (H, W float).

    Classes are visited by increasing id, and a class replaces the current one only with a
    strictly higher score: ties go to the lowest id.
    """
    if not claims:
        raise ValueError("no class to compose: the caller must handle an empty query set")
    ids = sorted(claims)
    first = claims[ids[0]]
    out = torch.full(first.shape, int(background), dtype=torch.long, device=first.device)
    best = torch.full(first.shape, float("-inf"), device=first.device)
    taken = torch.zeros(first.shape, dtype=torch.bool, device=first.device)
    for c in ids:
        claim = claims[c].bool()
        s = scores[c].to(best.dtype)
        win = claim & (~taken | (s > best))
        out[win] = c
        best[win] = s[win]
        taken |= claim
    return out


def compose_insid3(masks: dict[int, torch.Tensor], patch_scores: dict[int, torch.Tensor],
                   background: int) -> torch.Tensor:
    """INSID3: final binary masks (H, W) and patch scores (h, w) per class -> class map (H, W)."""
    if not masks:
        raise ValueError("no class to compose")
    size = next(iter(masks.values())).shape[-2:]
    scores = {c: patch_scores_to_pixels(s, size) for c, s in patch_scores.items()}
    return compose_by_score(masks, scores, background)


def compose_binary_probes(probs: dict[int, torch.Tensor], background: int) -> torch.Tensor:
    """Binary probes: probabilities (H, W) per class -> class map; claim = probability > 0.5."""
    return compose_by_score({c: p > 0.5 for c, p in probs.items()}, probs, background)


def empty_map(size: tuple[int, int], background: int, device=None) -> torch.Tensor:
    """Class map of a cell with no queried class: every pixel is background."""
    return torch.full(tuple(size), int(background), dtype=torch.long, device=device)


def conflict_stats(claims: dict[int, torch.Tensor], class_map: torch.Tensor, gt: torch.Tensor,
                   valid: torch.Tensor) -> tuple[int, int, int]:
    """How much the composition rule decides, on the evaluated pixels (``valid``).

    Returns (conflict, won, lost):
    - ``conflict``: pixels claimed by two or more classes;
    - ``won``: conflict pixels where the composed class is the ground-truth class;
    - ``lost``: conflict pixels where the ground-truth class was among the claimants but another class
      won (errors that a better tie-break could fix). The rest of the conflict pixels have a
      ground-truth class that no claimant matches.
    """
    if not claims:
        return 0, 0, 0
    count = torch.zeros(class_map.shape, dtype=torch.int32, device=class_map.device)
    gt_claimed = torch.zeros(class_map.shape, dtype=torch.bool, device=class_map.device)
    for c, claim in claims.items():
        claim = claim.bool()
        count += claim
        gt_claimed |= claim & (gt == c)
    conflict = (count >= 2) & valid
    won = conflict & (class_map == gt)
    lost = conflict & gt_claimed & (class_map != gt)
    return int(conflict.sum()), int(won.sum()), int(lost.sum())
