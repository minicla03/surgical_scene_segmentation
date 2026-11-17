"""Temporal subsampling of the training indices (1 frame every N).

Kept separate from the datasets: it only filters the indices of an already
created train Subset, so val/test and the rest of the pipeline are untouched.
"""
import re

from torch.utils.data import Subset


def _frame_number(frame: str) -> int:
    """Numeric part of a frame name ('frame_80' -> 80), so the order is temporal."""
    match = re.search(r"(\d+)(?!.*\d)", str(frame))
    if match is None:
        raise ValueError(f"Cannot extract a frame number from '{frame}'")
    return int(match.group(1))


def subsample_indices(samples, indices, stride: int, group_key: str = "clip", offset: int = 0) -> list[int]:
    """Keep one index every `stride` inside each group, in temporal order.

    Args:
        samples: dataset.samples (dicts with `group_key` and `frame`).
        indices: indices (into `samples`) to subsample.
        stride: N; 1 keeps everything.
        group_key: frames are subsampled independently within each group
            (e.g. "clip": each clip keeps its own frames 0, N, 2N, ...).
        offset: position of the first kept frame in each group (deterministic).
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if stride == 1:
        return list(indices)

    groups: dict = {}
    for index in indices:
        groups.setdefault(samples[index][group_key], []).append(index)

    kept = []
    for group_indices in groups.values():
        group_indices.sort(key=lambda i: _frame_number(samples[i]["frame"]))
        kept.extend(group_indices[offset::stride])
    return sorted(kept)


def subsample_train(dataset, train_subset: Subset, stride: int, group_key: str = "clip", offset: int = 0) -> Subset:
    """Return a new train Subset with 1 frame every `stride` (train only)."""
    if stride == 1:
        return train_subset
    if not hasattr(dataset, "samples") or group_key not in dataset.samples[0]:
        raise ValueError(f"Dataset has no '{group_key}' in its samples: set data.train_subsampling.group_key")

    kept = subsample_indices(dataset.samples, train_subset.indices, stride, group_key, offset)
    print(f"\n[subsampling] train: 1 frame every {stride} per '{group_key}': "
          f"{len(train_subset.indices)} -> {len(kept)} frames")
    return Subset(dataset, kept)
