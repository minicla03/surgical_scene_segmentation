"""Reference-frame draws for the INSID3 experiments (design: docs/insid3_reference_extraction_design.md).

For one (dataset, split) the reference pool is the split's TRAIN set, as the benchmark builds it.
Two protocols are drawn from the same pool:

- ``per_class`` (sections 5.1-5.3): for every evaluable class, R draws; each draw is an ordered
  sequence of up to ``n_max`` frames containing the class with area >= ``min_area``. The N-shot
  set is the first N entries, so sets are nested.
- ``frame_budget`` (section 8.1): R draws of up to ``n_max`` frames of the pool, every frame
  eligible; each frame provides a reference for every evaluable class it contains with area >=
  ``min_area``.

In both, groups (videos / surgeries) are visited in a shuffled round-robin, one frame each, until
every group holding an eligible frame has been used once; later rounds pick, inside a group, the
frame farthest in time from those already taken (``video_repeat`` flags them).

Every draw has its own seed, derived from (base seed, dataset, split, protocol, class, draw), so
draws do not depend on R, on the other classes or on the order in which the dataset lists its
frames. Frames are identified by stable ids, never by dataset indices.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

PROTOCOLS = ("per_class", "frame_budget")


@dataclass(frozen=True)
class Frame:
    """One annotated frame of the pool."""

    index: int            # index in dataset.samples (runtime only, never written to a manifest)
    frame_id: str         # stable id, e.g. "video01/video01_00080/frame_80"
    group: str            # split unit: video (CholecSeg8k) or surgery (DSAD, SAR-RARP50)
    video: str            # temporal sequence the frame belongs to (a surgery can hold several videos)
    time: int             # frame number inside ``video``
    areas: tuple[float, ...] = field(repr=False)  # fraction of the frame covered by every class


def _number(text: Any) -> int:
    match = re.search(r"(\d+)(?!.*\d)", str(text))
    if match is None:
        raise ValueError(f"Cannot extract a frame number from '{text}'")
    return int(match.group(1))


def frame_identity(dataset_name: str, sample: dict[str, Any]) -> tuple[str, str, str, int]:
    """(frame_id, group, video, time) of a dataset sample."""
    if dataset_name == "cholec_seg8k":
        video = str(sample["video"])
        return f"{video}/{sample['clip']}/{sample['frame']}", video, video, _number(sample["frame"])
    if dataset_name == "sarrarp50":
        video = str(sample["video"])
        return f"{video}/{sample['frame']}", str(sample["surgery"]), video, int(sample["frame"])
    if dataset_name == "dsad":
        surgery = str(sample["surgery_id"])
        return f"{surgery}/{sample['frame_id']}", surgery, surgery, int(sample["frame_id"])
    raise ValueError(f"Unknown dataset '{dataset_name}'")


def build_frames(dataset_name: str, samples: Sequence[dict[str, Any]], indices: Sequence[int],
                 pixel_counts: dict[int, tuple[np.ndarray, int]]) -> list[Frame]:
    """Frames of ``indices`` with their per-class area fractions, sorted by frame id."""
    frames = []
    for i in indices:
        pixels, ignored = pixel_counts[int(i)]
        total = float(pixels.sum()) + float(ignored)
        frame_id, group, video, time = frame_identity(dataset_name, samples[int(i)])
        frames.append(Frame(int(i), frame_id, group, video, time, tuple(float(p) / total for p in pixels)))
    frames.sort(key=lambda f: f.frame_id)
    ids = [f.frame_id for f in frames]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{dataset_name}: frame ids are not unique")
    return frames


def stable_seed(*parts: Any) -> int:
    """Seed derived from the given parts only (sha256), independent of call order."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def draw_sequence(frames: Sequence[Frame], length: int, rng: np.random.Generator) -> list[tuple[Frame, bool]]:
    """Ordered sequence of up to ``length`` frames, one per group per round.

    Returns (frame, video_repeat) pairs; ``video_repeat`` is True for a frame whose group was
    already used in the sequence. Inside a group, the first frame is random; later ones are the
    farthest in time from the frames already taken from that group (same video: |time
    difference|; another video of the same surgery counts as infinitely far), ties broken at
    random.
    """
    by_group: dict[str, list[Frame]] = {}
    for f in sorted(frames, key=lambda f: f.frame_id):
        by_group.setdefault(f.group, []).append(f)
    groups = sorted(by_group)
    taken: dict[str, list[Frame]] = {g: [] for g in groups}
    used: set[str] = set()
    sequence: list[tuple[Frame, bool]] = []

    while len(sequence) < length:
        progress = False
        for g in [groups[i] for i in rng.permutation(len(groups))]:
            candidates = [f for f in by_group[g] if f.frame_id not in used]
            if not candidates:
                continue
            if not taken[g]:
                choice = candidates[int(rng.integers(len(candidates)))]
            else:
                def gap(f: Frame) -> float:
                    return min((abs(f.time - t.time) if t.video == f.video else math.inf) for t in taken[g])
                gaps = np.array([gap(f) for f in candidates])
                best = np.flatnonzero(gaps == gaps.max())
                choice = candidates[int(best[int(rng.integers(len(best)))])]
            sequence.append((choice, bool(taken[g])))
            taken[g].append(choice)
            used.add(choice.frame_id)
            progress = True
            if len(sequence) == length:
                break
        if not progress:
            break
    return sequence


def _entry(frame: Frame, repeat: bool, extra: dict[str, Any]) -> dict[str, Any]:
    return {"frame_id": frame.frame_id, "group": frame.group, "video_repeat": repeat, **extra}


def build_manifest(*, dataset_name: str, split_name: str, frames: Sequence[Frame], class_names: Sequence[str],
                   evaluable: Sequence[str], n_list: Sequence[int], draws: int, base_seed: int,
                   min_area: float, header: dict[str, Any] | None = None) -> dict[str, Any]:
    """Manifest of one (dataset, split): both protocols, identifiers only."""
    n_max = max(n_list)
    class_ids = {name: class_names.index(name) for name in evaluable}
    manifest: dict[str, Any] = {
        "dataset": dataset_name, "split": split_name,
        "config": {"n_list": list(n_list), "draws": draws, "base_seed": base_seed, "min_area": min_area,
                   "evaluable_classes": list(evaluable)},
        **(header or {}),
        "pool": {"frames": len(frames), "groups": len({f.group for f in frames})},
        "per_class": {}, "frame_budget": {},
    }

    for name, c in class_ids.items():
        eligible = [f for f in frames if f.areas[c] >= min_area]
        info: dict[str, Any] = {
            "pool_frames_with_class": sum(1 for f in frames if f.areas[c] > 0),
            "eligible_frames": len(eligible), "eligible_groups": len({f.group for f in eligible}),
            "draws": [],
        }
        if not eligible:
            info["status"] = "n/a: no eligible frame in the pool"
        for r in range(draws):
            rng = np.random.default_rng(stable_seed(base_seed, dataset_name, split_name, "per_class", name, r))
            seq = draw_sequence(eligible, n_max, rng)
            info["draws"].append({
                "draw": r,
                "references": [_entry(f, rep, {"area": round(f.areas[c], 6)}) for f, rep in seq],
                "available_n": [n for n in n_list if n <= len(seq)],
            })
        manifest["per_class"][name] = info

    fb_draws = []
    for r in range(draws):
        rng = np.random.default_rng(stable_seed(base_seed, dataset_name, split_name, "frame_budget", r))
        seq = draw_sequence(frames, n_max, rng)
        refs = []
        for f, rep in seq:
            classes = {name: round(f.areas[c], 6) for name, c in class_ids.items() if f.areas[c] >= min_area}
            refs.append(_entry(f, rep, {"classes": classes}))
        coverage = {}
        for n in n_list:
            if n > len(refs):
                continue
            covered = {name for ref in refs[:n] for name in ref["classes"]}
            coverage[str(n)] = {"classes_covered": len(covered),
                                "missing": [name for name in evaluable if name not in covered]}
        fb_draws.append({"draw": r, "references": refs, "available_n": [n for n in n_list if n <= len(refs)],
                         "coverage": coverage})
    manifest["frame_budget"] = {"draws": fb_draws}
    return manifest


def references_for(manifest: dict[str, Any], protocol: str, draw: int, n: int,
                   class_name: str) -> list[str]:
    """Frame ids of the N-shot references of ``class_name`` (empty if the class has none)."""
    if protocol == "per_class":
        refs = manifest["per_class"][class_name]["draws"][draw]["references"][:n]
        return [r["frame_id"] for r in refs]
    if protocol == "frame_budget":
        refs = manifest["frame_budget"]["draws"][draw]["references"][:n]
        return [r["frame_id"] for r in refs if class_name in r["classes"]]
    raise ValueError(f"Unknown protocol '{protocol}'")
