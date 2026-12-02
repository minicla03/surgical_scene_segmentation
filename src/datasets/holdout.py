"""Group-level hold-out validation carved out of a training set, balanced on class pixels.

Used when a dataset gives an official train / test split but no validation (SAR-RARP50): a
fraction of the training groups (surgeries) becomes the validation set, the official test is
left untouched.

Rules (same as the K-fold of :mod:`src.datasets.kfold`, with one validation set):

* the split unit is the group (surgery / video), never the frame;
* a class present in a single group cannot be both trained and validated: that group is
  *pinned* to train and the class is not evaluated on the validation (n/a);
* every other class must end up both in train and in validation (coverage, first criterion);
* among the assignments with full coverage, the one whose validation pixel share of every class
  is closest to the share over all the training groups is kept (balance, second criterion).
  Every class above ``balance_min_pixel_pct`` counts the same: the rare classes (the ones that
  move the macro Dice) are balanced as much as the populous ones. A size term keeps the
  validation close to ``val_ratio`` of the frames.

The search is a best-improvement swap (validation <-> train) from several deterministic random
starts (seed, seed+1, ...). The result depends only on the group ids, the pixel counts and the
parameters, not on the order in which the dataset lists its groups.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.datasets.kfold import _coverage_targets, _select_pinned

PLAN_FORMAT = "holdout-v1"


@dataclass
class HoldoutPlan:
    """Result of the hold-out assignment. Group references are positions in ``group_ids``."""

    val_ratio: float
    seed: int
    n_restarts: int
    balance_min_pixel_pct: float
    size_weight: float
    group_ids: list[str]
    class_names: list[str]
    group_pixels: np.ndarray          # (G, C) class pixels per group
    group_sizes: np.ndarray           # (G,) frames per group
    pinned: list[int]
    pinned_reasons: dict[int, list[int]]
    validation: list[int]
    balanced_classes: np.ndarray      # (C,) bool, classes entering the balance cost
    balance_cost: float
    extra: dict[str, Any] = field(default_factory=dict)   # dataset metadata saved with the plan

    # ---------------- derived views ----------------

    @property
    def presence(self) -> np.ndarray:
        return self.group_pixels > 0

    @property
    def train(self) -> list[int]:
        val = set(self.validation)
        return [g for g in range(len(self.group_ids)) if g not in val]

    def groups(self) -> dict[str, list[str]]:
        return {
            "train": [self.group_ids[g] for g in self.train],
            "validation": [self.group_ids[g] for g in self.validation],
        }

    def evaluable_classes(self) -> np.ndarray:
        """(C,) bool: class has pixels both in train and in validation."""
        return self.presence[self.validation].any(0) & self.presence[self.train].any(0)

    def distribution_table(self) -> pd.DataFrame:
        """One row per class: pixel share and groups / frames in train and validation."""
        pixels = self.group_pixels.astype(np.float64)
        pool = pixels.sum(0)
        train = pixels[self.train].sum(0)
        val = pixels[self.validation].sum(0)

        def share(x: np.ndarray) -> np.ndarray:
            return 100.0 * x / x.sum() if x.sum() > 0 else x

        pool_pct, train_pct, val_pct = share(pool), share(train), share(val)
        evaluable = self.evaluable_classes()
        rows = []
        for c, name in enumerate(self.class_names):
            rel = (val_pct[c] - pool_pct[c]) / pool_pct[c] * 100.0 if pool_pct[c] > 0 else np.nan
            rows.append({
                "class_id": c,
                "class": name,
                "pixel_pct_all": pool_pct[c],
                "pixel_pct_train": train_pct[c],
                "pixel_pct_validation": val_pct[c],
                "validation_rel_dev_pct": rel,
                "groups_train": int(self.presence[self.train, c].sum()),
                "groups_validation": int(self.presence[self.validation, c].sum()),
                "balanced": bool(self.balanced_classes[c]),
                "evaluable": bool(evaluable[c]),
            })
        return pd.DataFrame(rows)

    def summary(self) -> dict[str, Any]:
        frames_val = int(self.group_sizes[self.validation].sum())
        frames_all = int(self.group_sizes.sum())
        rel = self.distribution_table()
        rel = rel.loc[rel["balanced"], "validation_rel_dev_pct"].abs()
        return {
            "groups_train": len(self.train),
            "groups_validation": len(self.validation),
            "frames_train": frames_all - frames_val,
            "frames_validation": frames_val,
            "frames_validation_pct": 100.0 * frames_val / frames_all if frames_all else 0.0,
            "mean_abs_rel_dev_pct": float(rel.mean()) if len(rel) else 0.0,
            "max_abs_rel_dev_pct": float(rel.max()) if len(rel) else 0.0,
        }

    # ---------------- persistence ----------------

    def params(self) -> dict[str, Any]:
        """Parameters that, with the pixel counts, fully determine the plan."""
        return {
            "val_ratio": self.val_ratio,
            "seed": self.seed,
            "n_restarts": self.n_restarts,
            "balance_min_pixel_pct": self.balance_min_pixel_pct,
            "size_weight": self.size_weight,
        }

    def to_dict(self) -> dict[str, Any]:
        groups = self.groups()
        return {
            "format": PLAN_FORMAT,
            "params": self.params(),
            **self.extra,
            "class_names": self.class_names,
            "train": groups["train"],
            "validation": groups["validation"],
            "pinned_train": {
                self.group_ids[g]: [self.class_names[c] for c in cs]
                for g, cs in self.pinned_reasons.items()
            },
            "evaluable_classes": [
                n for n, ok in zip(self.class_names, self.evaluable_classes()) if ok
            ],
            "balance_cost": self.balance_cost,
            "summary": self.summary(),
            # kept so that the plan can be reloaded and checked without reading the masks again
            "group_ids": self.group_ids,
            "group_sizes": self.group_sizes.tolist(),
            "group_pixels": self.group_pixels.tolist(),
        }

    def save(self, path: str | Path) -> Path:
        """Write the plan as JSON, atomically (several jobs may create the same file at once)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(self.to_dict(), handle, indent=2)
            os.chmod(tmp, 0o664)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HoldoutPlan":
        data = json.loads(Path(path).read_text())
        if data.get("format") != PLAN_FORMAT:
            raise ValueError(f"{path}: not a hold-out plan (format={data.get('format')!r}).")
        group_ids = [str(g) for g in data["group_ids"]]
        index = {g: i for i, g in enumerate(group_ids)}
        class_names = [str(c) for c in data["class_names"]]
        pixels = np.asarray(data["group_pixels"], dtype=np.int64)
        pinned, reasons = _select_pinned(pixels > 0)
        params = data["params"]
        balanced = _balanced_classes(pixels, float(params["balance_min_pixel_pct"]))
        extra = {
            k: v for k, v in data.items()
            if k not in {
                "format", "params", "class_names", "train", "validation", "pinned_train",
                "evaluable_classes", "balance_cost", "summary", "group_ids", "group_sizes",
                "group_pixels",
            }
        }
        return cls(
            val_ratio=float(params["val_ratio"]),
            seed=int(params["seed"]),
            n_restarts=int(params["n_restarts"]),
            balance_min_pixel_pct=float(params["balance_min_pixel_pct"]),
            size_weight=float(params["size_weight"]),
            group_ids=group_ids,
            class_names=class_names,
            group_pixels=pixels,
            group_sizes=np.asarray(data["group_sizes"], dtype=np.int64),
            pinned=pinned,
            pinned_reasons=reasons,
            validation=sorted(index[g] for g in data["validation"]),
            balanced_classes=balanced,
            balance_cost=float(data["balance_cost"]),
            extra=extra,
        )


# ============================================================
# SEARCH
# ============================================================

def _balanced_classes(pixels: np.ndarray, min_pixel_pct: float) -> np.ndarray:
    """Classes in >= 2 groups with at least ``min_pixel_pct`` % of all the pixels."""
    pool = pixels.astype(np.float64).sum(0)
    share = 100.0 * pool / pool.sum() if pool.sum() > 0 else pool
    return ((pixels > 0).sum(0) >= 2) & (share > 0) & (share >= min_pixel_pct)


def plan_holdout(
    group_pixels: np.ndarray,
    group_ids: Sequence[Any],
    class_names: Sequence[str],
    val_ratio: float = 0.2,
    seed: int = 42,
    group_sizes: Sequence[int] | None = None,
    n_restarts: int = 50,
    balance_min_pixel_pct: float = 0.0,
    size_weight: float = 0.5,
    max_iterations: int = 1000,
    force_train: Sequence[str] = (),
    ignore_classes: Sequence[int] = (),
) -> HoldoutPlan:
    """Choose ``round(val_ratio * G)`` validation groups balanced on the class pixel shares.

    Args:
        group_pixels: (G, C) pixels of every class in every group.
        group_ids: identifier of each group (rows of ``group_pixels``).
        class_names: name of each class (columns of ``group_pixels``).
        val_ratio: fraction of the groups that goes to validation, in (0, 1).
        seed: seed of the random starts (seed, seed+1, ...).
        group_sizes: frames per group (size term and reports); 1 per group if omitted.
        n_restarts: number of random starts.
        balance_min_pixel_pct: classes below this % of all pixels are not balanced (still
            covered). 0 balances every class.
        size_weight: weight of the validation-size term in the cost.
        force_train: group ids that must stay in train (e.g. the groups the K-fold pinned).
        ignore_classes: class indices left out of pinning, coverage and balance (e.g. classes
            excluded from the evaluation). They stay in ``group_pixels`` for the reports.
    """
    pixels = np.asarray(group_pixels, dtype=np.int64)
    group_ids = [str(g) for g in group_ids]
    class_names = [str(c) for c in class_names]
    if pixels.ndim != 2 or pixels.shape != (len(group_ids), len(class_names)):
        raise ValueError(
            f"group_pixels must have shape (groups={len(group_ids)}, classes={len(class_names)}), "
            f"got {pixels.shape}."
        )
    if len(set(group_ids)) != len(group_ids):
        raise ValueError("group_ids must be unique.")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    sizes = (
        np.ones(len(group_ids), dtype=np.int64)
        if group_sizes is None
        else np.asarray(group_sizes, dtype=np.int64)
    )
    order = sorted(range(len(group_ids)), key=lambda i: group_ids[i])
    group_ids = [group_ids[i] for i in order]
    pixels, sizes = pixels[order], sizes[order]
    presence = pixels > 0
    n_groups = len(group_ids)

    ignore = sorted({int(c) for c in ignore_classes})
    if any(not 0 <= c < len(class_names) for c in ignore):
        raise ValueError(f"ignore_classes {ignore} out of range for {len(class_names)} classes.")
    unknown = sorted(set(map(str, force_train)) - set(group_ids))
    if unknown:
        raise ValueError(f"force_train groups not in group_ids: {unknown}")
    # the ignored classes do not drive pinning, coverage or balance
    planning_pixels = pixels.copy()
    planning_pixels[:, ignore] = 0
    presence = planning_pixels > 0

    pinned, pinned_reasons = _select_pinned(presence)
    for gid in sorted(set(map(str, force_train))):
        g = group_ids.index(gid)
        if g not in pinned_reasons:
            pinned_reasons[g] = []
    pinned = sorted(pinned_reasons)
    pinned_set = set(pinned)
    free = [g for g in range(n_groups) if g not in pinned_set]
    n_val = int(round(val_ratio * n_groups))
    if n_val < 1:
        raise ValueError(f"val_ratio={val_ratio} gives no validation group out of {n_groups}.")
    if n_val > len(free) or n_val >= n_groups:
        raise ValueError(
            f"val_ratio={val_ratio} needs {n_val} validation groups, but only {len(free)} of "
            f"{n_groups} can go to validation ({len(pinned)} pinned to train)."
        )

    targets = _coverage_targets(presence, free, pinned, 1) > 0      # classes that can be evaluated
    balanced = _balanced_classes(planning_pixels, balance_min_pixel_pct)
    balanced[ignore] = False
    pres = presence.astype(np.int64)
    total_presence = pres.sum(0)

    px = planning_pixels.astype(np.float64)
    pool_share = px.sum(0) / px.sum()
    frames = sizes.astype(np.float64)
    target_frames = val_ratio * frames.sum()

    def key(val_pixels: np.ndarray, val_presence: np.ndarray, val_frames: np.ndarray):
        """(coverage deficit, balance cost) for one or more candidate validation sets (rows)."""
        evaluable = (val_presence > 0) & ((total_presence - val_presence) > 0)
        deficit = (targets & ~evaluable).sum(-1)
        tot = val_pixels.sum(-1, keepdims=True)
        share = np.divide(val_pixels, tot, out=np.zeros_like(val_pixels), where=tot > 0)
        cost = np.zeros(val_pixels.shape[:-1])
        if balanced.any():
            rel = (share[..., balanced] - pool_share[balanced]) / pool_share[balanced]
            cost = (rel ** 2).mean(-1)
        cost = cost + size_weight * (val_frames / target_frames - 1.0) ** 2
        return deficit, cost

    best: tuple[int, float, list[int]] | None = None
    for restart in range(max(1, n_restarts)):
        rng = np.random.default_rng(seed + restart)
        val = sorted(int(g) for g in rng.choice(free, size=n_val, replace=False))
        val_px, val_pr, val_fr = px[val].sum(0), pres[val].sum(0), frames[val].sum()
        deficit, cost = key(val_px, val_pr, val_fr)
        current = (int(deficit), float(cost))

        for _ in range(max_iterations):
            in_val = set(val)
            outside = np.array([g for g in free if g not in in_val])
            move = None
            for i, v in enumerate(val):
                # every swap v -> w at once
                cand_px = val_px - px[v] + px[outside]
                cand_pr = val_pr - pres[v] + pres[outside]
                cand_fr = val_fr - frames[v] + frames[outside]
                d, c = key(cand_px, cand_pr, cand_fr)
                for j in np.lexsort((c, d))[:1]:
                    cand = (int(d[j]), float(c[j]))
                    if cand[0] < current[0] or (cand[0] == current[0] and cand[1] < current[1] - 1e-12):
                        if move is None or cand < move[0]:
                            move = (cand, i, int(outside[j]))
            if move is None:
                break
            current, i, w = move
            v = val[i]
            val[i] = w
            val_px += px[w] - px[v]
            val_pr += pres[w] - pres[v]
            val_fr += frames[w] - frames[v]
        val = sorted(val)
        if best is None or (current[0], current[1]) < (best[0], best[1] - 1e-12):
            best = (current[0], current[1], val)

    deficit, cost, val = best
    plan = HoldoutPlan(
        val_ratio=float(val_ratio),
        seed=int(seed),
        n_restarts=int(n_restarts),
        balance_min_pixel_pct=float(balance_min_pixel_pct),
        size_weight=float(size_weight),
        group_ids=group_ids,
        class_names=class_names,
        group_pixels=pixels,
        group_sizes=sizes,
        pinned=pinned,
        pinned_reasons=pinned_reasons,
        validation=val,
        balanced_classes=balanced,
        balance_cost=float(cost),
    )
    if deficit:
        missing = [class_names[c] for c in np.flatnonzero(targets & ~plan.evaluable_classes())]
        import warnings

        warnings.warn(f"Classes not evaluable on the validation: {missing}", stacklevel=2)
    return plan


def plan_matches(plan: HoldoutPlan, params: dict[str, Any], group_ids: Sequence[str]) -> list[str]:
    """Differences between a saved plan and the requested parameters / current groups."""
    problems = []
    for name, value in params.items():
        saved = plan.params().get(name)
        if saved is None or not np.isclose(float(saved), float(value)):
            problems.append(f"{name}: saved {saved}, requested {value}")
    if sorted(map(str, group_ids)) != sorted(plan.group_ids):
        problems.append(
            f"groups: saved {len(plan.group_ids)} ({sorted(plan.group_ids)[:3]}...), "
            f"dataset {len(group_ids)}"
        )
    return problems


def plan_fixed_split(
    group_pixels: np.ndarray,
    group_ids: Sequence[Any],
    class_names: Sequence[str],
    test_ids: Sequence[str],
    n_val_groups: int,
    group_sizes: Sequence[int] | None = None,
    seed: int = 42,
    n_restarts: int = 50,
    balance_min_pixel_pct: float = 0.0,
    size_weight: float = 0.5,
    force_train: Sequence[str] = (),
    ignore_classes: Sequence[int] = (),
) -> dict[str, list[str]]:
    """Published test groups + ``n_val_groups`` validation groups carved out of the others.

    Used to reproduce a split from the literature that gives only the test set (e.g. CholecSeg8k,
    Grammatikopoulou et al.: test = videos 12, 20, 48, 55): the test is kept as published, the
    validation (early stopping, model selection) is chosen with :func:`plan_holdout` among the
    remaining groups (single-group classes pinned to train, balanced on the class pixels).
    """
    group_ids = [str(g) for g in group_ids]
    test = sorted({str(g) for g in test_ids})
    unknown = sorted(set(test) - set(group_ids))
    if unknown or not test:
        raise ValueError(f"test groups not found: {unknown or 'empty list'}. Known: {group_ids}")
    rest = [i for i, g in enumerate(group_ids) if g not in set(test)]
    if not 1 <= n_val_groups < len(rest):
        raise ValueError(f"n_val_groups={n_val_groups} must be in [1, {len(rest) - 1}].")
    pixels = np.asarray(group_pixels)
    sizes = None if group_sizes is None else np.asarray(group_sizes)[rest]
    plan = plan_holdout(
        group_pixels=pixels[rest],
        group_ids=[group_ids[i] for i in rest],
        class_names=class_names,
        val_ratio=n_val_groups / len(rest),
        seed=seed,
        group_sizes=sizes,
        n_restarts=n_restarts,
        balance_min_pixel_pct=balance_min_pixel_pct,
        size_weight=size_weight,
        force_train=[g for g in force_train if g not in set(test)],
        ignore_classes=ignore_classes,
    )
    groups = plan.groups()
    if len(groups["validation"]) != n_val_groups:
        raise RuntimeError(f"{len(groups['validation'])} validation groups, expected {n_val_groups}.")
    return {"train": sorted(groups["train"]), "validation": sorted(groups["validation"]), "test": test}
