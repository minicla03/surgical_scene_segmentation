"""INSID3 experiment runner: one (dataset, split, evaluated set) per job (design doc, sections 8-9).

Flow:

1. The benchmark builds the split exactly as ``start_experiment.py`` does (``create_split_kwargs``);
   the reference manifest of that split must have been drawn with the same split arguments.
2. Every reference frame of the manifest is encoded once: debiased features (INSID3) stay on the
   GPU, L2-normalised features (linear probe) on the CPU, labels at 1024x1024 on the CPU.
3. Linear probes are fitted once per (protocol, draw, N[, class]) and saved, one file per fit.
4. Targets (test or validation frames, by frame id) are processed one at a time: features and
   clustering once, nearest-neighbour maps to every reference once, then every cell
   (protocol, draw, N) for INSID3 (bilinear and CRF) and the probe. A (class, reference list)
   query shared by several cells is computed once.

Outputs (one ``.npz`` per target, written atomically) under the run directory:

- ``maps`` uint8 (cells, methods, Hm, Wm): composed class map at the benchmark's metric
  resolution (native for CholecSeg8k, preprocessing size for DSAD / SAR-RARP50), for the
  benchmark protocol (``MetricManager``, scripts/insid3/evaluate.py);
- ``binary`` int32 (cells, methods, classes, 3): TP / FP / FN at native resolution of the
  per-class binary prediction (paper protocol); -1 for classes not queried in the cell (N/A).
  INSID3: the official binary mask of the class (before composition). Probe: binary probe > 0.5
  (per class) or the class in the argmax map (frame budget). Pixels of excluded classes and labels
  outside the class range are left out, as in the benchmark metrics;
- ``candidates`` int32 (cells, classes): INSID3 candidate patches, -1 if not queried;
- INSID3 diagnostics per (cells, classes), -1 / NaN if not queried: ``forward_fallback`` int8 (no
  positive forward similarity, top-10% quantile used), ``seed_score`` float32 (``combined`` of the
  seed cluster), ``merged_clusters`` int16 (clusters above ``merge_threshold``); ``num_clusters``
  of the target's clustering;
- ``conflicts`` int32 (cells, methods, 3): pixels claimed by several classes, of which won and lost
  by the ground-truth class (``compose.conflict_stats``); -1 for the multi-class probe.

Resume: a target whose file exists is skipped. Each file carries the run fingerprint; a file with
another fingerprint stops the run. On SIGUSR1 the runner finishes the current target and exits
with ``EXIT_INCOMPLETE`` (``EXIT_NO_PROGRESS`` if no new target was completed).
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.insid3.compose import compose_binary_probes, compose_insid3, conflict_stats, empty_map
from src.insid3.probe import IGNORE, ProbeFit, fit_probe, probe_logits
from src.insid3.references import frame_identity

EXIT_INCOMPLETE = 3      # stopped before the end, after completing at least one new target
EXIT_NO_PROGRESS = 4     # stopped before completing any new target: do not resubmit blindly
METHODS = ("insid3_bilinear", "insid3_crf", "probe")
REFINERS = ("bilinear", "crf")
RUNNER_VERSION = 2   # 2: INSID3 diagnostics and composition conflicts
REPO_ROOT = Path(__file__).resolve().parents[2]
# Files whose content determines the results: their hash is part of the fingerprint.
CODE_FILES = ("src/insid3/fast.py", "src/insid3/probe.py", "src/insid3/compose.py", "src/insid3/runner.py",
              "src/insid3/references.py")
INSID3_CODE_FILES = ("models/insid3.py", "models/__init__.py", "utils/data.py", "utils/clustering.py")


# ---------------------------------------------------------------------------- bookkeeping
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash(insid3_root: Path) -> dict[str, str]:
    out = {f: sha256_file(REPO_ROOT / f) for f in CODE_FILES}
    out.update({f"INSID3/{f}": sha256_file(Path(insid3_root) / f) for f in INSID3_CODE_FILES
                if (Path(insid3_root) / f).exists()})
    return out


def git_commit(path: Path) -> str:
    """HEAD commit of a repository or worktree, read from the .git files.

    The compute nodes have no ``git`` binary, so ``git rev-parse`` is only a fallback.
    """
    try:
        git = Path(path) / ".git"
        if git.is_file():                                   # worktree: "gitdir: <dir>"
            git = Path(git.read_text().split("gitdir:", 1)[1].strip())
        common = git
        if (git / "commondir").exists():                    # worktree refs live in the main .git
            common = (git / (git / "commondir").read_text().strip()).resolve()
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head                                     # detached HEAD
        ref = head.split(":", 1)[1].strip()
        for base in (git, common):
            if (base / ref).exists():
                return (base / ref).read_text().strip()
        packed = common / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0]
    except Exception:  # noqa: BLE001
        pass
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def fingerprint_id(fingerprint: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True, default=str).encode()).hexdigest()[:16]


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_save_torch(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def target_file(run_dir: Path, frame_id: str) -> Path:
    return run_dir / "targets" / (frame_id.replace("/", "__") + ".npz")


class StopFlag:
    """Set by SIGUSR1 (Slurm ``--signal``), or after ``stop_after`` targets (tests)."""

    def __init__(self, stop_after: int | None = None) -> None:
        self.requested = False
        self.stop_after = stop_after
        signal.signal(signal.SIGUSR1, self._handler)

    def _handler(self, signum, frame) -> None:  # noqa: ARG002
        print("[runner] SIGUSR1: stopping after the current target", flush=True)
        self.requested = True

    def should_stop(self, done_this_run: int) -> bool:
        return self.requested or (self.stop_after is not None and done_this_run >= self.stop_after)


# ---------------------------------------------------------------------------- cells
@dataclass(frozen=True)
class Cell:
    protocol: str
    draw: int
    n: int

    def key(self) -> str:
        return f"{self.protocol}/d{self.draw}/n{self.n}"


def build_cells(manifest: dict, protocols, draws: int, n_list) -> list[Cell]:
    if draws > int(manifest["config"]["draws"]):
        raise ValueError(f"draws={draws} but the manifest has {manifest['config']['draws']}")
    missing = set(n_list) - set(manifest["config"]["n_list"])
    if missing:
        raise ValueError(f"N {sorted(missing)} not in the manifest")
    return [Cell(p, d, int(n)) for p in protocols for d in range(draws) for n in n_list]


def cell_queries(manifest: dict, cell: Cell, class_ids: dict[str, int]) -> dict[int, tuple[str, ...]]:
    """{class id: reference frame ids} of the classes queried in a cell.

    Per-class protocol: the class's first N references, if it has at least N (a short pool gives
    no N-shot set: the class is N/A at that N). Frame budget: the references among the first N
    frames that contain the class (with area >= min_area).
    """
    out: dict[int, tuple[str, ...]] = {}
    if cell.protocol == "per_class":
        for name, info in manifest["per_class"].items():
            d = info["draws"][cell.draw]
            if cell.n in d["available_n"]:
                out[class_ids[name]] = tuple(r["frame_id"] for r in d["references"][:cell.n])
    elif cell.protocol == "frame_budget":
        d = manifest["frame_budget"]["draws"][cell.draw]
        if cell.n in d["available_n"]:
            refs = d["references"][:cell.n]
            for name in manifest["config"]["evaluable_classes"]:
                ids = tuple(r["frame_id"] for r in refs if name in r["classes"])
                if ids:
                    out[class_ids[name]] = ids
    else:
        raise ValueError(cell.protocol)
    return dict(sorted(out.items()))


def frame_budget_refs(manifest: dict, cell: Cell) -> list[dict]:
    d = manifest["frame_budget"]["draws"][cell.draw]
    return d["references"][:cell.n] if cell.n in d["available_n"] else []


# ---------------------------------------------------------------------------- labels
def reference_labels(mask: np.ndarray, size: int, num_classes: int, excluded: set[int],
                     allowed: set[int] | None) -> torch.Tensor:
    """(size, size) uint8 labels of a reference frame for the probe.

    Nearest resize as ``load_mask`` of INSID3. Excluded classes, labels outside the class range
    and (frame budget) classes not given as reference in this frame (``allowed``) are IGNORE.
    """
    m = torch.from_numpy(np.asarray(mask).astype(np.int64))
    up = F.interpolate(m[None, None].float(), size=(size, size), mode="nearest")[0, 0].long()
    out = torch.full_like(up, IGNORE)
    keep = (up >= 0) & (up < num_classes)
    for c in excluded:
        keep &= up != c
    if allowed is not None:
        keep &= torch.isin(up, torch.tensor(sorted(allowed), dtype=torch.long))
    out[keep] = up[keep]
    return out.to(torch.uint8)


def to_metric_resolution(class_map: torch.Tensor, metric_size: tuple[int, int] | None) -> torch.Tensor:
    """Native class map -> metric grid. Nearest, the same resize the benchmark applies to the masks."""
    if metric_size is None or tuple(class_map.shape[-2:]) == tuple(metric_size):
        return class_map
    return F.interpolate(class_map[None, None].float(), size=tuple(metric_size), mode="nearest")[0, 0].long()


def binary_counts(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> tuple[int, int, int]:
    p, g = pred & valid, gt & valid
    tp = int((p & g).sum())
    return tp, int(p.sum()) - tp, int(g.sum()) - tp


# ---------------------------------------------------------------------------- runner
class Runner:
    def __init__(self, *, fast, dataset, dataset_name: str, manifest: dict, cells: list[Cell],
                 targets: list[int], class_names: list[str], excluded: set[int], background: int,
                 metric_size: tuple[int, int] | None, run_dir: Path, fingerprint: dict, probe_cfg: dict,
                 log=print, on_target=None) -> None:
        self.fast = fast
        self.dataset = dataset
        self.name = dataset_name
        self.manifest = manifest
        self.cells = cells
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.class_ids = {n: i for i, n in enumerate(class_names)}
        self.excluded = set(excluded)
        self.background = background
        self.metric_size = metric_size
        self.run_dir = Path(run_dir)
        self.fingerprint = fingerprint
        self.fp_id = fingerprint_id(fingerprint)
        self.probe_cfg = dict(probe_cfg)
        self.log = log
        self.on_target = on_target      # callback(done, total, seconds) after every written target
        self.device = fast.model.device
        samples = dataset.samples
        self.id_to_index = {frame_identity(dataset_name, s)[0]: i for i, s in enumerate(samples)}
        if len(self.id_to_index) != len(samples):
            raise ValueError("frame ids are not unique")
        self.targets = sorted(targets, key=lambda i: frame_identity(dataset_name, samples[i])[0])
        self.target_ids = [frame_identity(dataset_name, samples[i])[0] for i in self.targets]
        self.queries = {c: cell_queries(manifest, c, self.class_ids) for c in cells}

    # ------------------------------------------------------------ setup
    def prepare_run_dir(self) -> None:
        (self.run_dir / "targets").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "probes").mkdir(parents=True, exist_ok=True)
        fp_path = self.run_dir / "fingerprint.json"
        text = json.dumps(self.fingerprint, indent=1, sort_keys=True, default=str)
        if fp_path.exists():
            if json.loads(fp_path.read_text()) != json.loads(text):
                raise RuntimeError(f"{fp_path} holds another configuration: refusing to mix outputs. "
                                   "Use a new run directory.")
        else:
            atomic_write_text(fp_path, text)
        layout = {"fingerprint_id": self.fp_id, "methods": list(METHODS),
                  "cells": [c.key() for c in self.cells], "class_names": self.class_names,
                  "background": self.background, "excluded_classes": sorted(self.excluded),
                  "metric_size": self.metric_size,
                  "queries": {c.key(): {self.class_names[k]: list(v) for k, v in q.items()}
                              for c, q in self.queries.items()},
                  "targets": self.target_ids}
        lay_path = self.run_dir / "layout.json"
        lay_text = json.dumps(layout, indent=1)
        if lay_path.exists() and json.loads(lay_path.read_text()) != json.loads(lay_text):
            raise RuntimeError(f"{lay_path} differs from this run's layout")
        if not lay_path.exists():
            atomic_write_text(lay_path, lay_text)

    def reference_ids(self) -> list[str]:
        ids = {f for q in self.queries.values() for refs in q.values() for f in refs}
        ids |= {r["frame_id"] for c in self.cells if c.protocol == "frame_budget"
                for r in frame_budget_refs(self.manifest, c)}
        return sorted(ids)

    def _raw(self, frame_id: str) -> dict:
        from src.datasets.validation import _load_raw_sample  # noqa: PLC0415
        return _load_raw_sample(self.dataset, self.id_to_index[frame_id])

    @torch.no_grad()
    def encode_references(self, batch_size: int = 8) -> None:
        ids = self.reference_ids()
        self.log(f"[runner] encoding {len(ids)} reference frames")
        size = self.fast.model.image_size
        self.ref_pos = {f: i for i, f in enumerate(ids)}
        self.ref_masks: dict[str, np.ndarray] = {}
        deb, norm = [], []
        for start in range(0, len(ids), batch_size):
            chunk = ids[start:start + batch_size]
            imgs = []
            for f in chunk:
                s = self._raw(f)
                imgs.append(self.fast.load_image(Image.fromarray(s["image"]))[0])
                self.ref_masks[f] = np.asarray(s["mask"])
            d, n = self.fast.encode_references_with_norm(torch.cat(imgs), batch_size=batch_size)
            deb.append(d)
            norm.append(n.cpu())
        self.ref_deb = torch.cat(deb)                     # (R, C, h, w) on GPU
        self.ref_norm = torch.cat(norm)                   # (R, C, h, w) on CPU
        self.grid = tuple(self.ref_deb.shape[-2:])
        self._small: dict[tuple[str, int], torch.Tensor] = {}
        self.image_size = size

    def small_mask(self, frame_id: str, cls: int) -> torch.Tensor:
        key = (frame_id, cls)
        if key not in self._small:
            full = self.fast.load_mask(torch.from_numpy(self.ref_masks[frame_id] == cls))[0]
            self._small[key] = self.fast.downsample_ref_mask(full, *self.grid)
        return self._small[key]

    # ------------------------------------------------------------ probes
    def probe_jobs(self) -> dict[str, tuple[tuple[str, ...], int | None, dict[str, set[int]] | None]]:
        """{fit key: (reference ids, binary class or None, allowed classes per frame or None)}."""
        jobs = {}
        for cell in self.cells:
            if cell.protocol == "per_class":
                for cls, refs in self.queries[cell].items():
                    jobs[f"{cell.key()}/c{cls}"] = (refs, cls, None)
            else:
                refs = frame_budget_refs(self.manifest, cell)
                if refs:
                    allowed = {r["frame_id"]: {self.background} | {self.class_ids[n] for n in r["classes"]}
                               for r in refs}
                    jobs[cell.key()] = (tuple(r["frame_id"] for r in refs), None, allowed)
        return jobs

    def probe_path(self, key: str) -> Path:
        return self.run_dir / "probes" / (key.replace("/", "__") + ".pt")

    def fit_probes(self) -> None:
        self.probes: dict[str, ProbeFit] = {}
        jobs = self.probe_jobs()
        fitted = 0
        t0 = time.perf_counter()
        for key, (refs, binary_class, allowed) in jobs.items():
            path = self.probe_path(key)
            if path.exists():
                state = torch.load(path, map_location="cpu", weights_only=True)
                if state["fingerprint_id"] != self.fp_id:
                    raise RuntimeError(f"{path}: fingerprint {state['fingerprint_id']} != {self.fp_id}")
                self.probes[key] = ProbeFit.from_state(state["fit"])
                continue
            feats = self.ref_norm[[self.ref_pos[f] for f in refs]].to(self.device)
            labels = torch.stack([
                reference_labels(self.ref_masks[f], self.image_size, self.num_classes, self.excluded,
                                 None if allowed is None else allowed[f]) for f in refs]).to(self.device)
            fit = fit_probe(feats, labels, binary_class=binary_class, l2=float(self.probe_cfg["l2"]),
                            max_iter=int(self.probe_cfg["max_iter"]),
                            tolerance_grad=float(self.probe_cfg["tolerance_grad"]),
                            tolerance_change=float(self.probe_cfg["tolerance_change"]))
            fit.info["refs"] = list(refs)
            atomic_save_torch(path, {"fingerprint_id": self.fp_id, "fit": fit.state()})
            self.probes[key] = ProbeFit.from_state(fit.state())
            fitted += 1
        not_conv = [k for k, p in self.probes.items() if not p.converged]
        summary = {"fits": len(self.probes), "fitted_now": fitted, "not_converged": not_conv,
                   "iterations_max": max((p.iterations for p in self.probes.values()), default=0)}
        atomic_write_text(self.run_dir / "probes_summary.json", json.dumps(summary, indent=1))
        self.log(f"[runner] probes: {len(self.probes)} ({fitted} fitted in {time.perf_counter() - t0:.0f}s), "
                 f"not converged: {len(not_conv)}")

    # ------------------------------------------------------------ targets
    @torch.no_grad()
    def process_target(self, index: int) -> dict[str, np.ndarray]:
        fast = self.fast
        s = _load_target(self.dataset, index)
        gt = torch.from_numpy(np.asarray(s["mask"]).astype(np.int64)).to(self.device)
        native = tuple(gt.shape[-2:])
        valid = (gt >= 0) & (gt < self.num_classes)
        for c in self.excluded:
            valid &= gt != c
        image, orig = fast.load_image(Image.fromarray(s["image"]))
        if tuple(orig) != native:
            raise ValueError(f"image {orig} and mask {native} sizes differ")
        state = fast.prepare_target(image, orig)
        nn = {f: fast.nn_index(self.ref_deb[i], state) for f, i in self.ref_pos.items()}
        metric_size = self.metric_size or native

        n_cells, n_methods, k = len(self.cells), len(METHODS), self.num_classes
        maps = np.zeros((n_cells, n_methods, *metric_size), dtype=np.uint8)
        binary = np.full((n_cells, n_methods, k, 3), -1, dtype=np.int32)
        candidates = np.full((n_cells, k), -1, dtype=np.int32)
        # INSID3 diagnostics per (cell, class); -1 / NaN where the class is not queried
        fallback = np.full((n_cells, k), -1, dtype=np.int8)
        seed_score = np.full((n_cells, k), np.nan, dtype=np.float32)
        merged = np.full((n_cells, k), -1, dtype=np.int16)
        # composition conflicts per (cell, method): (conflict, won, lost); -1 for the multi-class probe
        conflicts = np.full((n_cells, n_methods, 3), -1, dtype=np.int32)
        memo: dict[tuple[int, tuple[str, ...]], tuple] = {}

        for ci, cell in enumerate(self.cells):
            queries = self.queries[cell]
            # ---- INSID3
            masks = {r: {} for r in REFINERS}
            scores = {}
            for cls, refs in queries.items():
                key = (cls, refs)
                if key not in memo:
                    pred = fast.predict_small(state, self.ref_deb[[self.ref_pos[f] for f in refs]],
                                              [self.small_mask(f, cls) for f in refs], [nn[f] for f in refs])
                    finals = {r: fast.finalize(pred.mask, state, r).reshape(native).bool() for r in REFINERS}
                    memo[key] = (pred.pixel_score, finals, pred)
                score, finals, pred = memo[key]
                scores[cls] = score
                for r in REFINERS:
                    masks[r][cls] = finals[r]
                candidates[ci, cls] = pred.candidates
                fallback[ci, cls] = int(pred.forward_fallback)
                seed_score[ci, cls] = pred.seed_score
                merged[ci, cls] = pred.merged_clusters
            for mi, r in enumerate(REFINERS):
                cmap = (compose_insid3(masks[r], scores, self.background) if queries
                        else empty_map(native, self.background, self.device))
                maps[ci, mi] = to_metric_resolution(cmap, self.metric_size).cpu().numpy().astype(np.uint8)
                conflicts[ci, mi] = conflict_stats(masks[r], cmap, gt, valid)
                for cls in queries:
                    binary[ci, mi, cls] = binary_counts(masks[r][cls], gt == cls, valid)
            # ---- probe
            pi = METHODS.index("probe")
            if cell.protocol == "per_class":
                probs = {cls: torch.sigmoid(probe_logits(self.probes[f"{cell.key()}/c{cls}"], state.feat, native)[0])
                         for cls in queries}
                cmap = (compose_binary_probes(probs, self.background) if probs
                        else empty_map(native, self.background, self.device))
                for cls, p in probs.items():
                    binary[ci, pi, cls] = binary_counts(p > 0.5, gt == cls, valid)
                conflicts[ci, pi] = conflict_stats({c: p > 0.5 for c, p in probs.items()}, cmap, gt, valid)
            else:
                fit = self.probes.get(cell.key())
                if fit is None:
                    cmap = empty_map(native, self.background, self.device)
                else:
                    logits = probe_logits(fit, state.feat, native)
                    cmap = torch.tensor(fit.classes, device=self.device)[logits.argmax(dim=0)]
                for cls in queries:
                    binary[ci, pi, cls] = binary_counts(cmap == cls, gt == cls, valid)
            maps[ci, pi] = to_metric_resolution(cmap, self.metric_size).cpu().numpy().astype(np.uint8)
        return {"maps": maps, "binary": binary, "candidates": candidates, "forward_fallback": fallback,
                "seed_score": seed_score, "merged_clusters": merged, "conflicts": conflicts,
                "num_clusters": np.array(state.num_clusters, dtype=np.int32)}

    def run(self, stop: StopFlag) -> int:
        """Process the missing targets; return 0 when all are done, EXIT_INCOMPLETE if stopped."""
        done_now = 0
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        for index, frame_id in zip(self.targets, self.target_ids):
            path = target_file(self.run_dir, frame_id)
            if path.exists():
                with np.load(path) as data:
                    if str(data["fingerprint_id"]) != self.fp_id:
                        raise RuntimeError(f"{path} was written by another configuration")
                continue
            if stop.should_stop(done_now):
                self.log(f"[runner] stopping: {done_now} targets done in this run")
                return EXIT_INCOMPLETE if done_now else EXIT_NO_PROGRESS
            t0 = time.perf_counter()
            out = self.process_target(index)
            elapsed = time.perf_counter() - t0
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_save_npz(path, **out, fingerprint_id=np.array(self.fp_id), frame_id=np.array(frame_id),
                            gpu=np.array(gpu), seconds=np.array(elapsed))
            done_now += 1
            self.log(f"[runner] {frame_id}: {elapsed:.1f}s")
            if self.on_target is not None:
                self.on_target(count_done(self.run_dir), len(self.target_ids), elapsed)
        total = sum(1 for f in self.target_ids if target_file(self.run_dir, f).exists())
        if total == len(self.target_ids):
            atomic_write_text(self.run_dir / "DONE", json.dumps({"targets": total, "fingerprint_id": self.fp_id}))
            return 0
        return EXIT_INCOMPLETE


def _load_target(dataset, index: int) -> dict:
    from src.datasets.validation import _load_raw_sample  # noqa: PLC0415
    return _load_raw_sample(dataset, index)


def count_done(run_dir: Path) -> int:
    return len(list((Path(run_dir) / "targets").glob("*.npz")))
