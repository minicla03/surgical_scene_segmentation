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

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.insid3.bookkeeping import EXIT_INCOMPLETE, EXIT_NO_PROGRESS, StopFlag, atomic_save_npz, atomic_save_torch, \
    atomic_write_text
from src.insid3.compose import compose_insid3, conflict_stats, empty_map
from src.insid3.masks import binary_counts, resize_labels, to_metric_resolution, valid_mask
from src.insid3.probe import IGNORE, ProbeFit, fit_probe
from src.insid3.protocols import METHODS, PROBE, REFINERS, Cell, protocol
from src.insid3.run_identity import RunDirectory, gpu_name, probe_file, target_file


# ---------------------------------------------------------------------------- labels
def reference_labels(mask: np.ndarray, size: int, num_classes: int, excluded: set[int],
                     allowed: set[int] | None) -> torch.Tensor:
    """(size, size) uint8 labels of a reference frame for the probe.

    Nearest resize as ``load_mask`` of INSID3. Excluded classes, labels outside the class range
    and (frame budget) classes not given as reference in this frame (``allowed``) are IGNORE.
    """
    up = resize_labels(torch.from_numpy(np.asarray(mask).astype(np.int64)), (size, size))
    keep = valid_mask(up, num_classes, excluded)
    if allowed is not None:
        keep &= torch.isin(up, torch.tensor(sorted(allowed), dtype=torch.long))
    out = torch.full_like(up, IGNORE)
    out[keep] = up[keep]
    return out.to(torch.uint8)


# ---------------------------------------------------------------------------- runner
class Runner:
    """Every cell on every target of one benchmark context (``context.BenchmarkContext``)."""

    def __init__(self, *, fast, context, manifest: dict, cells: list[Cell], targets: list[int], run: RunDirectory,
                 probe_cfg: dict, native_maps: bool = False, log=print, on_target=None) -> None:
        self.fast = fast
        self.context = context
        self.manifest = manifest
        self.cells = cells
        self.class_names = context.class_names
        self.num_classes = len(context.class_names)
        self.excluded = set(context.excluded)
        self.background = context.background
        self.metric_size = None if native_maps else context.metric_size
        self.run_files = run
        self.run_dir, self.fp_id = run.path, run.fp_id
        self.probe_cfg = dict(probe_cfg)
        self.log = log
        self.on_target = on_target      # callback(done, total, seconds) after every written target
        self.device = fast.model.device
        self.targets = context.by_frame_id(targets)
        self.target_ids = [context.frame_id(i) for i in self.targets]
        self.queries = {c: protocol(c.protocol).queries(manifest, c, context.class_ids) for c in cells}

    # ------------------------------------------------------------ setup
    def prepare_run_dir(self) -> None:
        self.run_files.prepare("targets", "probes")
        layout = {"fingerprint_id": self.fp_id, "methods": list(METHODS),
                  "cells": [c.key() for c in self.cells], "class_names": self.class_names,
                  "background": self.background, "excluded_classes": sorted(self.excluded),
                  "metric_size": self.metric_size,
                  "queries": {c.key(): {self.class_names[k]: list(v) for k, v in q.items()}
                              for c, q in self.queries.items()},
                  "targets": self.target_ids}
        self.run_files.write_once("layout.json", json.dumps(layout, indent=1), "differs from this run's layout")

    def reference_ids(self) -> list[str]:
        return sorted({f for c in self.cells
                       for f in protocol(c.protocol).reference_frames(self.manifest, c, self.queries[c])})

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
                s = self.context.sample(f)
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
            jobs.update(protocol(cell.protocol).probe_jobs(self.manifest, cell, self.queries[cell],
                                                           self.context.class_ids, self.background))
        return jobs

    def fit_probes(self) -> None:
        self.probes: dict[str, ProbeFit] = {}
        jobs = self.probe_jobs()
        fitted = 0
        t0 = time.perf_counter()
        (self.run_dir / "probes").mkdir(parents=True, exist_ok=True)
        for key, (refs, binary_class, allowed) in jobs.items():
            path = probe_file(self.run_dir, key)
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
        s = self.context.sample(index)
        gt = torch.from_numpy(np.asarray(s["mask"]).astype(np.int64)).to(self.device)
        native = tuple(gt.shape[-2:])
        valid = valid_mask(gt, self.num_classes, self.excluded)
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
            pi, proto = METHODS.index(PROBE), protocol(cell.protocol)
            fits = proto.cell_probes(self.probes, cell, queries)
            probe_scores = proto.probe_scores(fits, state.feat, native)
            cmap = proto.probe_compose(fits, probe_scores, self.background, native, self.device)
            claims = proto.probe_claims(probe_scores, cmap, queries)
            for cls, claim in claims.items():
                binary[ci, pi, cls] = binary_counts(claim, gt == cls, valid)
            if proto.probe_claims_overlap:
                conflicts[ci, pi] = conflict_stats(claims, cmap, gt, valid)
            maps[ci, pi] = to_metric_resolution(cmap, self.metric_size).cpu().numpy().astype(np.uint8)
        return {"maps": maps, "binary": binary, "candidates": candidates, "forward_fallback": fallback,
                "seed_score": seed_score, "merged_clusters": merged, "conflicts": conflicts,
                "num_clusters": np.array(state.num_clusters, dtype=np.int32)}

    def run(self, stop: StopFlag) -> int:
        """Process the missing targets; return 0 when all are done, EXIT_INCOMPLETE if stopped."""
        done_now = 0
        gpu = gpu_name()
        for index, frame_id in zip(self.targets, self.target_ids):
            path = target_file(self.run_dir, frame_id)
            if self.run_files.has(path):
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
            self.run_files.mark_done(targets=total)
            return 0
        return EXIT_INCOMPLETE


def count_done(run_dir: Path) -> int:
    return len(list((Path(run_dir) / "targets").glob("*.npz")))
