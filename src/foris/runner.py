"""FoRIS on every cell of one target video: ``src/insid3/runner.py`` with the official FoRIS in place of INSID3.

Same cells, queries, targets, evaluated pixels, composition rule and file format (``maps``, ``binary``,
``conflicts``), so INSID3 and FoRIS files are read by the same code. No linear probe (it does not depend on the
method). Per (cell, class) also: ``debiased`` int8 (-1 not queried), ``score_min`` / ``score_max`` of the response
before the min-max normalisation. FoRIS never returns an empty mask, so these are the only trace of how strong the
response was when the class is absent; they are saved, not used.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image

from src.insid3.compose import compose_insid3, conflict_stats, empty_map
from src.insid3.masks import binary_counts, to_metric_resolution, valid_mask
from src.insid3.protocols import REFINERS
from src.insid3.runner import Runner

METHODS = tuple(f"foris_{r}" for r in REFINERS)


class ForisRunner(Runner):
    def prepare_run_dir(self) -> None:
        self.run_files.prepare("targets")
        layout = {"fingerprint_id": self.fp_id, "methods": list(METHODS), "cells": [c.key() for c in self.cells],
                  "selection": self.manifest["selection"], "class_names": self.class_names,
                  "background": self.background, "excluded_classes": sorted(self.excluded),
                  "metric_size": self.metric_size,
                  "queries": {c.key(): {self.class_names[k]: list(v) for k, v in q.items()}
                              for c, q in self.queries.items()},
                  "targets": self.target_ids}
        self.run_files.write_once("layout.json", json.dumps(layout, indent=1), "differs from this run's layout")

    @torch.no_grad()
    def encode_references(self, batch_size: int = 8) -> None:
        wanted: dict[str, set[int]] = {}
        for q in self.queries.values():
            for cls, refs in q.items():
                for f in refs:
                    wanted.setdefault(f, set()).add(cls)
        ids = sorted(wanted)
        self.log(f"[foris] encoding {len(ids)} reference frames")
        self.ref_pos = {f: i for i, f in enumerate(ids)}
        self.ref_masks, features = {}, []
        for start in range(0, len(ids), batch_size):
            images = []
            for f in ids[start:start + batch_size]:
                s = self.context.sample(f)
                labels, image = np.asarray(s["mask"]), Image.fromarray(s["image"])
                for cls in sorted(wanted[f]):
                    tensor, self.ref_masks[f, cls] = self.fast.load_reference(image, torch.from_numpy(labels == cls))
                images.append(tensor)
            features.append(self.fast.encode(torch.stack(images)))
        self.ref_features = torch.cat(features)

    def predict(self, target, cls: int, refs: tuple[str, ...]):
        return self.fast.predict(target, self.ref_features[[self.ref_pos[f] for f in refs]],
                                 torch.stack([self.ref_masks[f, cls] for f in refs]))

    @torch.no_grad()
    def process_target(self, index: int) -> dict[str, np.ndarray]:
        s = self.context.sample(index)
        gt = torch.from_numpy(np.asarray(s["mask"]).astype(np.int64)).to(self.device)
        native = tuple(gt.shape[-2:])
        valid = valid_mask(gt, self.num_classes, self.excluded)
        target = self.fast.prepare_target(Image.fromarray(s["image"]))
        if target.orig_size != native:
            raise ValueError(f"image {target.orig_size} and mask {native} sizes differ")

        n_cells, n_methods, k = len(self.cells), len(METHODS), self.num_classes
        maps = np.zeros((n_cells, n_methods, *(self.metric_size or native)), dtype=np.uint8)
        binary = np.full((n_cells, n_methods, k, 3), -1, dtype=np.int32)
        conflicts = np.full((n_cells, n_methods, 3), -1, dtype=np.int32)
        debiased = np.full((n_cells, k), -1, dtype=np.int8)
        score_min, score_max = (np.full((n_cells, k), np.nan, dtype=np.float32) for _ in range(2))
        memo: dict[tuple, tuple] = {}
        for ci, cell in enumerate(self.cells):
            queries = self.queries[cell]
            for cls, refs in queries.items():
                if (cls, refs) not in memo:
                    p = self.predict(target, cls, refs)
                    counts = [binary_counts(p.masks[r], gt == cls, valid) for r in REFINERS]
                    memo[cls, refs] = p, counts, float(p.score.min()), float(p.score.max())
                p, binary[ci, :, cls], score_min[ci, cls], score_max[ci, cls] = memo[cls, refs]
                debiased[ci, cls] = p.debiased
            found = {cls: memo[cls, refs][0] for cls, refs in queries.items()}
            for mi, r in enumerate(REFINERS):
                claims = {cls: p.masks[r] for cls, p in found.items()}
                cmap = (compose_insid3(claims, {cls: p.score for cls, p in found.items()}, self.background)
                        if queries else empty_map(native, self.background, self.device))
                maps[ci, mi] = to_metric_resolution(cmap, self.metric_size).cpu().numpy().astype(np.uint8)
                conflicts[ci, mi] = conflict_stats(claims, cmap, gt, valid)
        return {"maps": maps, "binary": binary, "conflicts": conflicts, "debiased": debiased,
                "score_min": score_min, "score_max": score_max}
