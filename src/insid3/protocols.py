"""Reference protocols (design doc 5 and 8): which classes a cell queries, with which references, and how the
linear-probe control is fitted and read.

A cell is one (protocol, draw, N). A protocol is one class registered with ``@register(name)``: the runner, the
evaluation and the latency benchmark only use this interface. Its references must be drawn in the manifest
(``references.build_manifest``).
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterator

import torch

from src.insid3.compose import compose_binary_probes, empty_map
from src.insid3.probe import probe_logits

REFINERS = ("bilinear", "crf")
PROBE = "probe"
METHODS = tuple(f"insid3_{r}" for r in REFINERS) + (PROBE,)
PROTOCOLS: dict[str, "Protocol"] = {}
_CELL = re.compile(r"^(?P<protocol>[a-z_]+)/d(?P<draw>\d+)/n(?P<n>\d+)$")

Queries = dict[int, tuple[str, ...]]        # {class id: reference frame ids}


@dataclass(frozen=True)
class Cell:
    protocol: str
    draw: int
    n: int

    def key(self) -> str:
        return f"{self.protocol}/d{self.draw}/n{self.n}"

    @classmethod
    def parse(cls, key: str) -> "Cell":
        m = _CELL.match(key)
        if m is None:
            raise ValueError(f"not a cell: {key}")
        return cls(m["protocol"], int(m["draw"]), int(m["n"]))


def build_cells(manifest: dict, protocols, draws: int, n_list) -> list[Cell]:
    if draws > int(manifest["config"]["draws"]):
        raise ValueError(f"draws={draws} but the manifest has {manifest['config']['draws']}")
    missing = set(n_list) - set(manifest["config"]["n_list"])
    if missing:
        raise ValueError(f"N {sorted(missing)} not in the manifest")
    return [Cell(p, d, int(n)) for p in protocols for d in range(draws) for n in n_list]


def register(name: str):
    def add(cls):
        PROTOCOLS[name] = cls()
        return cls
    return add


def protocol(name: str) -> "Protocol":
    if name not in PROTOCOLS:
        raise ValueError(f"unknown protocol {name}; known: {sorted(PROTOCOLS)}")
    return PROTOCOLS[name]


class Protocol(ABC):
    label: str                      # in tables
    probe_claims_overlap: bool      # the probe's classes may claim the same pixel (composition conflicts)

    # ------------------------------------------------------------ references
    @abstractmethod
    def queries(self, manifest: dict, cell: Cell, class_ids: dict[str, int]) -> Queries:
        """Classes queried in the cell, by increasing id, and their references."""

    @abstractmethod
    def reference_frames(self, manifest: dict, cell: Cell, queries: Queries) -> list[str]:
        """Distinct annotated frames the cell uses."""

    @abstractmethod
    def reference_rows(self, manifest: dict, draw: int, n: int, cap: int) -> Iterator[dict[str, Any]]:
        """References to show: ``label``, ``reference`` (manifest entry), ``area``, ``classes`` annotated.
        ``cap``: at most this many frames per class where a protocol has references per class."""

    # ------------------------------------------------------------ linear probe
    @abstractmethod
    def probe_jobs(self, manifest: dict, cell: Cell, queries: Queries, class_ids: dict[str, int],
                   background: int) -> dict[str, tuple]:
        """{fit key: (reference ids, binary class or None, allowed classes per frame or None)}."""

    @abstractmethod
    def cell_probes(self, probes: dict, cell: Cell, queries: Queries) -> Any:
        """The fits of the cell among ``probes`` {fit key: ProbeFit}."""

    @abstractmethod
    def probe_scores(self, cell_probes, feat: torch.Tensor, size: tuple[int, int]) -> Any:
        """Scores of a target at ``size`` from its features (1, C, h, w)."""

    @abstractmethod
    def probe_compose(self, cell_probes, scores, background: int, size: tuple[int, int], device) -> torch.Tensor:
        """Class map (H, W) from the scores."""

    @abstractmethod
    def probe_claims(self, scores, class_map: torch.Tensor, queries: Queries) -> dict[int, torch.Tensor]:
        """{queried class: binary prediction (H, W)}, for the paper metric."""


@register("per_class")
class PerClass(Protocol):
    """N references for every class; one binary probe per class."""

    label = "per-class"
    probe_claims_overlap = True

    def queries(self, manifest, cell, class_ids):
        """The class's first N references, if it has at least N (a short pool gives no N-shot set: the class
        is N/A at that N)."""
        out = {}
        for name, info in manifest["per_class"].items():
            d = info["draws"][cell.draw]
            if cell.n in d["available_n"]:
                out[class_ids[name]] = tuple(r["frame_id"] for r in d["references"][:cell.n])
        return dict(sorted(out.items()))

    def reference_frames(self, manifest, cell, queries):
        return sorted({f for refs in queries.values() for f in refs})

    def reference_rows(self, manifest, draw, n, cap):
        for cls, info in manifest["per_class"].items():
            d = info["draws"][draw]
            if n in d["available_n"]:
                for r in d["references"][:min(n, cap)]:
                    yield {"label": cls, "reference": r, "area": r["area"], "classes": [cls]}

    def probe_jobs(self, manifest, cell, queries, class_ids, background):
        return {f"{cell.key()}/c{cls}": (refs, cls, None) for cls, refs in queries.items()}

    def cell_probes(self, probes, cell, queries):
        return {cls: probes[f"{cell.key()}/c{cls}"] for cls in queries}

    def probe_scores(self, cell_probes, feat, size):
        return {cls: torch.sigmoid(probe_logits(fit, feat, size)[0]) for cls, fit in cell_probes.items()}

    def probe_compose(self, cell_probes, scores, background, size, device):
        return compose_binary_probes(scores, background) if scores else empty_map(size, background, device)

    def probe_claims(self, scores, class_map, queries):
        return {cls: p > 0.5 for cls, p in scores.items()}


@register("frame_budget")
class FrameBudget(Protocol):
    """N annotated frames in all; one multi-class probe."""

    label = "frame-budget"
    probe_claims_overlap = False

    @staticmethod
    def _references(manifest, cell) -> list[dict]:
        d = manifest["frame_budget"]["draws"][cell.draw]
        return d["references"][:cell.n] if cell.n in d["available_n"] else []

    def queries(self, manifest, cell, class_ids):
        """The references among the first N frames that contain the class (with area >= min_area)."""
        refs, out = self._references(manifest, cell), {}
        for name in manifest["config"]["evaluable_classes"]:
            ids = tuple(r["frame_id"] for r in refs if name in r["classes"])
            if ids:
                out[class_ids[name]] = ids
        return dict(sorted(out.items()))

    def reference_frames(self, manifest, cell, queries):
        return [r["frame_id"] for r in self._references(manifest, cell)]

    def reference_rows(self, manifest, draw, n, cap):
        for r in manifest["frame_budget"]["draws"][draw]["references"][:n]:
            yield {"label": ", ".join(sorted(r["classes"])), "reference": r, "area": float(sum(r["classes"].values())),
                   "classes": list(r["classes"])}

    def probe_jobs(self, manifest, cell, queries, class_ids, background):
        refs = self._references(manifest, cell)
        if not refs:
            return {}
        allowed = {r["frame_id"]: {background} | {class_ids[n] for n in r["classes"]} for r in refs}
        return {cell.key(): (tuple(r["frame_id"] for r in refs), None, allowed)}

    def cell_probes(self, probes, cell, queries):
        return probes.get(cell.key())

    def probe_scores(self, cell_probes, feat, size):
        return None if cell_probes is None else probe_logits(cell_probes, feat, size)

    def probe_compose(self, cell_probes, scores, background, size, device):
        if cell_probes is None:
            return empty_map(size, background, device)
        return torch.tensor(cell_probes.classes, device=device)[scores.argmax(dim=0)]

    def probe_claims(self, scores, class_map, queries):
        return {cls: class_map == cls for cls in queries}
