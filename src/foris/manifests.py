"""Reference lists of the FoRIS runs: the frame-budget lists INSID3 used, one manifest per target video.

Draw 0 is the INCISE list of the target video, draws 1-5 the 5 random lists (``INCISE_MANIFESTS``, written by
insid3_confronto/selezione_riferimenti/12_manifests_test.py). The random lists are checked against those of the
INSID3 runs (``MANIFESTS_N5``).
"""
from __future__ import annotations

import copy

from src.insid3.protocols import Cell, build_cells

INCISE, RANDOM = "coverage_incise", "random"


def select(incise: dict, insid3: dict, n_list: list[int]) -> dict:
    """``incise``: manifest with the 6 lists; ``insid3``: manifest of the INSID3 runs of the same split."""
    for key in ("dataset", "split", "split_kwargs", "pool_groups"):
        if insid3[key] != incise[key]:
            raise ValueError(f"the two manifests differ in {key}")
    names = [(s["strategy"], s["rep"]) for s in incise["selection"]]
    if names != [(INCISE, 0)] + [(RANDOM, r) for r in range(5)]:
        raise ValueError(f"unexpected lists {names}")
    n_max = max(n_list)
    for r in range(5):
        a = insid3["frame_budget"]["draws"][r]["references"][:n_max]
        b = incise["frame_budget"]["draws"][r + 1]["references"][:n_max]
        if [x["frame_id"] for x in a] != [x["frame_id"] for x in b] or [x["classes"] for x in a] != [x["classes"] for x in b]:
            raise ValueError(f"random list {r} is not the one of the INSID3 runs")
    out = {k: copy.deepcopy(v) for k, v in incise.items() if k != "script"}
    out["config"] = {**incise["config"], "n_list": sorted(n_list), "draws": len(names)}
    out["selection"] = [{"strategy": s, "rep": r} for s, r in names]
    return out


def cells_of(manifest: dict) -> list[Cell]:
    return build_cells(manifest, ["frame_budget"], len(manifest["selection"]), manifest["config"]["n_list"])


def strategy_of(cell: Cell, selection: list[dict]) -> tuple[str, int]:
    """(strategy, repetition) of a cell."""
    s = selection[cell.draw]
    return s["strategy"], s["rep"]
