"""Resumable episode loop shared by the COCO-20i calibration and benchmark (CPU)."""
from __future__ import annotations

import numpy as np
import pytest

from src.insid3 import episodes as EP
from src.insid3.bookkeeping import EXIT_INCOMPLETE, EXIT_NO_PROGRESS
from src.insid3.calibration import GRIDS, PAPER_CELL, EpisodeResult, Grid, load_counts, paper_cell
from src.insid3.run_identity import RunDirectory


class _Stop:
    def __init__(self, after):
        self.after = after

    def should_stop(self, done):
        return self.after is not None and done >= self.after


def _episode(ep):
    v = np.full((1, 1, 1), ep["id"], dtype=np.int64)
    return EpisodeResult(v, v + 1, np.array([3], np.int32), np.array([4], np.int32), np.array([0], np.int8))


def _units(run, n, chunk):
    eps = [{"id": i} for i in range(n)]
    return [EP.Unit(f"chunk {s}", run.path / "chunks" / f"chunk_{s:05d}.npz", lambda s=s: eps[s:s + chunk])
            for s in range(0, n, chunk)], eps


def test_units_stop_resume_and_keep_what_is_done(tmp_path):
    run = RunDirectory(tmp_path, {"a": 1})
    run.prepare("chunks")
    units, eps = _units(run, 5, 2)
    seen = []

    def one(ep):
        seen.append(ep["id"])
        return _episode(ep)

    def arrays(rows, chunk):
        return {**EP.stack(rows, "inter", "union"), "episode_ids": np.array([e["id"] for e in chunk])}
    assert EP.run_units(units, one, arrays, run, _Stop(0), log=lambda _: None) == EXIT_NO_PROGRESS
    assert EP.run_units(units, one, arrays, run, _Stop(1), log=lambda _: None) == EXIT_INCOMPLETE
    assert seen == [0, 1]
    assert EP.run_units(units, one, arrays, run, _Stop(None), log=lambda _: None) == 0
    assert seen == [0, 1, 2, 3, 4]
    inter, union = load_counts(tmp_path, eps, chunk=2)
    assert inter.ravel().tolist() == [0, 1, 2, 3, 4] and union.ravel().tolist() == [1, 2, 3, 4, 5]
    with pytest.raises(RuntimeError, match="other episodes"):
        load_counts(tmp_path, [{"id": i + 1} for i in range(5)], chunk=2)


def test_grid_index_and_cell_are_inverse():
    g = GRIDS["ext"]
    assert g.cell(g.index(PAPER_CELL)) == PAPER_CELL and paper_cell(g) == g.index(PAPER_CELL)
    assert Grid.from_dict(g.describe()) == g
    assert Grid.of_cells([PAPER_CELL, {"tau": 0.5, "s_frac": 0.2, "alpha": 0.2}]) == \
        Grid(taus=(0.5, 0.6), s_fracs=(0.2, 500 / 1024), alphas=(0.2,))
