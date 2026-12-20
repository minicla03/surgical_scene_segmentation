"""Evaluated run directories: which ones belong to a question, and their content.

A run is chosen by its fingerprint (dataset, split, evaluated set, encoder, tag), never by the name of its
folder. The N=5 runs (tag ``n5``) hold cells added later to the same draws: by default they are read together
with the main run, and share its ``unit`` (one evaluation of one split).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
from omegaconf import OmegaConf

from src.insid3.evaluation import CellResult
from src.insid3.params import load_config
from src.insid3.protocols import Cell
from src.insid3.run_identity import run_name

EVAL_TABLES = ("image_counts", "paper_counts", "diagnostics", "conflicts", "frames")
MAIN_AND_N5 = (None, "n5")


@dataclass(frozen=True)
class StudyDataset:
    """What the reports say about a dataset (``configs/insid3/datasets.yaml``)."""

    name: str
    title: str
    splits: list[str]
    baselines: dict[str, str]           # folder -> name shown
    baseline_units: dict[str, Any]      # repeated trainings: {n: 4, name: folds}
    leave_out: str | None = None        # class also reported without


def study_datasets(names: Iterable[str] | None = None) -> dict[str, StudyDataset]:
    """Datasets of the study in the order of the file, or the named ones."""
    known = OmegaConf.to_container(load_config("datasets"))
    return {n: StudyDataset(name=n, **known[n]) for n in (known if names is None else names)}


@dataclass(frozen=True)
class Baseline:
    """One supervised training re-evaluated on the same test frames (``scripts/eval_test_counts.py``)."""

    path: Path

    @property
    def model(self) -> str:
        return self.path.parent.name

    @property
    def unit(self) -> str:
        """Fold or seed."""
        return self.path.name

    @property
    def counts(self) -> Path:
        return self.path / "counts.npz"

    @cached_property
    def meta(self) -> dict[str, Any]:
        return json.loads((self.path / "meta.json").read_text())


def find_baselines(root: Path, dataset: str, model: str = "*") -> list[Baseline]:
    return [Baseline(p.parent) for p in sorted((Path(root) / dataset).glob(f"{model}/*/meta.json"))]


@dataclass(frozen=True)
class Run:
    path: Path
    config: dict[str, Any]

    @property
    def split(self) -> str:
        return self.config["split"]

    @property
    def encoder(self) -> str | None:
        """Encoder of the study; None = official DINOv3-L of the main campaign."""
        return self.config.get("encoder") or None

    @property
    def tag(self) -> str | None:
        return self.config.get("tag") or None

    @property
    def unit(self) -> str:
        """The evaluation this run belongs to: same split and encoder, any added N."""
        return run_name({**self.config, "encoder": None, "tag": None})

    @cached_property
    def layout(self) -> dict:
        return json.loads((self.path / "layout.json").read_text())

    @cached_property
    def results(self) -> dict[str, dict]:
        """``results.json``: {cell: {method: metrics}}."""
        return json.loads((self.path / "eval" / "results.json").read_text())

    def table(self, name: str, methods: Sequence[str] | None = None):
        """One of ``EVAL_TABLES``; ``methods``: only their rows."""
        import pandas as pd  # noqa: PLC0415
        filters = None if methods is None else [("method", "in", list(methods))]
        return pd.read_parquet(self.path / "eval" / f"{name}.parquet", filters=filters)


def run_at(path: Path) -> Run:
    return Run(Path(path), json.loads((Path(path) / "fingerprint.json").read_text())["config"])


def find_runs(root: Path, dataset: str, *, eval_split: str = "test", encoder: str | None = None,
              tags: Sequence[str | None] = MAIN_AND_N5, splits: Sequence[str] | None = None) -> list[Run]:
    """Evaluated runs of a dataset, by split and then in the order of ``tags``. At most one per (split, tag)."""
    found: dict[tuple[str, int], list[Run]] = {}
    for evaluated in sorted(Path(root).glob("*/*/eval/results.json")):
        run = run_at(evaluated.parents[1])
        if (run.config["dataset"], run.config["eval_split"], run.encoder) != (dataset, eval_split, encoder):
            continue
        if run.tag in tags and (splits is None or run.split in splits):
            found.setdefault((run.split, list(tags).index(run.tag)), []).append(run)
    for runs in found.values():
        if len(runs) > 1:
            raise RuntimeError(f"{run_name(runs[0].config)}: {len(runs)} evaluated run directories "
                               f"({[r.path.name for r in runs]})")
    return [found[key][0] for key in sorted(found)]


def only_run_directory(folder: Path) -> Path:
    """The run directory (with a layout) of a run name's folder; evaluated or not, but exactly one."""
    dirs = [p.parent for p in sorted(Path(folder).glob("*/layout.json"))]
    if len(dirs) != 1:
        raise ValueError(f"{Path(folder).name}: expected one run directory, found {dirs}")
    return dirs[0]


@dataclass(frozen=True)
class Record:
    """One (cell, method) of one evaluated run."""

    run: Run
    cell: Cell
    method: str
    data: dict[str, Any]

    @property
    def unit(self) -> str:
        return self.run.unit


def result_records(runs: Iterable[Run]) -> Iterator[Record]:
    for run in runs:
        for key, by_method in run.results.items():
            for method, data in by_method.items():
                yield Record(run, Cell.parse(key), method, data)


def with_cell_columns(table):
    """A table with a ``cell`` column, plus the ``protocol``, ``draw`` and ``n`` of the cell."""
    cells = {key: Cell.parse(key) for key in table.cell.unique()}
    return table.assign(**{f: table.cell.map({k: getattr(c, f) for k, c in cells.items()}) for f in ("protocol", "draw", "n")})


def load_eval(run_dir: Path, layout: dict) -> tuple[list[CellResult], dict]:
    """Results and raw tables of an evaluation already on disk, as ``evaluation.evaluate_run`` returns them."""
    import pandas as pd  # noqa: PLC0415
    out = Path(run_dir) / "eval"
    if not (out / "results.json").exists():
        raise SystemExit(f"{out}/results.json missing: evaluate the run first")
    data = json.loads((out / "results.json").read_text())
    results = []
    for cell in layout["cells"]:
        for method in layout["methods"]:
            d = data[cell][method]
            results.append(CellResult(cell=cell, method=method, metrics=d["metrics"], per_class=d["per_class"],
                                      confusion=np.asarray(d["confusion"], dtype=np.int64), paper=d["paper"],
                                      extra=d["extra"], queried=d["queried"]))
    return results, {k: pd.read_parquet(out / f"{k}.parquet") for k in EVAL_TABLES}
