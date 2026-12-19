"""Numbers and layout shared by the report scripts (``scripts/insid3/reports/``).

mIoU is the paper's: counts summed over the frames that contain the class, mean over the foreground classes.
Dice is the per-image mean, background included. Both exist in two versions: over the classes covered by the
references (the evaluation's own metric) and over all the classes, where a class without references is never
predicted and counts 0 (only the frame-budget protocol can leave classes uncovered).
"""
from __future__ import annotations

import math
import statistics as st
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import pandas as pd

from src.insid3.results import Run, result_records, with_cell_columns

Key = tuple[str, int, str]      # protocol, N, method
NS = (1, 2, 4, 5, 8, 16)        # every N of the study
SHOWN = (1, 5, 16)              # those of the short tables and of the figures


@dataclass(frozen=True)
class Score:
    """One (cell, method) of one run."""

    miou: float
    miou_without: float         # without the left-out class of the dataset
    dice: float
    miou_covered: float
    dice_covered: float
    covered: int                # classes with references
    classes: int
    iou: dict[str, float]       # paper IoU per class


def is_number(value: Any) -> bool:
    return value is not None and not math.isnan(value)


def class_key(name: str) -> str:
    """Class name as both INSID3 and the baselines can be matched on."""
    return name.lower().replace(" ", "_").replace("-", "_")


def mean_sd(units: dict[str, list[float]]) -> tuple[float, float]:
    """Mean over the draws of each unit and then over the units; SD over all the evaluations."""
    return st.mean(st.mean(v) for v in units.values()), st.stdev([x for v in units.values() for x in v])


@dataclass
class Scores:
    values: dict[Key, dict[str, list[Score]]]       # unit -> one score per draw
    empty: pd.Series                                # (protocol, N) -> INSID3 queries without candidates, class present

    def _units(self, key: Key, field: str) -> dict[str, list[float]]:
        return {u: [getattr(s, field) for s in v] for u, v in self.values[key].items()}

    def mean_sd(self, key: Key, field: str) -> tuple[float, float]:
        return mean_sd(self._units(key, field))

    def mean(self, key: Key, field: str) -> float:
        return self.mean_sd(key, field)[0]

    def sd(self, key: Key, field: str) -> float:
        return self.mean_sd(key, field)[1]

    def covered(self, key: Key) -> str:
        """``<mean number of covered classes>/<classes>``."""
        rows = [s for v in self.values[key].values() for s in v]
        return f"{st.mean(s.covered for s in rows):.1f}/{rows[0].classes}"


def paper_iou(counts: pd.DataFrame, by) -> pd.Series:
    """Paper IoU: TP, FP and FN summed over the rows of every group."""
    x = counts.groupby(by)[["tp", "fp", "fn"]].sum()
    return x.tp / (x.tp + x.fp + x.fn)


def per_image_dice(counts: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``image_counts`` whose class is in the frame, with their Dice ``d``."""
    rows = counts[(counts.tp + counts.fn) > 0].copy()
    rows["d"] = 2 * rows.tp / (2 * rows.tp + rows.fp + rows.fn)
    return rows


def query_outcomes(run: Run) -> pd.DataFrame:
    """INSID3 queries whose class is in the frame: diagnostics + counts of the bilinear mask."""
    keys = ["cell", "frame_id", "class_id"]
    counts = run.table("paper_counts")
    counts = counts[counts.method == "insid3_bilinear"][keys + ["tp", "fp", "fn"]]
    rows = run.table("diagnostics").merge(counts, on=keys)
    rows = rows[(rows.tp + rows.fn) > 0]
    return with_cell_columns(rows).assign(empty=rows.candidates == 0)


def load_scores(runs: Sequence[Run], methods: Sequence[str], *, leave_out: str | None = None,
                draws: int = 5) -> Scores:
    """Scores of the runs of one dataset and one encoder; every (protocol, N, method) must have all its draws."""
    values: dict[Key, dict[str, list[Score]]] = {}
    queries = []
    for run in runs:
        present = per_image_dice(run.table("image_counts", methods))
        dice = (present.groupby(["method", "cell", "frame_id"], observed=True).d.mean()
                .groupby(["method", "cell"], observed=True).mean())
        records = [r for r in result_records([run]) if r.method in methods]
        full = next(r for r in records if r.cell.protocol == "per_class")
        classes = [c for c, v in full.data["paper"]["iou"].items() if is_number(v)]
        for r in records:
            iou, metrics = r.data["paper"]["iou"], r.data["metrics"]

            def over(names: Iterable[str]) -> float:
                return st.mean(iou.get(c) or 0.0 for c in names)

            score = Score(miou=over(classes), miou_without=over(c for c in classes if c != leave_out),
                          dice=float(dice[(r.method, r.cell.key())]), miou_covered=r.data["paper"]["miou"],
                          dice_covered=metrics["dice"], covered=sum(c in iou for c in classes), classes=len(classes), iou=iou)
            if r.cell.protocol == "per_class" and max(abs(score.miou - score.miou_covered),
                                                      abs(score.dice - score.dice_covered)) >= 1e-4:
                raise ValueError(f"{run.path} {r.cell.key()}: every class is covered but the two versions differ")
            values.setdefault((r.cell.protocol, r.cell.n, r.method), {}).setdefault(r.unit, []).append(score)
        queries.append(query_outcomes(run))
    for key, units in values.items():
        if any(len(v) != draws for v in units.values()):
            raise ValueError(f"{key}: expected {draws} draws, found { {u: len(v) for u, v in units.items()} }")
    return Scores(values, pd.concat(queries).groupby(["protocol", "n"])["empty"].mean())


def html_table(corner: str, groups: Sequence[tuple[str, int]], columns: Sequence[str],
               rows: Iterable[tuple[Any, Sequence[str]]]) -> list[str]:
    """Lines of a table with grouped columns (Markdown has no column span)."""
    return ["<table>", "<thead>", f'<tr><th rowspan="2">{corner}</th>'
            + "".join(f'<th colspan="{n}" align="center">{title}</th>' for title, n in groups) + "</tr>",
            "<tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr>", "</thead>", "<tbody>",
            *(f"<tr><td>{head}</td>" + "".join(f'<td align="right">{c}</td>' for c in cells) + "</tr>"
              for head, cells in rows), "</tbody>", "</table>\n"]
