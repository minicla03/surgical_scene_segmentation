"""How many INSID3 queries have no candidate patch (empty mask) although the class is in the frame, per class and N.

``per_class`` protocol, test set, reads saved evaluations only:  python scripts/insid3/reports/empty_masks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.results import find_runs, study_datasets  # noqa: E402
from src.insid3.tables import paper_iou, query_outcomes  # noqa: E402

BY = ["dataset", "class", "n"]


def show(title: str, values: pd.Series) -> None:
    print(title + "\n", values.unstack("n").round(2).to_string())


def main() -> None:
    parts = []
    for dataset in study_datasets():
        for run in find_runs(paths.RUNS, dataset):
            q = query_outcomes(run)
            parts.append(q[q.protocol == "per_class"].assign(dataset=dataset, **{
                "class": q.class_id.map(dict(enumerate(run.layout["class_names"])))}))
    q = pd.concat(parts)
    q["missed"] = q.tp < 0.05 * (q.tp + q.fn)
    show("share of queries without candidates, class present", q.groupby(BY)["empty"].mean())
    show("share of queries with recall < 5%", q.groupby(BY).missed.mean())
    show("IoU where NOT empty", paper_iou(q[~q["empty"]], BY))
    show("IoU, all the queries (draws summed)", paper_iou(q, BY))
    total = q.groupby(BY)[["tp", "fp", "fn"]].sum()
    show("precision", total.tp / (total.tp + total.fp))
    show("recall", total.tp / (total.tp + total.fn))


if __name__ == "__main__":
    main()
