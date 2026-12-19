"""How much does INSID3 depend on which reference frames are drawn? (5 draws, test set, paper IoU, with CRF)

Descriptive only: reads the evaluated runs, no inference. Test scores must not be used to pick references.
Writes iou_per_draw.csv, per_class_spread.csv, area_vs_iou.csv and frame_budget_coverage.csv:
    python scripts/insid3/diagnostics/draw_variability.py --out DIR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.context import load_manifest  # noqa: E402
from src.insid3.results import find_runs, result_records, study_datasets  # noqa: E402

METHOD = "insid3_crf"
PERMUTATIONS = 5000


def iou_per_draw() -> pd.DataFrame:
    """One row per (split, cell, class of the test set): IoU, references that hold the class, their mean log area."""
    rows = []
    for dataset in study_datasets():
        for run in find_runs(paths.RUNS, dataset):
            manifest = load_manifest(paths.MANIFESTS_N5, dataset, run.split)[1]
            classes = [c for c in manifest["config"]["evaluable_classes"] if manifest["test"]["frames_with_class"][c]]
            for r in result_records([run]):
                if r.method != METHOD:
                    continue
                protocol, d, n, paper = r.cell.protocol, r.cell.draw, r.cell.n, r.data["paper"]
                for cls in classes:
                    if protocol == "per_class":
                        areas = [x["area"] for x in manifest["per_class"][cls]["draws"][d]["references"][:n]]
                    else:
                        areas = [x["classes"][cls] for x in manifest["frame_budget"]["draws"][d]["references"][:n]
                                 if cls in x["classes"]]
                    iou = paper["iou"].get(cls)
                    rows.append({"dataset": dataset, "unit": f"{dataset}_{run.split}", "protocol": protocol, "draw": d, "N": n,
                                 "cls": cls, "iou": np.nan if iou is None else float(iou), "refs": len(areas),
                                 "log_area": np.mean(np.log10(areas)) if areas else np.nan, "miou_json": paper["miou"]})
    return pd.DataFrame(rows)


def check(df: pd.DataFrame) -> None:
    """Complete grid; mean of the class IoUs = logged mIoU; IoU missing exactly when the class has no reference."""
    assert (df.groupby(["unit", "protocol", "N"]).draw.nunique() == 5).all()
    m = df.groupby(["unit", "protocol", "N", "draw"]).agg(a=("iou", "mean"), b=("miou_json", "first"))
    assert np.allclose(m.a, m.b, atol=1e-6), m[~np.isclose(m.a, m.b, atol=1e-6)].head()
    assert (df.iou.isna() == (df.refs == 0)).all()
    print("checks passed:", len(df), "rows")


def area_vs_iou(pc: pd.DataFrame) -> pd.DataFrame:
    """Reference area vs IoU within (unit, class): slope = IoU change for 10x area; p from permuting the draws."""
    rng = np.random.default_rng(0)
    out = []
    for (ds, n), g in pc.groupby(["dataset", "N"]):
        k = g.groupby(["unit", "cls"])
        a = (g.log_area - k.log_area.transform("mean")).to_numpy()
        y = (g.iou - k.iou.transform("mean")).to_numpy()
        groups = list(k.indices.values())
        r = np.corrcoef(a, y)[0, 1]
        null = []
        for _ in range(PERMUTATIONS):
            p = y.copy()
            for ix in groups:
                p[ix] = y[rng.permutation(ix)]
            null.append(np.corrcoef(a, p)[0, 1])
        out.append({"dataset": ds, "N": n, "points": len(g), "r": r, "slope": (a @ y) / (a @ a),
                    "p": (1 + np.sum(np.abs(null) >= abs(r))) / (PERMUTATIONS + 1)})
    return pd.DataFrame(out).set_index(["dataset", "N"])


def budget_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Cost of the classes without references in the frame budget."""
    fb = df[df.protocol == "frame_budget"].copy()
    one = df[(df.protocol == "per_class") & (df.N == 1)].groupby(["unit", "cls"]).iou.mean().rename("one_shot")
    fb = fb.join(one, on=["unit", "cls"])
    fb["zero"] = fb.iou.fillna(0)                    # a class never queried is never predicted: IoU 0
    fb["filled"] = fb.iou.fillna(fb.one_shot)        # if one reference had covered it: its mean 1-shot IoU
    fb["covered"] = fb.refs > 0
    t = fb.groupby(["dataset", "unit", "N", "draw"]).agg(covered_only=("iou", "mean"), missing_as_0=("zero", "mean"),
                                                         if_covered=("filled", "mean"), coverage=("covered", "mean"))
    t = t.groupby(["dataset", "unit", "N"]).mean().groupby(["dataset", "N"]).mean()
    t["gain"] = t.if_covered - t.missing_as_0
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.REPORTS / "variabilita_estrazioni")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_columns", 30)
    df = iou_per_draw()
    df.to_csv(out / "iou_per_draw.csv", index=False)
    check(df)
    pc = df[df.protocol == "per_class"]
    print("\n## 1. mIoU per draw, per_class (Cholec: mean over the 4 folds of the within-fold statistic)")
    x = pc.groupby(["dataset", "unit", "N", "draw"]).iou.mean().groupby(["dataset", "unit", "N"]).agg(["mean", "std", "min", "max"])
    print(x.groupby(["dataset", "N"]).mean().round(3))
    print("\n## 2. Per class: spread over the 5 draws")
    s = pc.groupby(["dataset", "unit", "cls", "N"]).iou.agg(["mean", "std", "min", "max"]).groupby(["dataset", "cls", "N"]).mean()
    s.round(4).to_csv(out / "per_class_spread.csv")
    print(s.unstack("N").loc[:, [(a, n) for n in (1, 5, 16) for a in ("mean", "std", "min", "max")]].round(3))
    print("\n## 3. Best / worst draw of every class, chosen on the test set (optimistic bound of choosing among 5 draws)")
    b = pc.groupby(["dataset", "unit", "cls", "N"]).iou.agg(["min", "mean", "max"]).groupby(["dataset", "unit", "N"]).mean()
    print(b.groupby(["dataset", "N"]).mean().round(3))
    print("\n## 4. Reference area vs IoU, within (unit, class): slope = IoU change for 10x area; p from permuting draws")
    corr = area_vs_iou(pc)
    corr.to_csv(out / "area_vs_iou.csv")
    print(corr.round(3))
    print("\n## 5. frame_budget: cost of classes with no reference")
    t = budget_coverage(df)
    t.to_csv(out / "frame_budget_coverage.csv")
    print(t.round(3))


if __name__ == "__main__":
    main()
