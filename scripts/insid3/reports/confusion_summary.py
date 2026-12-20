"""Aggregated confusion matrices, INSID3 vs the supervised baselines, on the same test frames.

INSID3: sum of the ``confusion`` of ``eval/results.json`` over draws and run dirs (folds) of a
(dataset, protocol, N, method); every draw evaluates the same frames, so the row-normalised sum
is the mean over draws weighted by pixels. Baselines: sum over frames and folds / seeds of the
per-image matrices in ``counts.npz`` (``surgical_scene_segmentation/scripts/eval_test_counts.py``).
Both are taken on the benchmark's metric grid with the excluded classes removed; rows = ground
truth, columns = prediction, row-normalised (recall on the diagonal).

  python scripts/insid3/reports/confusion_summary.py --out /work/tesi_cmininno/insid3/confusion/test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.results import find_baselines, find_runs, result_records, study_datasets  # noqa: E402
from src.insid3.tables import class_key  # noqa: E402


def same(values: list, what: str):
    """The one value shared by all; None if there are none."""
    if any(v != values[0] for v in values):
        raise ValueError(f"{what} differ between evaluations")
    return values[0] if values else None


def insid3_confusions(dataset: str, protocol: str, methods: list[str]):
    """{(method, N): (summed k x k matrix, number of draws x folds)} and the (class names, excluded ids) of the runs."""
    out, runs = {}, find_runs(paths.RUNS, dataset)
    classes = same([(r.layout["class_names"], r.layout["excluded_classes"]) for r in runs], f"{dataset}: classes")
    for r in result_records(runs):
        if r.cell.protocol == protocol and r.method in methods:
            total, count = out.get((r.method, r.cell.n), (0, 0))
            out[(r.method, r.cell.n)] = (total + np.asarray(r.data["confusion"], dtype=np.int64), count + 1)
    return out, classes


def baseline_confusions(dataset: str):
    """{model: (summed matrix, number of folds / seeds)} and the (class names, excluded ids) of the baselines."""
    out, classes = {}, []
    for b in find_baselines(paths.BASELINES, dataset):
        with np.load(b.counts) as data:
            total, count = out.get(b.model, (0, 0))
            out[b.model] = (total + data["confusion"].sum(axis=0).astype(np.int64), count + 1)
            classes.append(([str(c) for c in data["class_names"]], b.meta["excluded_classes"]))
    return out, same(classes, f"{dataset}: baseline classes")


def reduce(conf: np.ndarray, keep: list[int], excluded: list[int]) -> np.ndarray:
    """Ground-truth rows of the evaluated classes (excluded ground truth is not evaluated); columns of
    the evaluated classes plus one for the predictions into excluded classes, which the 13-class
    baselines can make and the benchmark counts as errors (INSID3 never queries those classes)."""
    sub = conf[np.ix_(keep, keep)]
    if excluded:
        sub = np.concatenate([sub, conf[np.ix_(keep, list(excluded))].sum(axis=1, keepdims=True)], axis=1)
    return sub


def normalise(sub: np.ndarray) -> np.ndarray:
    sub = sub.astype(np.float64)
    rows = sub.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(rows > 0, sub / rows, np.nan)


def plot(norm: np.ndarray, names: list[str], cols: list[str], title: str, path: Path):
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    k, kc = len(names), len(cols)
    fig, ax = plt.subplots(figsize=(0.62 * kc + 2.6, 0.62 * k + 2.0))
    ax.imshow(np.nan_to_num(norm), cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(kc):
            if not np.isnan(norm[i, j]) and norm[i, j] >= 0.005:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(kc), cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(k), names, fontsize=8)
    ax.set_xlabel("prediction")
    ax.set_ylabel("ground truth")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=list(study_datasets()))
    ap.add_argument("--protocol", default="per_class")
    ap.add_argument("--methods", nargs="+", default=["insid3_crf", "probe"])
    ap.add_argument("--n", type=int, nargs="+", default=[1, 5, 16], help="N values plotted (all are saved)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for dataset in args.datasets:
        ins, classes = insid3_confusions(dataset, args.protocol, args.methods)
        base, base_classes = baseline_confusions(dataset)
        if not ins and not base:
            print(f"{dataset}: nothing evaluated yet")
            continue
        names, excluded = classes or base_classes
        if ins and base:
            same([([class_key(n) for n in c], list(e)) for c, e in (classes, base_classes)],
                 f"{dataset}: classes of INSID3 and of the baselines")
        keep = [c for c in range(len(names)) if c not in excluded]
        kept = [names[c] for c in keep]
        entries = {f"INSID3 {m} N={n}": (conf, cnt) for (m, n), (conf, cnt) in sorted(ins.items())}
        entries.update({f"{model}": v for model, v in base.items()})
        cols = kept + (["(excluded classes)"] if excluded else [])
        arrays, summary[dataset] = {}, {"classes": kept, "columns": cols, "entries": {}}
        for label, (conf, cnt) in entries.items():
            sub = reduce(conf, keep, excluded)
            norm = normalise(sub)
            key = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
            arrays[f"{key}__counts"] = sub
            arrays[f"{key}__norm"] = norm
            summary[dataset]["entries"][label] = {
                "units": cnt, "to_excluded": (float(sub[:, -1].sum() / sub.sum()) if excluded else 0.0), "recall": {kept[i]: (None if np.isnan(norm[i, i]) else float(norm[i, i]))
                                          for i in range(len(keep))}}
            plotted = label in base or any(label == f"INSID3 {m} N={n}" for m in args.methods for n in args.n)
            if plotted:
                plot(norm, kept, cols, f"{dataset} test, {label} (sum of {cnt} evaluations), row-normalised",
                     args.out / f"confusion_{dataset}_{key}.png")
        np.savez_compressed(args.out / f"confusion_{dataset}.npz", **arrays)
        print(f"{dataset}: {len(entries)} matrices ({', '.join(sorted(base)) or 'no baselines'}), "
              f"INSID3 N={sorted({n for _, n in ins})}")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
