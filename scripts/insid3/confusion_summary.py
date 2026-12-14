"""Aggregated confusion matrices, INSID3 vs the supervised baselines, on the same test frames.

INSID3: sum of the ``confusion`` of ``eval/results.json`` over draws and run dirs (folds) of a
(dataset, protocol, N, method); every draw evaluates the same frames, so the row-normalised sum
is the mean over draws weighted by pixels. Baselines: sum over frames and folds / seeds of the
per-image matrices in ``counts.npz`` (``surgical_scene_segmentation/scripts/eval_test_counts.py``).
Both are taken on the benchmark's metric grid with the excluded classes removed; rows = ground
truth, columns = prediction, row-normalised (recall on the diagonal).

  python scripts/insid3/confusion_summary.py --out /work/tesi_cmininno/insid3/confusion/test
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

RUNS = Path("/work/tesi_cmininno/insid3/runs")
BASELINES = Path("/work/tesi_cmininno/insid3/baselines")
# dataset key of the baselines -> glob of the INSID3 run dirs on the test split (n5 runs included)
DATASETS = {
    "cholec_seg8k": "cholec_seg8k_fold*_test*",
    "dsad": "dsad_official_test*",
    "sarrarp50": "sarrarp50_official_test*",
}
CELL = re.compile(r"^(?P<protocol>[a-z_]+)/d(?P<draw>\d+)/n(?P<n>\d+)$")


def insid3_confusions(pattern: str, protocol: str, methods: list[str]):
    """{(method, N): (summed k x k matrix, number of draws x folds)} and the layout's class info."""
    out, info = {}, None
    for results in sorted(glob.glob(str(RUNS / pattern / "*" / "eval" / "results.json"))):
        run = Path(results).parent.parent
        layout = json.loads((run / "layout.json").read_text())
        this = {"class_names": layout["class_names"], "excluded": layout["excluded_classes"]}
        if info is None:
            info = this
        elif info != this:
            raise ValueError(f"class layout of {run} differs from the other runs")
        for cell, by_method in json.loads(Path(results).read_text()).items():
            m = CELL.match(cell)
            if not m or m["protocol"] != protocol:
                continue
            for method in methods:
                if method not in by_method:
                    continue
                conf = np.asarray(by_method[method]["confusion"], dtype=np.int64)
                key = (method, int(m["n"]))
                total, count = out.get(key, (0, 0))
                out[key] = (total + conf, count + 1)
    return out, info


def baseline_confusions(dataset: str):
    out, names = {}, None
    for model_dir in sorted((BASELINES / dataset).glob("*")):
        total, units = None, 0
        for npz in sorted(model_dir.glob("*/counts.npz")):
            with np.load(npz) as data:
                conf = data["confusion"].sum(axis=0).astype(np.int64)
                cn = [str(c) for c in data["class_names"]]
            if names is None:
                names = cn
            elif names != cn:
                raise ValueError(f"class names of {npz} differ")
            total = conf if total is None else total + conf
            units += 1
        if total is not None:
            out[model_dir.name] = (total, units)
    return out, names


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
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--protocol", default="per_class")
    ap.add_argument("--methods", nargs="+", default=["insid3_crf", "probe"])
    ap.add_argument("--n", type=int, nargs="+", default=[1, 5, 16], help="N values plotted (all are saved)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for dataset in args.datasets:
        ins, info = insid3_confusions(DATASETS[dataset], args.protocol, args.methods)
        base, base_names = baseline_confusions(dataset)
        if info is None and not base:
            print(f"{dataset}: nothing evaluated yet")
            continue
        names = info["class_names"] if info else base_names
        excluded = info["excluded"] if info else []
        if base_names is not None and [n.lower().replace(" ", "_").replace("-", "_") for n in base_names] != \
                [n.lower().replace(" ", "_").replace("-", "_") for n in names]:
            raise ValueError(f"{dataset}: class names of INSID3 {names} and baselines {base_names} differ")
        if base:
            base_excl = {tuple(json.loads(p.read_text())["excluded_classes"])
                         for p in (BASELINES / dataset).glob("*/*/meta.json")}
            if base_excl != {tuple(excluded)}:
                raise ValueError(f"{dataset}: excluded classes {excluded} vs baselines {base_excl}")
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
