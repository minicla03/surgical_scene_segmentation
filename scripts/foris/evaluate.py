"""FoRIS against INSID3 on a test set, same references and frames.   python scripts/foris/evaluate.py --dataset dsad

Reads the per-class binary counts (TP / FP / FN at native resolution) saved by the runs. Three measures, all 0-1:

- ``paper``: metric of the papers. Per class, TP / (TP + FP + FN) summed over the frames that contain the class; mean
  over all the test classes (a class without references counts 0), over the lists and, for CholecSeg8k, the 4 folds;
- ``all frames``: the same sum over every test frame, so what is predicted where the class is absent counts as error;
- absent classes: over the (frame, class) pairs where the class is absent and is queried, how often something is
  predicted (``false alarms``) and on which part of the image (``false area``).

FoRIS always predicts something (its response is min-max normalised in each image), and ``paper`` cannot see it: the
other measures say what that costs. They are a complement, the comparison is on ``paper`` with CRF.
-> REPORTS/foris/risultati_foris_<dataset>.md, foris_<dataset>.csv, and one W&B run per dataset (group ``foris``) that holds only
this evaluation.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.foris.manifests import INCISE, RANDOM, strategy_of  # noqa: E402
from src.insid3 import paths  # noqa: E402
from src.insid3.context import BenchmarkContext, benchmark_cfg  # noqa: E402
from src.insid3.protocols import REFINERS, Cell  # noqa: E402
from src.insid3.results import StudyDataset, study_datasets  # noqa: E402
from src.insid3.run_identity import target_file  # noqa: E402

NS = (1, 5, 16)
SHORT = {"cholec_seg8k": "cholec", "dsad": "dsad", "sarrarp50": "sar"}         # file names
PROTOCOL = "frame_budget"
ROWS = {RANDOM: "random, N frames in all", INCISE: "INCISE, N frames per test video"}
METHODS = {"insid3": "INSID3", "foris": "FoRIS"}
Counts = dict[tuple, dict[str, np.ndarray]]       # {(strategy, list, N): {frame: (refiners, classes, 3)}}


def finished(folder: Path) -> Path:
    runs = [p.parent for p in folder.glob("*/DONE")]
    if len(runs) != 1:
        raise SystemExit(f"{folder}: {len(runs)} finished runs")
    return runs[0]


def read(run: Path, method: str, key_of) -> tuple[Counts, dict]:
    layout = json.loads((run / "layout.json").read_text())
    kept = [(i, k) for i, c in enumerate(layout["cells"]) if (k := key_of(Cell.parse(c), layout)) is not None]
    mi = [layout["methods"].index(f"{method}_{r}") for r in REFINERS]

    def one(frame):
        with np.load(target_file(run, frame)) as z:
            return z["binary"][:, mi]
    with ThreadPoolExecutor(16) as pool:
        arrays = list(pool.map(one, layout["targets"]))
    return {k: {f: a[i] for f, a in zip(layout["targets"], arrays)} for i, k in kept}, layout


def merge(parts) -> tuple[Counts, list[str]]:
    data: Counts = defaultdict(dict)
    names = None
    for counts, layout in parts:
        assert names in (None, layout["class_names"])
        names = layout["class_names"]
        for k, v in counts.items():
            assert not set(data[k]) & set(v), f"{k} twice"
            data[k].update(v)
    return data, names


def load(method: str, dataset: str, fold: str) -> tuple[Counts, list[str]]:
    videos = f"{dataset}_{fold}_test_*"
    if method == "foris":
        def key(c, layout):
            return (*strategy_of(c, layout["selection"]), c.n)
        return merge(read(finished(p), method, key) for p in sorted(paths.FORIS_RUNS.glob(videos)))

    def random(ns):
        return lambda c, _: (RANDOM, c.draw, c.n) if c.protocol == PROTOCOL and c.n in ns else None
    parts = [read(finished(paths.RUNS / f"{dataset}_{fold}_test{tag}"), method, random(ns))
             for tag, ns in (("", (1, 16)), ("_n5", (5,)))]
    for p in sorted((paths.INCISE_MANIFESTS.parent / "runs").glob(videos)):       # INCISE is draw 0 of these runs
        parts.append(read(finished(p), method,
                          lambda c, _: (INCISE, 0, c.n) if c.draw == 0 and c.n in NS else None))
    return merge(parts)


def ground_truth(data: Counts, frames: list[str]) -> np.ndarray:
    """(frames, classes) pixels of each class, from any query of it; -1 if never queried."""
    out = None
    for v in data.values():
        b = np.stack([v[f][0] for f in frames])
        area = np.where(b[..., 0] >= 0, b[..., 0] + b[..., 2], -1)
        out = area if out is None else np.maximum(out, area)
    return out


def measures(b: np.ndarray, area: np.ndarray, pixels: int) -> dict[str, float]:
    """One class, one list. ``b`` (frames, 3), -1 where not queried; ``area`` (frames,) pixels of the class."""
    asked, here = b[:, 0] >= 0, area > 0
    tp, fp, _ = np.where(asked[:, None], b, 0).T
    absent = asked & ~here
    return {"paper": tp[here].sum() / (fp[here].sum() + area[here].sum()), "all": tp.sum() / (fp.sum() + area.sum()),
            "absent": int(absent.sum()), "alarms": int((fp[absent] > 0).sum()), "false_area": fp[absent].sum() / pixels}


def frame_pixels(context: BenchmarkContext, frames: list[str]) -> int:
    """Pixels of a native frame, read on one frame per video: it must be the same."""
    first = {context.group(f): f for f in reversed(frames)}
    sizes = {np.asarray(context.sample(f)["mask"]).shape for f in first.values()}
    if len(sizes) != 1:
        raise ValueError(f"frames of different sizes: {sizes}")
    return int(np.prod(sizes.pop()))


def table(methods: list[str], dataset: str, folds) -> pd.DataFrame:
    rows, context = [], BenchmarkContext.load(dataset)
    for fold in folds:
        reference = None
        for method in methods:
            data, names = load(method, dataset, fold)
            frames = sorted(next(iter(data.values())))
            assert len(data) == (5 + 1) * len(NS) and all(sorted(v) == frames for v in data.values()), (method, fold)
            area, pixels = ground_truth(data, frames), frame_pixels(context, frames)
            if reference is not None:                          # same frames and same ground truth for the two methods
                assert reference[0] == frames and (reference[1] == area).all(), fold
            reference = frames, area
            for (strategy, rep, n), v in data.items():
                b = np.stack([v[f] for f in frames])
                for c in np.flatnonzero((area > 0).any(0)):
                    for ri, r in enumerate(REFINERS):
                        rows.append(dict(method=method, refiner=r, strategy=strategy, rep=rep, n=n,
                                         fold=fold, cls=names[c], **measures(b[:, ri, c], area[:, c], pixels)))
            print(f"{fold} {method}: {len(frames)} frames", flush=True)
    return pd.DataFrame(rows)


def report(t: pd.DataFrame, methods: list[str], dataset: StudyDataset) -> str:
    keys = ["refiner", "strategy", "n", "method"]

    def block(title, value, refiner="crf"):
        out = [f"## {title}", "", "| References | Method | " + " | ".join(f"N={n}" for n in NS) + " |", "|---" * (len(NS) + 2) + "|"]
        for s, label in ROWS.items():
            for m in methods:
                out.append(f"| {label} | {METHODS[m]} | " + " | ".join(value(refiner, s, n, m) for n in NS) + " |")
        return out + [""]
    by_list = t.groupby(keys + ["fold", "rep"])[["paper", "all"]].mean()        # mean over the classes

    def miou(column):
        def value(*k):
            x = by_list.loc[k, column].unstack("rep")
            sd = f" ± {x.mean(0).std(ddof=1):.3f}" if x.shape[1] > 1 else ""
            return f"{x.mean(1).mean():.3f}{sd}"
        return value
    sums = t.groupby(keys)[["absent", "alarms", "false_area"]].sum()

    def ratio(column):
        return lambda *k: f"{sums.loc[k, column] / sums.loc[k, 'absent']:.3f}"
    folds = dataset.splits
    where = f"test, {len(folds)} folds" if len(folds) > 1 else "test"
    out = [f"# FoRIS and INSID3 on {dataset.title} ({where}, DINOv3-L)", "",
           "Same reference lists and same frames; official parameters of both. 0-1, ± = SD over the 5 random lists. INCISE uses "
           "N frames for every test video, random N in all: compare the two methods on the same row, not the rows.", ""]
    out += block("mIoU, metric of the papers (CRF): main comparison", miou("paper"))
    out += block("mIoU, metric of the papers (no CRF)", miou("paper"), "bilinear")
    out += ["The metric of the papers only looks at the frames that contain the class. The next tables look at the others.", ""]
    out += block("mIoU over all the frames (CRF)", miou("all"))
    out += block("Absent classes: how often something is predicted (CRF)", ratio("alarms"))
    out += block("Absent classes: part of the image predicted by mistake (CRF)", ratio("false_area"))
    crf = t[t.refiner == "crf"]
    if len(methods) == 2 and len(folds) > 1:
        out += ["## FoRIS - INSID3 in each fold (metric of the papers, CRF)", "",
                "| References | N | " + " | ".join(folds) + " |", "|---" * (len(folds) + 2) + "|"]
        d = crf.groupby(["strategy", "n", "fold", "method"]).paper.mean().unstack("method")
        d = (d.foris - d.insid3).unstack("fold")
        out += [f"| {ROWS[s]} | {n} | " + " | ".join(f"{v:+.3f}" for v in d.loc[s, n]) + " |" for s in ROWS for n in NS]
        out.append("")
    c = crf.groupby(["strategy", "n", "method", "cls", "fold"]).paper.mean().groupby(level=[0, 1, 2, 3]).mean().unstack("cls")
    out += ["## IoU per class (metric of the papers, CRF)", "", "| References | N | Method | " + " | ".join(c.columns) + " |",
            "|---" * (len(c.columns) + 3) + "|"]
    out += [f"| {ROWS[s]} | {n} | {METHODS[m]} | " + " | ".join(f"{v:.2f}" for v in c.loc[s, n, m]) + " |"
            for s in ROWS for n in NS for m in methods]
    return "\n".join(out) + "\n"


def log_wandb(t: pd.DataFrame, text: str, dataset: StudyDataset) -> None:
    """One run per dataset, continued if the evaluation is repeated. Summary: ``<measure>/<refiner>/<strategy>/N<n>/<method>``."""
    from src.utils.wandb_logging import WandbLogger  # noqa: PLC0415
    import wandb  # noqa: PLC0415
    cfg = benchmark_cfg().logging.wandb
    runs = sorted(p.parent for p in paths.FORIS_RUNS.glob(f"{dataset.name}_*/*/DONE"))
    name = f"foris-eval-{SHORT[dataset.name]}-test"
    logger = WandbLogger(project=cfg.project, entity=cfg.entity, name=name, run_id=name, resume="allow", group="foris",
                         job_type="foris_evaluation", tags=["foris", "insid3", dataset.name, "test"],
                         config={"dataset": dataset.name, "splits": dataset.splits, "n_list": list(NS), "protocol": PROTOCOL,
                                 "encoder": "dinov3_l", "foris_runs": [str(r) for r in runs],
                                 "foris_commit": json.loads((runs[0] / "fingerprint.json").read_text())["foris_commit"]})
    if not logger.is_active:
        raise SystemExit("W&B run not started")
    keys = ["refiner", "strategy", "n", "method"]
    miou = t.groupby(keys + ["fold", "rep"])[["paper", "all"]].mean().groupby(keys + ["fold"]).mean().groupby(keys).mean()
    sums = t.groupby(keys)[["absent", "alarms", "false_area"]].sum()
    summary = {}
    for (r, s, n, m), row in miou.join(sums).iterrows():
        end = f"{r}/{s}/N{n}/{m}"
        summary |= {f"miou_paper/{end}": row.paper, f"miou_all_frames/{end}": row["all"],
                    f"absent_false_alarms/{end}": row.alarms / row.absent, f"absent_false_area/{end}": row.false_area / row.absent}
    wandb.run.summary.update({k: float(v) for k, v in summary.items()})
    by_class = t.groupby(keys + ["fold", "cls"])[["paper", "all", "absent", "alarms", "false_area"]].mean().reset_index()
    wandb.log({"iou_per_class": wandb.Table(dataframe=by_class), "report": wandb.Html(f"<pre>{text}</pre>")})
    print(f"[wandb] {wandb.run.url}: {len(summary)} values", flush=True)
    logger.finish()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cholec_seg8k", choices=list(SHORT))
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--out", type=Path, default=paths.REPORTS / "foris")
    args = ap.parse_args()
    dataset = study_datasets([args.dataset])[args.dataset]
    if args.folds:
        dataset = dataclasses.replace(dataset, splits=args.folds)
    t = table(args.methods, dataset.name, dataset.splits)
    text = report(t, args.methods, dataset)
    args.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out / f"foris_{SHORT[dataset.name]}.csv", index=False)
    (args.out / f"risultati_foris_{SHORT[dataset.name]}.md").write_text(text)
    print(text)
    if not args.no_wandb and args.methods == list(METHODS) and not args.folds:         # only the complete comparison
        log_wandb(t, text, dataset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
