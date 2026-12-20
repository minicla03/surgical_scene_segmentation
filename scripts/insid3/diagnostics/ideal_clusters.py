"""INSID3's own selection on ideal clusters: what would it be worth if clusters did not mix classes? (test set)

Complements clustering_ceiling.py (real clusters + ideal selection). Here the selection is INSID3's (references,
prototype, votes, seed, threshold: src/insid3/fast.py); only the clusters of the target frame change:
- "orig":  INSID3's clusters. CHECK: the counts must equal those saved by the run (insid3_bilinear);
- "split": every INSID3 cluster divided by the ground-truth class of its patches. MAIN variant (fixed before the results);
- "gt":    one cluster per ground-truth class. Secondary: pure and not even fragmented.
Cluster prototypes are recomputed with the official function. Class of a patch = the most frequent in it. "ideale" =
mask of the ground-truth patches of the class: the most that "split" and "gt" can reach. Official bilinear upsampling,
no CRF. per_class 5-shot, 5 draws; paper IoU per draw, then mean over the draws. Uses the test ground truth: a
diagnosis, not a method. GPU: the model of the runs (L40S).

    python scripts/insid3/diagnostics/ideal_clusters.py --dataset dsad --split official --out DIR [--frames 10]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.masks import binary_counts  # noqa: E402
from src.insid3.protocols import Cell  # noqa: E402
from src.insid3.replay import (load_target, patch_classes, run_context, run_model, run_references,  # noqa: E402
                               spread_frames)
from src.insid3.results import Run, find_runs, study_datasets, with_cell_columns  # noqa: E402
from src.insid3.tables import paper_iou  # noqa: E402


def with_labels(fast, state, labels: torch.Tensor):
    """The same frame with other clusters: contiguous labels, prototypes recomputed."""
    labels = torch.unique(labels, return_inverse=True)[1].reshape(labels.shape)
    return fast.target_state(state.image, state.orig_size, state.feat, state.feat_deb, labels)


def ideal_table(run: Run, table: pd.DataFrame, counts: pd.DataFrame, leave_out: str | None) -> pd.DataFrame:
    names = run.layout["class_names"]
    saved = with_cell_columns(run.table("paper_counts", ["insid3_bilinear"]))
    saved = saved[(saved.protocol == "per_class") & saved.frame_id.isin(set(table.frame_id)) & ((saved.tp + saved.fn) > 0)]
    both = counts[counts.variant == "orig"].merge(saved, on=["frame_id", "class_id", "draw"], how="outer",
                                                  suffixes=("", "_run"), indicator=True)
    same = (both._merge == "both") & (both.tp == both.tp_run) & (both.fp == both.fp_run) & (both.fn == both.fn_run)
    print(f"\nCHECK, original clusters = saved run: {same.sum()}/{len(both)} identical rows ({same.mean():.2%})")

    def iou(rows: pd.DataFrame):
        return paper_iou(rows, ["draw", "class_id"]).groupby("class_id")

    out = pd.DataFrame({"classe": {c: names[c] for c in sorted(counts.class_id.unique())}})
    out["frame"] = counts[counts.variant == "ideale"].groupby("class_id").size()
    out["insid3_run"] = iou(saved).mean()
    for v in ("orig", "split", "gt", "ideale"):
        out[v] = iou(counts[counts.variant == v]).mean()
    out["sd_orig"], out["sd_split"] = (iou(counts[counts.variant == v]).std() for v in ("orig", "split"))
    means = {"mIoU": out}
    if leave_out:
        means["mIoU_senza_intestino"] = out[out.classe != leave_out]
    means = {k: v.drop(columns=["classe", "frame", "sd_orig", "sd_split"]).mean() for k, v in means.items()}
    for k, v in means.items():
        out.loc[k] = v
        out.loc[k, "classe"] = "media"
    return out


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(study_datasets()))
    ap.add_argument("--split", required=True)
    ap.add_argument("--frames", type=int, default=0, help="frames spread over the videos; 0 = all")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run = find_runs(paths.RUNS, args.dataset, tags=("n5",), splits=[args.split])
    if len(run) != 1:
        raise SystemExit(f"{args.dataset}/{args.split}: no evaluated 5-shot run")
    run = run[0]
    table = spread_frames(run.table("frames"), args.frames)
    context, fast = run_context(run), run_model(run)
    cells = [Cell.parse(c) for c in run.layout["cells"]]
    runner = run_references(run, context, fast, cells)      # the references of every cell: same batches as the run
    cells = [c for c in cells if c.protocol == "per_class"]
    needed = sorted({f for c in cells for refs in runner.queries[c].values() for f in refs})
    print(f"{len(table)} frames, {table.group.nunique()} videos, {len(needed)} references, "
          f"{torch.cuda.get_device_name(0)}, {run.config['insid3']}", flush=True)
    k = len(context.class_names)
    rows, t0 = [], time.time()
    for i, frame in enumerate(table.frame_id):
        target = load_target(context, fast, frame)
        gt, valid, state = target.gt, target.valid, target.state
        classes = patch_classes(gt, valid, k, fast.model.image_size, state.labels.shape[-1])
        states = {"orig": state, "split": with_labels(fast, state, state.labels * (k + 1) + classes),
                  "gt": with_labels(fast, state, classes)}
        nn = {f: fast.nn_index(runner.ref_deb[runner.ref_pos[f]], state) for f in needed}

        def counts_of(small: torch.Tensor, c: int) -> tuple[int, int, int]:
            return binary_counts(fast.finalize(small, state, "bilinear").reshape(target.native).bool(), gt == c, valid)

        present = [c for c in range(1, k) if bool(((gt == c) & valid).any())]
        rows += [(frame, c, -1, "ideale", 0, *counts_of(classes == c, c)) for c in present]
        for cell in cells:
            for c, refs in runner.queries[cell].items():
                if c not in present:
                    continue
                deb = runner.ref_deb[[runner.ref_pos[f] for f in refs]]
                small, idx = [runner.small_mask(f, c) for f in refs], [nn[f] for f in refs]
                for name, st in states.items():
                    rows.append((frame, c, cell.draw, name, st.num_clusters,
                                 *counts_of(fast.predict_small(st, deb, small, idx).mask, c)))
        if i == 0 or (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(table)}  {(time.time() - t0) / (i + 1):.2f} s/frame", flush=True)
    counts = pd.DataFrame(rows, columns="frame_id class_id draw variant clusters tp fp fn".split())
    counts.to_parquet(args.out / "counts.parquet")
    result = ideal_table(run, table, counts, study_datasets([args.dataset])[args.dataset].leave_out)
    result.to_csv(args.out / "ideal_clusters.csv")
    print("clusters per frame:", counts[counts.draw == 0].drop_duplicates(["frame_id", "variant"])
          .groupby("variant").clusters.mean().round(1).to_dict())
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(result.round(3).to_string())


if __name__ == "__main__":
    main()
