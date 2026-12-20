"""Stage-by-stage trace of INSID3 on a few frames of finished runs (input of
``notebooks/insid3_pipeline_analysis.ipynb``).

For every selected target frame of a run directory, and for the ``per_class`` cells of one draw at the
requested N, it recomputes the pipeline with the run's own configuration, references and fitted probes,
and saves every intermediate stage:

- DINOv3 features before and after debiasing (3-component PCA, feature grid), the agglomerative
  clustering of the target;
- per queried class: the reference prototype similarity (forward map) and its positive mask, the
  backward nearest-neighbour votes, the candidate patches, the per-cluster ``combined`` score, the seed
  cluster, the merged mask on the feature grid, the final mask with bilinear upsampling and with CRF;
- the multi-class composition (claims per pixel, composed map, conflicts) and the linear probe
  (probabilities and composed map).

The intermediates are those of ``FastINSID3.predict_small`` itself (``trace`` argument). The composed maps are
compared with the maps stored by the run (equal only on the GPU model of the run: the fingerprint records it).

Frames: from the run's evaluation (``eval/image_counts.parquet``, ``per_class`` d<draw> N=max, INSID3 CRF),
the ``--per-group`` worst, median and best frames by mean per-class IoU; evenly spaced frames when the run
is not evaluated yet. Nothing is written to the run directory.

    python scripts/insid3/pipeline_trace.py --runs dsad_official_val_pilot dsad_official_test \
        --out /work/tesi_cmininno/insid3/pipeline_trace
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.insid3 import paths  # noqa: E402
from src.insid3.compose import compose_insid3, conflict_stats  # noqa: E402
from src.insid3.context import BenchmarkContext  # noqa: E402
from src.insid3.fast import FastINSID3  # noqa: E402
from src.insid3.masks import to_metric_resolution  # noqa: E402
from src.insid3.probe import ProbeFit  # noqa: E402
from src.insid3.protocols import METHODS, PROBE, REFINERS, Cell, protocol  # noqa: E402
from src.insid3.replay import fingerprint_of, load_target, run_context, run_model, run_references  # noqa: E402
from src.insid3.results import Run, only_run_directory, run_at  # noqa: E402
from src.insid3.run_identity import flat_name, gpu_name, probe_file, target_file  # noqa: E402


def select_frames(run_dir: Path, layout: dict, draw: int, n: int, per_group: int) -> dict[str, str]:
    """{frame id: why it was selected}."""
    ids = layout["targets"]
    counts = run_dir / "eval" / "image_counts.parquet"
    if not counts.exists():
        step = max(1, len(ids) // (3 * per_group))
        return {f: "evenly spaced (run not evaluated)" for f in ids[::step][:3 * per_group]}
    c = pd.read_parquet(counts)
    c = c[(c.cell == Cell("per_class", draw, n).key()) & (c.method == "insid3_crf") & (c.class_id != layout["background"])]
    c = c.assign(iou=c.tp / (c.tp + c.fp + c.fn))
    per_frame = c.groupby("frame_id").iou.mean().sort_values()
    per_frame = per_frame[per_frame.index.isin(ids)]
    k = len(per_frame)
    mid = k // 2 - per_group // 2
    out = {}
    for f in per_frame.index[:per_group]:
        out[f] = f"worst (mean class IoU {per_frame[f]:.2f})"
    for f in per_frame.index[mid:mid + per_group]:
        out.setdefault(f, f"median (mean class IoU {per_frame[f]:.2f})")
    for f in per_frame.index[-per_group:]:
        out.setdefault(f, f"best (mean class IoU {per_frame[f]:.2f})")
    return out


def pca_rgb(feat: torch.Tensor) -> np.ndarray:
    """(1, C, h, w) -> (h, w, 3) uint8: first three principal components, each scaled to [0, 255]."""
    _, c, h, w = feat.shape
    x = feat[0].reshape(c, -1).T.float()
    x = x - x.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=3, center=False, niter=4)
    y = x @ v[:, :3]
    lo, hi = torch.quantile(y, 0.01, dim=0), torch.quantile(y, 0.99, dim=0)
    y = ((y - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    return (y.reshape(h, w, 3) * 255).byte().cpu().numpy()


def shrink(x: torch.Tensor | np.ndarray, size: tuple[int, int], mode: str) -> np.ndarray:
    t = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x)
    t = t.float()
    if t.ndim == 2:
        t = t[None, None]
    elif t.ndim == 3:   # (H, W, 3)
        t = t.permute(2, 0, 1)[None]
    kw = {"align_corners": False} if mode == "bilinear" else {}
    out = F.interpolate(t.cpu(), size=size, mode=mode, **kw)[0]
    return (out[0] if out.shape[0] == 1 else out.permute(1, 2, 0)).numpy()


def trace_run(run: Run, args, fast: FastINSID3, datasets: dict[str, BenchmarkContext]) -> list[dict]:
    name, run_dir, layout, cfg = run.path.parent.name, run.path, run.layout, run.config
    run_gpu = fingerprint_of(run)["gpu"]
    context = datasets[cfg["dataset"]] = run_context(run, datasets.get(cfg["dataset"]))
    class_names = context.class_names
    frames = select_frames(run_dir, layout, args.draw, max(args.n), args.per_group)
    per_class = protocol("per_class")
    cells = [Cell("per_class", args.draw, n) for n in args.n]
    runner = run_references(run, context, fast, cells, list(frames))
    probes = {}
    for key in runner.probe_jobs():
        state = torch.load(probe_file(run_dir, key), map_location="cpu", weights_only=True)
        probes[key] = ProbeFit.from_state(state["fit"])
    run_cells = layout["cells"]
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu = gpu_name()
    index = []
    for frame_id, why in frames.items():
        target = load_target(context, fast, frame_id)
        s, gt, valid, state, native = target.sample, target.gt, target.valid, target.state, target.native
        scale = min(1.0, args.max_side / max(native))
        small = (max(1, round(native[0] * scale)), max(1, round(native[1] * scale)))
        arrays = {"image": shrink(s["image"], small, "bilinear").astype(np.uint8),
                  "gt": shrink(gt, small, "nearest").astype(np.uint8),
                  "pca_feat": pca_rgb(state.feat), "pca_deb": pca_rgb(state.feat_deb),
                  "clusters": state.labels.cpu().numpy().astype(np.int32)}
        meta = {"frame_id": frame_id, "why": why, "native": list(native), "stored": list(small),
                "num_clusters": state.num_clusters, "gpu": gpu, "run_gpu": run_gpu, "cells": {}}
        stored = None
        tf = target_file(run_dir, frame_id)
        if tf.exists():
            with np.load(tf) as z:
                stored = z["maps"]
        for cell in cells:
            ck = f"n{cell.n}"
            queries = runner.queries[cell]
            nn = {f: fast.nn_index(runner.ref_deb[runner.ref_pos[f]], state) for refs in queries.values() for f in refs}
            masks = {r: {} for r in REFINERS}
            scores, cmeta = {}, {"classes": {}}
            for cls, refs in queries.items():
                ref_deb = runner.ref_deb[[runner.ref_pos[f] for f in refs]]
                ref_small = [runner.small_mask(f, cls) for f in refs]
                nn_idx = [nn[f] for f in refs]
                t: dict = {}
                pred = fast.predict_small(state, ref_deb, ref_small, nn_idx, trace=t)
                finals = {r: fast.finalize(pred.mask, state, r).reshape(native).bool() for r in REFINERS}
                scores[cls] = pred.pixel_score
                for r in REFINERS:
                    masks[r][cls] = finals[r]
                p = f"{ck}/c{cls}/"
                arrays[p + "sim_fwd"] = t["sim_fwd"].float().cpu().numpy().astype(np.float16)
                arrays[p + "votes"] = t["votes"].cpu().numpy().astype(np.uint8)
                arrays[p + "candidate"] = t["candidate"].cpu().numpy()
                arrays[p + "mask_grid"] = t["mask"].cpu().numpy()
                if t["combined"] is not None:
                    labels = state.labels
                    cmap = torch.full(labels.shape, float("nan"), device=labels.device)
                    cmap[labels >= 0] = t["combined"][labels[labels >= 0]].float()
                    arrays[p + "combined"] = cmap.cpu().numpy().astype(np.float16)
                    arrays[p + "seed"] = (labels == t["seed_id"]).cpu().numpy()
                for r in REFINERS:
                    arrays[p + f"final_{r}"] = shrink(finals[r], small, "nearest").astype(bool)
                gtc = (gt == cls) & valid
                inter = lambda m: int((m & gtc).sum())  # noqa: E731
                cmeta["classes"][str(cls)] = {
                    "name": class_names[cls], "refs": list(refs), "candidates": pred.candidates,
                    "fallback": pred.forward_fallback, "seed_score": pred.seed_score, "merged": pred.merged_clusters,
                    "votes_needed": t["votes_needed"], "gt_pixels": int(gtc.sum()),
                    **{f"iou_{r}": (inter(finals[r]) / max(1, int((finals[r] & valid).sum() + gtc.sum()) - inter(finals[r])))
                       for r in REFINERS},
                    "present": bool(gtc.any())}
                if cell.n == 1:   # the single reference, for the walkthrough figure
                    r0 = context.sample(refs[0])
                    rs = min(1.0, args.max_side / max(np.asarray(r0["mask"]).shape))
                    rsize = tuple(max(1, round(v * rs)) for v in np.asarray(r0["mask"]).shape)
                    arrays[p + "ref_image"] = shrink(r0["image"], rsize, "bilinear").astype(np.uint8)
                    arrays[p + "ref_mask"] = shrink(np.asarray(r0["mask"]) == cls, rsize, "nearest").astype(bool)
            # composition
            claims_count = torch.zeros(native, dtype=torch.int32, device=gt.device)
            for m in masks["crf"].values():
                claims_count += m
            arrays[f"{ck}/claims"] = shrink(claims_count, small, "nearest").astype(np.uint8)
            equal = {}
            for r in REFINERS:
                cmap = compose_insid3(masks[r], scores, context.background)
                arrays[f"{ck}/composed_{r}"] = shrink(cmap, small, "nearest").astype(np.uint8)
                cmeta[f"conflicts_{r}"] = list(conflict_stats(masks[r], cmap, gt, valid))
                if stored is not None:
                    ci, mi = run_cells.index(cell.key()), METHODS.index(f"insid3_{r}")
                    mine = to_metric_resolution(cmap, runner.metric_size).cpu().numpy()
                    equal[f"insid3_{r}"] = float((mine == stored[ci, mi]).mean())
            fits = per_class.cell_probes(probes, cell, queries)
            probs = per_class.probe_scores(fits, state.feat, native)
            pmap = per_class.probe_compose(fits, probs, context.background, native, gt.device)
            arrays[f"{ck}/probe_composed"] = shrink(pmap, small, "nearest").astype(np.uint8)
            for cls, pr in probs.items():
                arrays[f"{ck}/c{cls}/probe_prob"] = shrink(pr, small, "bilinear").astype(np.float16)
            if stored is not None:
                ci = run_cells.index(cell.key())
                mine = to_metric_resolution(pmap, runner.metric_size).cpu().numpy()
                equal["probe"] = float((mine == stored[ci, METHODS.index(PROBE)]).mean())
            cmeta["agreement_with_run"] = equal
            meta["cells"][ck] = cmeta
        fname = flat_name(frame_id) + ".npz"
        np.savez_compressed(out_dir / fname, **arrays)
        meta["file"] = fname
        index.append(meta)
        print(f"[trace] {name} {frame_id} ({why}): agreement {[m['agreement_with_run'] for m in meta['cells'].values()]}",
              flush=True)
    info = {"run": name, "run_dir": str(run_dir), "dataset": cfg["dataset"], "split": cfg["split"],
            "eval_split": cfg["eval_split"], "class_names": class_names, "background": layout["background"],
            "excluded": layout["excluded_classes"], "draw": args.draw, "n": args.n, "frames": index}
    (out_dir / "index.json").write_text(json.dumps(info, indent=1))
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run names under the runs root")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--per-group", type=int, default=2, help="worst / median / best frames per run")
    ap.add_argument("--max-side", type=int, default=640, help="longest side of the stored native-size arrays")
    args = ap.parse_args()
    runs = [run_at(only_run_directory(paths.RUNS / n)) for n in args.runs]
    if any(r.config["insid3"] != runs[0].config["insid3"] or r.encoder != runs[0].encoder for r in runs):
        raise ValueError("the runs use different INSID3 configurations")
    fast = run_model(runs[0])
    args.out.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, BenchmarkContext] = {}
    for run in runs:
        trace_run(run, args, fast, datasets)


if __name__ == "__main__":
    main()
