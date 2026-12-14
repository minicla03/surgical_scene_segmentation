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

The trace is a re-implementation of ``FastINSID3.predict_small`` that keeps its intermediates: for every
class it is checked to give the same mask as ``predict_small``, and the composed maps are compared with
the maps stored by the run (equal only on the GPU model of the run: the fingerprint records it).

Frames: from the run's evaluation (``eval/image_counts.parquet``, ``per_class`` d<draw> N=max, INSID3 CRF),
the ``--per-group`` worst, median and best frames by mean per-class IoU; evenly spaced frames when the run
is not evaluated yet. Nothing is written to the run directory.

    python scripts/insid3/pipeline_trace.py --runs dsad_official_val_pilot dsad_official_test \
        --out /work/tesi_cmininno/insid3/pipeline_trace
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RUNS = Path("/work/tesi_cmininno/insid3/runs")
MANIFESTS = Path("/work/tesi_cmininno/insid3/manifests")


def run_dir_of(name: str) -> Path:
    dirs = [p for p in (RUNS / name).iterdir() if (p / "layout.json").exists()]
    if len(dirs) != 1:
        raise ValueError(f"{name}: expected one run directory, found {dirs}")
    return dirs[0]


def select_frames(run_dir: Path, layout: dict, draw: int, n: int, per_group: int) -> dict[str, str]:
    """{frame id: why it was selected}."""
    ids = layout["targets"]
    counts = run_dir / "eval" / "image_counts.parquet"
    if not counts.exists():
        step = max(1, len(ids) // (3 * per_group))
        return {f: "evenly spaced (run not evaluated)" for f in ids[::step][:3 * per_group]}
    c = pd.read_parquet(counts)
    c = c[(c.cell == f"per_class/d{draw}/n{n}") & (c.method == "insid3_crf") & (c.class_id != layout["background"])]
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


@torch.no_grad()
def trace_predict(fast, target, refs_deb, ref_small, nn_idx) -> dict:
    """``FastINSID3.predict_small`` with every intermediate kept (same operations, same order)."""
    import math  # noqa: PLC0415
    s_refs = refs_deb.shape[0]
    _, c, h, w = target.feat_deb.shape
    protos = [refs_deb[s][:, ref_small[s]].mean(dim=1) for s in range(s_refs) if ref_small[s].any()]
    ref_prototype = F.normalize(torch.stack(protos).mean(dim=0), p=2, dim=0).unsqueeze(1)
    sim_fwd = torch.einsum('bchw,cd->bhw', target.feat_deb, ref_prototype).squeeze(0)
    forward_mask = sim_fwd > 0
    fallback = bool(forward_mask.sum() == 0)
    if fallback:
        forward_mask = sim_fwd > float(torch.quantile(sim_fwd, 0.9))
    votes = torch.zeros((h, w), dtype=torch.int32, device=sim_fwd.device)
    ws = refs_deb.shape[-1]
    for m in range(s_refs):
        rows, cols = nn_idx[m] // ws, nn_idx[m] % ws
        votes += ref_small[m][rows, cols].to(torch.int32)
    need = math.ceil(s_refs / 2)
    candidate = forward_mask & (votes >= need)
    out = {"sim_fwd": sim_fwd, "forward_mask": forward_mask, "votes": votes, "votes_needed": need,
           "candidate": candidate, "fallback": fallback, "combined_map": None, "seed_mask": None,
           "mask": candidate, "seed_score": float("nan"), "merged": 0}
    if candidate.sum() == 0:
        return out
    mask, combined, seed_id = fast._seed_and_aggregate(candidate, target, ref_prototype, h, w)
    out["mask"] = mask
    if combined is None:
        return out
    labels = target.labels
    cmap = torch.full((h, w), float("nan"), device=sim_fwd.device)
    cmap[labels >= 0] = combined[labels[labels >= 0]].float()
    out.update(combined_map=cmap, seed_mask=labels == seed_id, seed_score=float(combined[seed_id]),
               merged=int((combined > fast.model.merge_threshold).sum()))
    return out


def trace_run(name: str, args, fast, cache: dict) -> list[dict]:
    from insid3_experiment import benchmark_cfg  # noqa: PLC0415
    from src.datasets.split_config import create_split_kwargs  # noqa: PLC0415
    from src.datasets.validation import get_class_names  # noqa: PLC0415
    from src.insid3.compose import compose_binary_probes, compose_insid3, conflict_stats  # noqa: PLC0415
    from src.insid3.probe import ProbeFit, probe_logits  # noqa: PLC0415
    from src.insid3.references import frame_identity  # noqa: PLC0415
    from src.insid3.runner import METHODS, REFINERS, Cell, Runner, _load_target, target_file, to_metric_resolution  # noqa: PLC0415

    run_dir = run_dir_of(name)
    layout = json.loads((run_dir / "layout.json").read_text())
    fp = json.loads((run_dir / "fingerprint.json").read_text())
    cfg = fp["config"]   # the model was built from this INSID3 configuration (main checks the runs share it)
    manifest_path = MANIFESTS / f"{cfg['dataset']}_{cfg['split']}.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != fp["manifest_sha256"]:
        raise ValueError(f"{name}: {manifest_path} is not the manifest of the run")
    manifest = json.loads(manifest_path.read_text())

    if cfg["dataset"] not in cache:
        bcfg = benchmark_cfg(cfg["dataset"])
        from hydra.utils import instantiate  # noqa: PLC0415
        cache[cfg["dataset"]] = (bcfg, instantiate(bcfg.data.dataset))
    bcfg, dataset = cache[cfg["dataset"]]
    class_names = get_class_names(dataset)
    if class_names != layout["class_names"]:
        raise ValueError(f"{name}: class names differ from the run")
    fold = None if cfg["split"] == "official" else int(str(cfg["split"]).removeprefix("fold"))
    split_kwargs = create_split_kwargs(bcfg.data.split, int(bcfg.experiment.seed), fold_index=fold)
    if json.loads(json.dumps(split_kwargs, default=str)) != fp["split_kwargs"]:
        raise ValueError(f"{name}: split arguments differ from the run")

    n_max = max(args.n)
    frames = select_frames(run_dir, layout, args.draw, n_max, args.per_group)
    id_to_index = {frame_identity(cfg["dataset"], s)[0]: i for i, s in enumerate(dataset.samples)}
    cells = [Cell("per_class", args.draw, n) for n in args.n]
    runner = Runner(fast=fast, dataset=dataset, dataset_name=cfg["dataset"], manifest=manifest, cells=cells,
                    targets=[id_to_index[f] for f in frames], class_names=class_names,
                    excluded=set(layout["excluded_classes"]), background=layout["background"],
                    metric_size=tuple(layout["metric_size"]) if layout["metric_size"] else None,
                    run_dir=args.out / "_unused", fingerprint=fp, probe_cfg=cfg["probe"], log=print)
    runner.encode_references(batch_size=8)
    probes = {}
    for cell in cells:
        for cls in runner.queries[cell]:
            key = f"{cell.key()}/c{cls}"
            state = torch.load(run_dir / "probes" / (key.replace("/", "__") + ".pt"), map_location="cpu",
                               weights_only=True)
            probes[key] = ProbeFit.from_state(state["fit"])
    run_cells = layout["cells"]
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    index = []
    for frame_id, why in frames.items():
        s = _load_target(dataset, id_to_index[frame_id])
        gt = torch.from_numpy(np.asarray(s["mask"]).astype(np.int64)).to(fast.model.device)
        native = tuple(gt.shape[-2:])
        valid = (gt >= 0) & (gt < len(class_names))
        for c in layout["excluded_classes"]:
            valid &= gt != c
        scale = min(1.0, args.max_side / max(native))
        small = (max(1, round(native[0] * scale)), max(1, round(native[1] * scale)))
        image, orig = fast.load_image(Image.fromarray(s["image"]))
        state = fast.prepare_target(image, orig)
        arrays = {"image": shrink(s["image"], small, "bilinear").astype(np.uint8),
                  "gt": shrink(gt, small, "nearest").astype(np.uint8),
                  "pca_feat": pca_rgb(state.feat), "pca_deb": pca_rgb(state.feat_deb),
                  "clusters": state.labels.cpu().numpy().astype(np.int32)}
        meta = {"frame_id": frame_id, "why": why, "native": list(native), "stored": list(small),
                "num_clusters": state.num_clusters, "gpu": gpu, "run_gpu": fp["gpu"], "cells": {}}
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
                t = trace_predict(fast, state, ref_deb, ref_small, nn_idx)
                pred = fast.predict_small(state, ref_deb, ref_small, nn_idx)
                if not torch.equal(pred.mask, t["mask"]):
                    raise RuntimeError(f"{name} {frame_id} {cell.key()} class {cls}: trace differs from predict_small")
                finals = {r: fast.finalize(pred.mask, state, r).reshape(native).bool() for r in REFINERS}
                scores[cls] = pred.pixel_score
                for r in REFINERS:
                    masks[r][cls] = finals[r]
                p = f"{ck}/c{cls}/"
                arrays[p + "sim_fwd"] = t["sim_fwd"].float().cpu().numpy().astype(np.float16)
                arrays[p + "votes"] = t["votes"].cpu().numpy().astype(np.uint8)
                arrays[p + "candidate"] = t["candidate"].cpu().numpy()
                arrays[p + "mask_grid"] = t["mask"].cpu().numpy()
                if t["combined_map"] is not None:
                    arrays[p + "combined"] = t["combined_map"].cpu().numpy().astype(np.float16)
                    arrays[p + "seed"] = t["seed_mask"].cpu().numpy()
                for r in REFINERS:
                    arrays[p + f"final_{r}"] = shrink(finals[r], small, "nearest").astype(bool)
                gtc = (gt == cls) & valid
                inter = lambda m: int((m & gtc).sum())  # noqa: E731
                cmeta["classes"][str(cls)] = {
                    "name": class_names[cls], "refs": list(refs), "candidates": int(t["candidate"].sum()),
                    "fallback": t["fallback"], "seed_score": t["seed_score"], "merged": t["merged"],
                    "votes_needed": t["votes_needed"], "gt_pixels": int(gtc.sum()),
                    **{f"iou_{r}": (inter(finals[r]) / max(1, int((finals[r] & valid).sum() + gtc.sum()) - inter(finals[r])))
                       for r in REFINERS},
                    "present": bool(gtc.any())}
                if cell.n == 1:   # the single reference, for the walkthrough figure
                    r0 = _load_target(dataset, id_to_index[refs[0]])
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
                cmap = compose_insid3(masks[r], scores, layout["background"])
                arrays[f"{ck}/composed_{r}"] = shrink(cmap, small, "nearest").astype(np.uint8)
                cmeta[f"conflicts_{r}"] = list(conflict_stats(masks[r], cmap, gt, valid))
                if stored is not None:
                    ci, mi = run_cells.index(cell.key()), METHODS.index(f"insid3_{r}")
                    mine = to_metric_resolution(cmap, runner.metric_size).cpu().numpy()
                    equal[f"insid3_{r}"] = float((mine == stored[ci, mi]).mean())
            probs = {cls: torch.sigmoid(probe_logits(probes[f"{cell.key()}/c{cls}"], state.feat, native)[0])
                     for cls in queries}
            pmap = compose_binary_probes(probs, layout["background"])
            arrays[f"{ck}/probe_composed"] = shrink(pmap, small, "nearest").astype(np.uint8)
            for cls, pr in probs.items():
                arrays[f"{ck}/c{cls}/probe_prob"] = shrink(pr, small, "bilinear").astype(np.float16)
            if stored is not None:
                ci = run_cells.index(cell.key())
                mine = to_metric_resolution(pmap, runner.metric_size).cpu().numpy()
                equal["probe"] = float((mine == stored[ci, METHODS.index("probe")]).mean())
            cmeta["agreement_with_run"] = equal
            meta["cells"][ck] = cmeta
        fname = frame_id.replace("/", "__") + ".npz"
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
    ap.add_argument("--model-size", default="large")
    args = ap.parse_args()
    from src.insid3 import fast as fast_mod  # noqa: PLC0415
    configs = {json.dumps(json.loads((run_dir_of(n) / "fingerprint.json").read_text())["config"]["insid3"],
                          sort_keys=True) for n in args.runs}
    if len(configs) != 1:
        raise ValueError(f"the runs use different INSID3 configurations: {configs}")
    i3 = json.loads(configs.pop())
    torch.manual_seed(0)
    model = fast_mod.build_official_model(model_size=i3["model_size"], image_size=int(i3["image_size"]),
                                          svd_components=int(i3["svd_components"]), tau=float(i3["tau"]),
                                          merge_threshold=float(i3["merge_threshold"]), mask_refiner="crf",
                                          crf_size=int(i3["crf_size"]))
    fast = fast_mod.FastINSID3(model)
    args.out.mkdir(parents=True, exist_ok=True)
    cache = {}
    for name in args.runs:
        trace_run(name, args, fast, cache)


if __name__ == "__main__":
    main()
