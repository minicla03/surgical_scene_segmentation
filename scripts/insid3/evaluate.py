"""Evaluate a complete INSID3 run directory and log one W&B run per (cell, method) (design doc 8.5, 8.7, 9).

    python scripts/insid3/evaluate.py RUN_DIR [--no-wandb] [--with-distance] [--device cuda]

Writes under RUN_DIR/eval/:
- ``results.json``: per cell and method, MetricManager metrics (benchmark protocol), paper protocol,
  coverage, diagnostics, conflicts, confusion matrix;
- ``image_counts.parquet``: per-image, per-class TP/FP/FN of the composed maps (bootstrap over videos);
- ``paper_counts.parquet``: per-image TP/FP/FN of the per-class binary predictions (paper protocol);
- ``diagnostics.parquet``, ``conflicts.parquet``, ``frames.parquet`` (frame -> video, clusters).

W&B (project and entity of configs/config.yaml): two runs per cell, ``insid3`` (CRF under
``final/test/*``, bilinear under ``final/test_bilinear/*``) and ``linear_probe``, with deterministic ids
(rerunning continues them; a marker file skips the runs already complete). Each run logs the summary
metrics, the confusion matrix, the fixed qualitative frames, the reference frames of its draw, its raw
tables as an artifact, and uses the manifest artifact.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.insid3.evaluation import (METHOD_LABELS, evaluate_run, qualitative_frames, results_json,  # noqa: E402
                                   summary_payload, wandb_run_id)
from src.insid3.references import frame_identity  # noqa: E402

ENCODER = "dinov3_vitl16"
THUMB_WIDTH = 384


def benchmark(dataset: str):
    from hydra import compose, initialize_config_dir  # noqa: PLC0415
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        return compose(config_name="config", overrides=[f"dataset=baseline/{dataset}", f"training=baseline/{dataset}"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--manifest-dir", type=Path, default=Path("/work/tesi_cmininno/insid3/manifests"))
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--with-distance", action="store_true", help="also HD95/ASSD (slow)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--wandb-mode", default=None, help="override logging.wandb.mode (e.g. offline)")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    if not (run_dir / "DONE").exists():
        raise SystemExit(f"{run_dir}: run not complete (no DONE marker): refusing to evaluate a partial run")
    fingerprint = json.loads((run_dir / "fingerprint.json").read_text())
    layout = json.loads((run_dir / "layout.json").read_text())
    cfg = fingerprint["config"]
    fp = layout["fingerprint_id"]
    name = f"{cfg['dataset']}_{cfg['split']}_{cfg['eval_split']}" + (f"_{cfg['tag']}" if cfg.get("tag") else "")
    manifest_path = args.manifest_dir / f"{cfg['dataset']}_{cfg['split']}.json"
    import hashlib  # noqa: PLC0415
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != fingerprint["manifest_sha256"]:
        raise SystemExit(f"{manifest_path} is not the manifest this run used")
    manifest = json.loads(manifest_path.read_text())

    from hydra.utils import instantiate  # noqa: PLC0415
    from src.datasets.validation import _load_raw_sample  # noqa: PLC0415
    bcfg = benchmark(cfg["dataset"])
    dataset = instantiate(bcfg.data.dataset)
    ids = {frame_identity(cfg["dataset"], s)[0]: i for i, s in enumerate(dataset.samples)}
    groups = {f: frame_identity(cfg["dataset"], dataset.samples[ids[f]])[1] for f in layout["targets"]}

    t0 = time.perf_counter()
    gts = {f: torch.from_numpy(np.asarray(_load_raw_sample(dataset, ids[f])["mask"]).astype(np.int64))
           for f in layout["targets"]}
    print(f"[eval] {len(gts)} ground-truth masks read in {time.perf_counter() - t0:.0f}s", flush=True)

    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    results, tables = evaluate_run(run_dir=run_dir, layout=layout, gts=gts, groups=groups, bcfg=bcfg,
                                   device=args.device, with_distance=args.with_distance,
                                   log=lambda m: print(m, flush=True))
    (out / "results.json").write_text(json.dumps(results_json(results), indent=1))
    for key, df in tables.items():
        df.to_parquet(out / f"{key}.parquet", index=False)
    print(f"[eval] results written to {out}", flush=True)
    _print_headline(results, layout)

    if not args.no_wandb:
        log_wandb(results=results, tables=tables, layout=layout, cfg=cfg, fp=fp, name=name, run_dir=run_dir,
                  bcfg=bcfg, dataset=dataset, ids=ids, groups=groups, gts=gts, manifest=manifest,
                  manifest_path=manifest_path, mode=args.wandb_mode)
    return 0


def _print_headline(results, layout) -> None:
    print("\ncell                         method            dice_classwise  dice_acc  paper_mIoU  queried")
    for r in results:
        print(f"{r.cell:<28} {r.method:<17} {r.metrics.get('dice_classwise', float('nan')):>14.4f} "
              f"{r.metrics.get('dice_acc', float('nan')):>9.4f} {100 * r.paper['miou']:>11.2f} {len(r.queried):>8}")


# ---------------------------------------------------------------------------- W&B
def _thumb(image: np.ndarray, size: tuple[int, int] | None = None, width: int | None = None):
    import cv2  # noqa: PLC0415
    h, w = image.shape[:2]
    if size is None:
        size = (int(round(h * width / w)), width)
    if (h, w) == tuple(size):
        return image
    return cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA)


def _small_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2  # noqa: PLC0415
    return cv2.resize(mask.astype(np.uint8), (size[1], size[0]), interpolation=cv2.INTER_NEAREST)


def log_wandb(*, results, tables, layout, cfg, fp, name, run_dir, bcfg, dataset, ids, groups, gts, manifest,
              manifest_path, mode) -> None:
    import wandb  # noqa: PLC0415
    from src.datasets.validation import _load_raw_sample  # noqa: PLC0415
    from src.insid3.runner import target_file, to_metric_resolution  # noqa: PLC0415
    from src.utils.wandb_logging import confusion_matrix_image  # noqa: PLC0415

    wcfg = bcfg.logging.wandb
    class_names = layout["class_names"]
    labels = {i: n for i, n in enumerate(class_names)}
    metric_size = tuple(layout["metric_size"]) if layout["metric_size"] else None
    markers = run_dir / "eval" / "wandb_done"
    markers.mkdir(exist_ok=True)
    qual = qualitative_frames(layout["targets"], [groups[f] for f in layout["targets"]])
    qual_data = {}
    for f in qual:
        s = _load_raw_sample(dataset, ids[f])
        gt = to_metric_resolution(gts[f], metric_size).numpy()
        with np.load(target_file(run_dir, f)) as d:
            qual_data[f] = (_thumb(np.asarray(s["image"]), size=gt.shape), gt, d["maps"].copy())
    cell_index = {c: i for i, c in enumerate(layout["cells"])}
    method_index = {m: i for i, m in enumerate(layout["methods"])}

    grouped: dict[tuple[str, str], list] = {}
    for r in results:
        grouped.setdefault((r.cell, METHOD_LABELS[r.method]), []).append(r)

    for (cell, method), rs in grouped.items():
        run_id = wandb_run_id(name, cell, method, fp)
        if (markers / run_id).exists():
            continue
        protocol, draw, n = cell.split("/")
        draw, n = int(draw[1:]), int(n[1:])
        run = wandb.init(project=wcfg.project, entity=wcfg.entity, id=run_id, resume="allow",
                         name=f"{method}-{name}-{protocol}-n{n}-d{draw}", job_type=method,
                         group=f"insid3-{cfg['dataset']}-{protocol}", mode=mode or wcfg.mode,
                         tags=["insid3_study", method, cfg["dataset"], protocol, f"n{n}"],
                         config={"dataset": cfg["dataset"], "fold": cfg["split"], "eval_split": cfg["eval_split"],
                                 "protocol": protocol, "method": method, "n_refs": n, "draw": draw,
                                 "seed": manifest["config"]["base_seed"], "encoder": ENCODER,
                                 "manifest_sha256": hashlib_sha(manifest_path), "fingerprint_id": fp,
                                 "run_dir": str(run_dir), "insid3": cfg["insid3"], "probe": cfg["probe"],
                                 "min_area": manifest["config"]["min_area"]})
        art = wandb.Artifact(f"insid3-manifest-{cfg['dataset']}_{cfg['split']}", type="insid3-manifest")
        art.add_file(str(manifest_path))
        if run.settings.mode != "offline":      # W&B refuses use_artifact offline; the sha256 is in the config
            run.use_artifact(art)

        payload = {}
        for r in rs:
            run.summary.update(summary_payload(r, class_names))
            tag = "test_bilinear" if r.method == "insid3_bilinear" else "test"
            payload[f"{tag}/confusion_matrix"] = wandb.Image(confusion_matrix_image(r.confusion, labels))
        run.summary["coverage/classes_queried"] = len(rs[0].queried)
        run.summary["coverage/queried"] = [class_names[c] for c in rs[0].queried]

        # fixed qualitative frames
        cols = ["frame_id", "video"] + [m for m in (r.method for r in rs)]
        table = wandb.Table(columns=cols)
        for f, (img, gt, maps) in qual_data.items():
            row = [f, groups[f]]
            for r in rs:
                pred = maps[cell_index[cell], method_index[r.method]]
                row.append(wandb.Image(img, masks={"prediction": {"mask_data": pred, "class_labels": labels},
                                                   "ground_truth": {"mask_data": gt, "class_labels": labels}}))
            table.add_data(*row)
        payload["qualitative/test_fixed"] = table
        payload["references"] = _reference_table(wandb, manifest, protocol, draw, n, class_names, dataset, ids,
                                                 _load_raw_sample)
        run.log(payload)

        # raw tables of this cell and method family
        methods = [r.method for r in rs]
        raw_dir = run_dir / "eval" / "wandb_raw" / run_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        for key in ("image_counts", "paper_counts", "conflicts"):
            df = tables[key]
            df[(df.cell == cell) & (df.method.isin(methods))].to_parquet(raw_dir / f"{key}.parquet", index=False)
        tables["frames"].to_parquet(raw_dir / "frames.parquet", index=False)
        if method == "insid3":
            df = tables["diagnostics"]
            df[df.cell == cell].to_parquet(raw_dir / "diagnostics.parquet", index=False)
        raw = wandb.Artifact(f"insid3-raw-{run_id}", type="insid3-raw-results")
        raw.add_dir(str(raw_dir))
        run.log_artifact(raw)
        run.finish()
        (markers / run_id).write_text("done")
        print(f"[eval] W&B run {run_id} logged", flush=True)


def hashlib_sha(path: Path) -> str:
    import hashlib  # noqa: PLC0415
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reference_table(wandb, manifest, protocol, draw, n, class_names, dataset, ids, load, per_class_cap: int = 4):
    labels = {i: c for i, c in enumerate(class_names)}
    table = wandb.Table(columns=["class", "frame_id", "group", "video_repeat", "area", "image"])
    cache = {}

    def sample(f):
        if f not in cache:
            s = load(dataset, ids[f])
            img = _thumb(np.asarray(s["image"]), width=THUMB_WIDTH)
            cache[f] = (img, _small_mask(np.asarray(s["mask"]), img.shape[:2]))
        return cache[f]

    if protocol == "per_class":
        for cls, info in manifest["per_class"].items():
            d = info["draws"][draw]
            if n not in d["available_n"]:
                continue
            c = class_names.index(cls)
            for r in d["references"][:min(n, per_class_cap)]:
                img, m = sample(r["frame_id"])
                table.add_data(cls, r["frame_id"], r["group"], r["video_repeat"], r["area"],
                               wandb.Image(img, masks={"reference": {"mask_data": (m == c).astype(np.uint8) * c,
                                                                     "class_labels": labels}}))
    else:
        d = manifest["frame_budget"]["draws"][draw]
        for r in d["references"][:n]:
            img, m = sample(r["frame_id"])
            allowed = [class_names.index(x) for x in r["classes"]]
            shown = np.where(np.isin(m, allowed), m, 0).astype(np.uint8)
            table.add_data(", ".join(sorted(r["classes"])), r["frame_id"], r["group"], r["video_repeat"],
                           float(sum(r["classes"].values())),
                           wandb.Image(img, masks={"reference": {"mask_data": shown, "class_labels": labels}}))
    return table


if __name__ == "__main__":
    sys.exit(main())
