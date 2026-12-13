"""Evaluate a complete INSID3 run directory and log one W&B run per protocol (design doc 8.5, 8.7, 9).

    python scripts/insid3/evaluate.py RUN_DIR [--no-wandb] [--with-distance] [--device cuda]

Writes under RUN_DIR/eval/:
- ``results.json``: per cell and method, MetricManager metrics (benchmark protocol), paper protocol,
  coverage, diagnostics, conflicts, confusion matrix;
- ``image_counts.parquet``: per-image, per-class TP/FP/FN of the composed maps (bootstrap over videos);
- ``paper_counts.parquet``: per-image TP/FP/FN of the per-class binary predictions (paper protocol);
- ``diagnostics.parquet``, ``conflicts.parquet``, ``frames.parquet`` (frame -> video, clusters).

W&B (project and entity of configs/config.yaml): ONE run per protocol of the run directory
(``insid3-<test|val>-<dataset>_<fold>_<split>[_<tag>]-<protocol>``, group ``insid3-<dataset>-<test|val>``,
job type ``insid3_<test|val>``) holding INSID3 (CRF, bilinear) and the linear probe for every (N, draw):
tables ``results`` / ``results_by_n``, summary ``<method>/n<N>/{d<draw>,mean,std}/<metric>``, metric vs N
curves, confusion matrices per (method, N), qualitative and reference frames, raw tables, the manifest
artifact (see ``log_wandb_aggregated``). Deterministic ids: rerunning continues them, and a marker file
under eval/wandb_done skips the runs already complete. ``--wandb-only`` logs an evaluation already on disk
without recomputing it.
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

from src.insid3.evaluation import CellResult, evaluate_run, qualitative_frames, results_json  # noqa: E402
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
    ap.add_argument("--wandb-only", action="store_true",
                    help="skip the evaluation: log to W&B the results already under RUN_DIR/eval")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    if not (run_dir / "DONE").exists():
        raise SystemExit(f"{run_dir}: run not complete (no DONE marker): refusing to evaluate a partial run")
    fingerprint = json.loads((run_dir / "fingerprint.json").read_text())
    layout = json.loads((run_dir / "layout.json").read_text())
    cfg = fingerprint["config"]
    fp = layout["fingerprint_id"]
    name = (f"{cfg['dataset']}_{cfg['split']}_{cfg['eval_split']}" + (f"_{cfg['encoder']}" if cfg.get("encoder") else "")
            + (f"_{cfg['tag']}" if cfg.get("tag") else ""))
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

    def read_gts(frames):
        return {f: torch.from_numpy(np.asarray(_load_raw_sample(dataset, ids[f])["mask"]).astype(np.int64))
                for f in frames}

    out = run_dir / "eval"
    if args.wandb_only:
        if args.no_wandb:
            raise SystemExit("--wandb-only and --no-wandb exclude each other")
        results, tables = load_results(out, layout)
        # only the fixed qualitative frames need their ground truth for the W&B logging
        gts = read_gts(qualitative_frames(layout["targets"], [groups[f] for f in layout["targets"]]))
        print(f"[eval] results read from {out}", flush=True)
    else:
        t0 = time.perf_counter()
        gts = read_gts(layout["targets"])
        print(f"[eval] {len(gts)} ground-truth masks read in {time.perf_counter() - t0:.0f}s", flush=True)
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
        # one run per protocol holding every (method, N, draw)
        log_wandb_aggregated(results=results, tables=tables, layout=layout, cfg=cfg, fp=fp, name=name,
                             run_dir=run_dir, bcfg=bcfg, dataset=dataset, ids=ids, groups=groups, gts=gts,
                             manifest=manifest, manifest_path=manifest_path, mode=args.wandb_mode)
    return 0


def load_results(out: Path, layout: dict):
    """Results and raw tables of an evaluation already on disk (``results.json`` and the parquet files)."""
    import pandas as pd  # noqa: PLC0415
    if not (out / "results.json").exists():
        raise SystemExit(f"{out}/results.json missing: evaluate the run first")
    data = json.loads((out / "results.json").read_text())
    results = []
    for cell in layout["cells"]:
        for method in layout["methods"]:
            d = data[cell][method]
            results.append(CellResult(cell=cell, method=method, metrics=d["metrics"], per_class=d["per_class"],
                                      confusion=np.asarray(d["confusion"], dtype=np.int64), paper=d["paper"],
                                      extra=d["extra"], queried=d["queried"]))
    tables = {k: pd.read_parquet(out / f"{k}.parquet")
              for k in ("image_counts", "paper_counts", "diagnostics", "conflicts", "frames")}
    return results, tables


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


# method of the runner -> prefix in the aggregated runs (the paper's INSID3 pipeline uses the CRF)
TEST_LABELS = {"insid3_crf": "insid3", "insid3_bilinear": "insid3_bilinear", "probe": "linear_probe"}


def parse_cell(cell: str) -> tuple[str, int, int]:
    """``per_class/d2/n8`` -> (``per_class``, draw 2, N 8)."""
    protocol, draw, n = cell.split("/")
    return protocol, int(draw[1:]), int(n[1:])


def result_row(r, class_names: list[str]) -> dict:
    """One row of the aggregated table: every scalar of one (method, N, draw)."""
    protocol, draw, n = parse_cell(r.cell)
    row = {"method": TEST_LABELS[r.method], "n_refs": n, "draw": draw, "classes_queried": len(r.queried)}
    for key, value in {**r.metrics, **r.per_class}.items():
        if isinstance(value, (int, float)) or value is None:
            row[key] = float("nan") if value is None else float(value)
    row["paper_miou"] = _num(r.paper["miou"])
    row["paper_correct_empty_rate"] = _num(r.paper["correct_empty_rate"])
    for name, v in r.paper["iou"].items():
        row[f"paper_iou_class_{name}"] = _num(v)
    for key, value in r.extra.items():
        if key != "classes_queried":
            row[f"diag_{key}"] = _num(value)
    return row


def _num(v) -> float:
    return float("nan") if v is None else float(v)


def headline_keys(r) -> list[str]:
    """Scalar metrics of a row also exposed as W&B summary keys (per-class values stay in the tables)."""
    return [k for k, v in r.metrics.items() if isinstance(v, (int, float))] + ["paper_miou",
                                                                                "paper_correct_empty_rate"]


def split_kind(eval_split: str) -> str:
    """``test`` for the test split, ``val`` for every validation split (pilot, calibration)."""
    return "test" if eval_split == "test" else "val"


def fingerprint_encoder(run_dir: Path) -> dict:
    """Encoder block of the run's fingerprint (encoder study runs only)."""
    return json.loads((run_dir / "fingerprint.json").read_text())["encoder"]


def aggregated_run_id(name: str, kind: str, protocol: str, fp: str) -> str:
    raw = f"insid3-{kind}-{name}-{protocol}-{fp[:8]}"
    return "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in raw)


def log_wandb_aggregated(*, results, tables, layout, cfg, fp, name, run_dir, bcfg, dataset, ids, groups, gts,
                         manifest, manifest_path, mode) -> None:
    """Every split: ONE W&B run per protocol (fold and dataset fixed by the run directory) holding INSID3
    (CRF and bilinear) and the linear probe for every (N, draw):

    - table ``results``: one row per (method, N, draw), every metric, per-class value and diagnostic;
    - table ``results_by_n``: mean and sample std over the draws per (method, N);
    - summary ``<method>/n<N>/d<draw>/<metric>``, ``<method>/n<N>/mean/<metric>``, ``<method>/n<N>/std/<metric>``;
    - history ``by_n/<method>/<metric>_{mean,std}`` with ``n_refs`` as x axis (metric vs N curves);
    - confusion matrices per (method, N) summed over the draws, fixed qualitative frames for every
      (N, draw), reference frames of every (N, draw), raw tables of the protocol as one artifact.
    """
    import pandas as pd  # noqa: PLC0415
    import wandb  # noqa: PLC0415
    from src.datasets.validation import _load_raw_sample  # noqa: PLC0415
    from src.utils.wandb_logging import confusion_matrix_image  # noqa: PLC0415

    wcfg = bcfg.logging.wandb
    class_names = layout["class_names"]
    labels = {i: n for i, n in enumerate(class_names)}
    kind = split_kind(cfg["eval_split"])
    markers = run_dir / "eval" / "wandb_done"
    markers.mkdir(exist_ok=True)
    cell_index = {c: i for i, c in enumerate(layout["cells"])}
    method_index = {m: i for i, m in enumerate(layout["methods"])}
    methods = [m for m in TEST_LABELS if m in method_index]
    qual_data = None

    by_protocol: dict[str, list] = {}
    for r in results:
        by_protocol.setdefault(parse_cell(r.cell)[0], []).append(r)

    for protocol, rs in by_protocol.items():
        run_id = aggregated_run_id(name, kind, protocol, fp)
        if (markers / run_id).exists():
            continue
        if qual_data is None:
            qual_data = _qualitative_data(run_dir, layout, dataset, ids, groups, gts)
        cells = [c for c in layout["cells"] if parse_cell(c)[0] == protocol]
        ns = sorted({parse_cell(c)[2] for c in cells})
        draws = sorted({parse_cell(c)[1] for c in cells})
        fold = cfg["split"]
        enc = cfg.get("encoder")            # encoder study (design doc 11); None for the DINOv3-L campaign
        enc_tags = []
        if enc:
            optimistic = cfg["dataset"] in fingerprint_encoder(run_dir)["config"]["optimistic_on"]
            enc_tags = ["encoder_study", f"encoder_{enc}"] + (["optimistic"] if optimistic else [])
        run = wandb.init(project=wcfg.project, entity=wcfg.entity, id=run_id, resume="allow",
                         name=f"insid3-{kind}-{name}-{protocol}", job_type=f"insid3_{kind}",
                         group=f"insid3-{cfg['dataset']}-{kind}" + ("-encoders" if enc else ""),
                         mode=mode or wcfg.mode,
                         tags=["insid3_study", f"insid3_{kind}", cfg["dataset"], fold, protocol]
                         + ([cfg["tag"]] if cfg.get("tag") else []) + enc_tags,
                         config={"dataset": cfg["dataset"], "fold": fold, "eval_split": cfg["eval_split"],
                                 "tag": cfg.get("tag") or None,
                                 "protocol": protocol, "methods": [TEST_LABELS[m] for m in methods],
                                 "n_values": ns, "draws": draws, "seed": manifest["config"]["base_seed"],
                                 "encoder": enc or ENCODER, "manifest_sha256": hashlib_sha(manifest_path),
                                 "fingerprint_id": fp, "run_dir": str(run_dir), "insid3": cfg["insid3"],
                                 "probe": cfg["probe"], "min_area": manifest["config"]["min_area"]})
        art = wandb.Artifact(f"insid3-manifest-{cfg['dataset']}_{fold}", type="insid3-manifest")
        art.add_file(str(manifest_path))
        if run.settings.mode != "offline":      # W&B refuses use_artifact offline; the sha256 is in the config
            run.use_artifact(art)

        # tables and summary
        df = pd.DataFrame([result_row(r, class_names) for r in rs]).sort_values(["method", "n_refs", "draw"])
        value_cols = [c for c in df.columns if c not in ("method", "n_refs", "draw")]
        grouped = df.groupby(["method", "n_refs"])[value_cols]
        agg = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std")).reset_index()
        agg.insert(2, "draws", grouped.size().values)
        heads = headline_keys(rs[0])
        summary = {}
        for row in df.itertuples(index=False):
            row = row._asdict()
            for k in heads:
                summary[f"{row['method']}/n{row['n_refs']}/d{row['draw']}/{k}"] = row[k]
        for row in agg.to_dict("records"):
            for k in heads:
                summary[f"{row['method']}/n{row['n_refs']}/mean/{k}"] = row[f"{k}_mean"]
                summary[f"{row['method']}/n{row['n_refs']}/std/{k}"] = row[f"{k}_std"]
        run.summary.update(summary)
        run.summary["coverage/classes_queried_max"] = int(df.classes_queried.max())

        # metric vs N curves (one history step per N)
        wandb.define_metric("n_refs")
        wandb.define_metric("by_n/*", step_metric="n_refs")
        for n in ns:
            step = {"n_refs": n}
            for row in agg[agg.n_refs == n].to_dict("records"):
                for k in heads:
                    step[f"by_n/{row['method']}/{k}_mean"] = row[f"{k}_mean"]
                    step[f"by_n/{row['method']}/{k}_std"] = row[f"{k}_std"]
            run.log(step)

        payload = {"results": wandb.Table(dataframe=df.reset_index(drop=True)),
                   "results_by_n": wandb.Table(dataframe=agg)}

        # confusion matrices per (method, N), summed over the draws
        for m in methods:
            for n in ns:
                conf = sum(r.confusion for r in rs if r.method == m and parse_cell(r.cell)[2] == n)
                payload[f"confusion/{TEST_LABELS[m]}/n{n}"] = wandb.Image(confusion_matrix_image(conf, labels))

        # fixed qualitative frames for every (N, draw)
        table = wandb.Table(columns=["frame_id", "video", "n_refs", "draw"] + [TEST_LABELS[m] for m in methods])
        for cell in sorted(cells, key=lambda c: parse_cell(c)[2:0:-1]):
            _, draw, n = parse_cell(cell)
            for f, (img, gt, maps) in qual_data.items():
                row = [f, groups[f], n, draw]
                for m in methods:
                    pred = maps[cell_index[cell], method_index[m]]
                    row.append(wandb.Image(img, masks={"prediction": {"mask_data": pred, "class_labels": labels},
                                                       "ground_truth": {"mask_data": gt, "class_labels": labels}}))
                table.add_data(*row)
        payload[f"qualitative/{kind}_fixed"] = table

        # reference frames of every (N, draw)
        refs = wandb.Table(columns=["n_refs", "draw", "class", "frame_id", "group", "video_repeat", "area", "image"])
        cache: dict = {}
        for cell in sorted(cells, key=lambda c: parse_cell(c)[2:0:-1]):
            _, draw, n = parse_cell(cell)
            part = _reference_table(wandb, manifest, protocol, draw, n, class_names, dataset, ids, _load_raw_sample,
                                    cache=cache)
            for row in part.data:
                refs.add_data(n, draw, *row)
        payload["references"] = refs
        run.log(payload)

        # raw tables of this protocol
        raw_dir = run_dir / "eval" / "wandb_raw" / run_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        for key in ("image_counts", "paper_counts", "conflicts", "diagnostics"):
            t = tables[key]
            t[t.cell.isin(cells)].to_parquet(raw_dir / f"{key}.parquet", index=False)
        tables["frames"].to_parquet(raw_dir / "frames.parquet", index=False)
        df.to_parquet(raw_dir / "results.parquet", index=False)
        agg.to_parquet(raw_dir / "results_by_n.parquet", index=False)
        raw = wandb.Artifact(f"insid3-raw-{run_id}", type="insid3-raw-results")
        raw.add_dir(str(raw_dir))
        run.log_artifact(raw)
        run.finish()
        (markers / run_id).write_text("done")
        print(f"[eval] W&B {kind} run {run_id} logged ({len(df)} rows)", flush=True)


def _qualitative_data(run_dir, layout, dataset, ids, groups, gts) -> dict:
    """Fixed qualitative frames: frame id -> (image, ground truth, maps of every cell and method)."""
    from src.datasets.validation import _load_raw_sample  # noqa: PLC0415
    from src.insid3.runner import target_file, to_metric_resolution  # noqa: PLC0415
    metric_size = tuple(layout["metric_size"]) if layout["metric_size"] else None
    out = {}
    for f in qualitative_frames(layout["targets"], [groups[f] for f in layout["targets"]]):
        s = _load_raw_sample(dataset, ids[f])
        gt = to_metric_resolution(gts[f], metric_size).numpy()
        with np.load(target_file(run_dir, f)) as d:
            out[f] = (_thumb(np.asarray(s["image"]), size=gt.shape), gt, d["maps"].copy())
    return out


def hashlib_sha(path: Path) -> str:
    import hashlib  # noqa: PLC0415
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reference_table(wandb, manifest, protocol, draw, n, class_names, dataset, ids, load, per_class_cap: int = 4,
                     cache: dict | None = None):
    labels = {i: c for i, c in enumerate(class_names)}
    table = wandb.Table(columns=["class", "frame_id", "group", "video_repeat", "area", "image"])
    cache = {} if cache is None else cache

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
