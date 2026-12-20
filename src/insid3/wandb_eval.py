"""W&B logging of an evaluated run directory: ONE run per protocol (design doc 9).

Each run holds INSID3 (CRF and bilinear) and the linear probe for every (N, draw) of the protocol:

- table ``results``: one row per (method, N, draw), every metric, per-class value and diagnostic;
- table ``results_by_n``: mean and sample std over the draws per (method, N);
- summary ``<method>/n<N>/d<draw>/<metric>``, ``<method>/n<N>/mean/<metric>``, ``<method>/n<N>/std/<metric>``;
- history ``by_n/<method>/<metric>_{mean,std}`` with ``n_refs`` as x axis (metric vs N curves);
- confusion matrices per (method, N) summed over the draws, fixed qualitative frames and reference frames of
  every (N, draw), raw tables of the protocol as one artifact.

Ids are deterministic (a rerun continues the run) and a marker under ``eval/wandb_done`` skips the complete ones.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.insid3.bookkeeping import sha256_file
from src.insid3.evaluation import CellResult, qualitative_frames
from src.insid3.masks import to_metric_resolution
from src.insid3.protocols import Cell, protocol
from src.insid3.run_identity import run_name, sanitize_id, target_file
from src.insid3.wandb_run import encoder_tags

OFFICIAL_ENCODER = "dinov3_vitl16"      # encoder logged for the runs without a study encoder
THUMB_WIDTH = 384
REFERENCES_PER_CLASS = 4                # reference frames shown per class (per-class protocol)

# method of the runner -> prefix in the aggregated runs (the paper's INSID3 pipeline uses the CRF)
TEST_LABELS = {"insid3_crf": "insid3", "insid3_bilinear": "insid3_bilinear", "probe": "linear_probe"}


# ---------------------------------------------------------------------------- rows
def _num(v) -> float:
    return float("nan") if v is None else float(v)


def result_row(r: CellResult) -> dict:
    """One row of the aggregated table: every scalar of one (method, N, draw)."""
    cell = Cell.parse(r.cell)
    row = {"method": TEST_LABELS[r.method], "n_refs": cell.n, "draw": cell.draw, "classes_queried": len(r.queried)}
    for key, value in {**r.metrics, **r.per_class}.items():
        if isinstance(value, (int, float)) or value is None:
            row[key] = _num(value)
    row["paper_miou"] = _num(r.paper["miou"])
    row["paper_correct_empty_rate"] = _num(r.paper["correct_empty_rate"])
    for name, v in r.paper["iou"].items():
        row[f"paper_iou_class_{name}"] = _num(v)
    for key, value in r.extra.items():
        if key != "classes_queried":
            row[f"diag_{key}"] = _num(value)
    return row


def headline_keys(r: CellResult) -> list[str]:
    """Scalar metrics of a row also exposed as W&B summary keys (per-class values stay in the tables)."""
    return [k for k, v in r.metrics.items() if isinstance(v, (int, float))] + ["paper_miou", "paper_correct_empty_rate"]


def result_tables(results: list[CellResult]):
    """(one row per (method, N, draw), mean and sample std over the draws per (method, N))."""
    import pandas as pd  # noqa: PLC0415
    df = pd.DataFrame([result_row(r) for r in results]).sort_values(["method", "n_refs", "draw"])
    value_cols = [c for c in df.columns if c not in ("method", "n_refs", "draw")]
    grouped = df.groupby(["method", "n_refs"])[value_cols]
    agg = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std")).reset_index()
    agg.insert(2, "draws", grouped.size().values)
    return df, agg


def summary_values(df, agg, heads: list[str]) -> dict[str, float]:
    out = {}
    for row in df.to_dict("records"):
        for k in heads:
            out[f"{row['method']}/n{row['n_refs']}/d{row['draw']}/{k}"] = row[k]
    for row in agg.to_dict("records"):
        for k in heads:
            for stat in ("mean", "std"):
                out[f"{row['method']}/n{row['n_refs']}/{stat}/{k}"] = row[f"{k}_{stat}"]
    out["coverage/classes_queried_max"] = int(df.classes_queried.max())
    return out


# ---------------------------------------------------------------------------- run identity
def split_kind(eval_split: str) -> str:
    """``test`` for the test split, ``val`` for every validation split (pilot, calibration)."""
    return "test" if eval_split == "test" else "val"


def run_settings(fingerprint: dict, fp_id: str, protocol_name: str) -> dict:
    """``wandb.init`` arguments that identify the run of one protocol."""
    cfg = fingerprint["config"]
    name, kind = run_name(cfg), split_kind(cfg["eval_split"])
    return {"id": sanitize_id(f"insid3-{kind}-{name}-{protocol_name}-{fp_id[:8]}"),
            "name": f"insid3-{kind}-{name}-{protocol_name}", "job_type": f"insid3_{kind}",
            "group": f"insid3-{cfg['dataset']}-{kind}" + ("-encoders" if cfg.get("encoder") else ""),
            "tags": ["insid3_study", f"insid3_{kind}", cfg["dataset"], cfg["split"], protocol_name]
            + ([cfg["tag"]] if cfg.get("tag") else []) + encoder_tags(fingerprint)}


# ---------------------------------------------------------------------------- images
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


class _ReferenceThumbs:
    """Reference frames and masks at thumbnail size, read once."""

    def __init__(self, context) -> None:
        self.context = context
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, frame_id: str) -> tuple[np.ndarray, np.ndarray]:
        if frame_id not in self._cache:
            s = self.context.sample(frame_id)
            img = _thumb(np.asarray(s["image"]), width=THUMB_WIDTH)
            self._cache[frame_id] = (img, _small_mask(np.asarray(s["mask"]), img.shape[:2]))
        return self._cache[frame_id]


def _qualitative_data(run_dir: Path, layout: dict, context, groups: dict, gts: dict) -> dict:
    """Fixed qualitative frames: frame id -> (image, ground truth, maps of every cell and method)."""
    metric_size = tuple(layout["metric_size"]) if layout["metric_size"] else None
    out = {}
    for f in qualitative_frames(layout["targets"], [groups[f] for f in layout["targets"]]):
        gt = to_metric_resolution(gts[f], metric_size).numpy()
        with np.load(target_file(run_dir, f)) as d:
            out[f] = (_thumb(np.asarray(context.sample(f)["image"]), size=gt.shape), gt, d["maps"].copy())
    return out


# ---------------------------------------------------------------------------- logging
def log_evaluation(*, results: list[CellResult], tables: dict, layout: dict, fingerprint: dict, run_dir: Path, context,
                   groups: dict[str, str], gts: dict, manifest: dict, manifest_path: Path, mode: str | None) -> None:
    import wandb  # noqa: PLC0415
    from src.utils.wandb_logging import confusion_matrix_image  # noqa: PLC0415

    cfg, fp_id = fingerprint["config"], layout["fingerprint_id"]
    wcfg = context.cfg.logging.wandb
    class_names = layout["class_names"]
    labels = dict(enumerate(class_names))
    kind = split_kind(cfg["eval_split"])
    markers = run_dir / "eval" / "wandb_done"
    markers.mkdir(exist_ok=True)
    cell_index = {c: i for i, c in enumerate(layout["cells"])}
    method_index = {m: i for i, m in enumerate(layout["methods"])}
    methods = [m for m in TEST_LABELS if m in method_index]
    qual_data, thumbs = None, _ReferenceThumbs(context)

    by_protocol: dict[str, list[CellResult]] = {}
    for r in results:
        by_protocol.setdefault(Cell.parse(r.cell).protocol, []).append(r)

    for protocol_name, rs in by_protocol.items():
        settings = run_settings(fingerprint, fp_id, protocol_name)
        run_id = settings["id"]
        if (markers / run_id).exists():
            continue
        if qual_data is None:
            qual_data = _qualitative_data(run_dir, layout, context, groups, gts)
        cells = [c for c in map(Cell.parse, layout["cells"]) if c.protocol == protocol_name]
        keys = [c.key() for c in cells]
        ordered = sorted(cells, key=lambda c: (c.n, c.draw))
        ns = sorted({c.n for c in cells})
        run = wandb.init(
            project=wcfg.project, entity=wcfg.entity, resume="allow", mode=mode or wcfg.mode, **settings,
            config={"dataset": cfg["dataset"], "fold": cfg["split"], "eval_split": cfg["eval_split"],
                    "tag": cfg.get("tag") or None, "protocol": protocol_name,
                    "methods": [TEST_LABELS[m] for m in methods], "n_values": ns,
                    "draws": sorted({c.draw for c in cells}), "seed": manifest["config"]["base_seed"],
                    "encoder": cfg.get("encoder") or OFFICIAL_ENCODER, "manifest_sha256": sha256_file(manifest_path),
                    "fingerprint_id": fp_id, "run_dir": str(run_dir), "insid3": cfg["insid3"], "probe": cfg["probe"],
                    "min_area": manifest["config"]["min_area"]})
        art = wandb.Artifact(f"insid3-manifest-{cfg['dataset']}_{cfg['split']}", type="insid3-manifest")
        art.add_file(str(manifest_path))
        if run.settings.mode != "offline":      # W&B refuses use_artifact offline; the sha256 is in the config
            run.use_artifact(art)

        # tables and summary
        df, agg = result_tables(rs)
        heads = headline_keys(rs[0])
        run.summary.update(summary_values(df, agg, heads))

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
                conf = sum(r.confusion for r in rs if r.method == m and Cell.parse(r.cell).n == n)
                payload[f"confusion/{TEST_LABELS[m]}/n{n}"] = wandb.Image(confusion_matrix_image(conf, labels))

        # fixed qualitative frames for every (N, draw)
        table = wandb.Table(columns=["frame_id", "video", "n_refs", "draw"] + [TEST_LABELS[m] for m in methods])
        for cell in ordered:
            for f, (img, gt, maps) in qual_data.items():
                row = [f, groups[f], cell.n, cell.draw]
                for m in methods:
                    pred = maps[cell_index[cell.key()], method_index[m]]
                    row.append(wandb.Image(img, masks={"prediction": {"mask_data": pred, "class_labels": labels},
                                                       "ground_truth": {"mask_data": gt, "class_labels": labels}}))
                table.add_data(*row)
        payload[f"qualitative/{kind}_fixed"] = table

        # reference frames of every (N, draw), with the classes they are annotated for
        refs = wandb.Table(columns=["n_refs", "draw", "class", "frame_id", "group", "video_repeat", "area", "image"])
        for cell in ordered:
            for item in protocol(protocol_name).reference_rows(manifest, cell.draw, cell.n, REFERENCES_PER_CLASS):
                r = item["reference"]
                img, mask = thumbs(r["frame_id"])
                shown = np.where(np.isin(mask, [class_names.index(x) for x in item["classes"]]), mask, 0)
                refs.add_data(cell.n, cell.draw, item["label"], r["frame_id"], r["group"], r["video_repeat"],
                              item["area"],
                              wandb.Image(img, masks={"reference": {"mask_data": shown.astype(np.uint8),
                                                                    "class_labels": labels}}))
        payload["references"] = refs
        run.log(payload)

        # raw tables of this protocol
        raw_dir = run_dir / "eval" / "wandb_raw" / run_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        for key in ("image_counts", "paper_counts", "conflicts", "diagnostics"):
            t = tables[key]
            t[t.cell.isin(keys)].to_parquet(raw_dir / f"{key}.parquet", index=False)
        tables["frames"].to_parquet(raw_dir / "frames.parquet", index=False)
        df.to_parquet(raw_dir / "results.parquet", index=False)
        agg.to_parquet(raw_dir / "results_by_n.parquet", index=False)
        raw = wandb.Artifact(f"insid3-raw-{run_id}", type="insid3-raw-results")
        raw.add_dir(str(raw_dir))
        run.log_artifact(raw)
        run.finish()
        (markers / run_id).write_text("done")
        print(f"[eval] W&B {kind} run {run_id} logged ({len(df)} rows)", flush=True)
