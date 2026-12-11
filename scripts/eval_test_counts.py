"""Per-image confusion matrices of a trained run on its test set (best checkpoint), for the
comparison with INSID3 (paper mIoU, aggregated confusion matrices, paired statistics).

The saved ``final_results_lr<lr>.json`` hold only the final metrics; this pass re-runs the test
inference of the ``best`` weights and keeps, for every test image, the (k x k) confusion matrix
of the evaluated pixels (rows = ground truth; pixels of the excluded classes left out), on the
same grid as the run's own metrics.

Checks, before anything is written:
- the sum of the per-image matrices equals the MetricManager's accumulated matrix;
- with the run's own configuration, the recomputed test metrics equal the logged ones
  (``final_results`` json, else the W&B summary ``final/test_best/*``) within ``--tolerance``.

``--native``: if the run was evaluated at the network input (Mask2Former R50, de Jong recipe,
512 x 512), a second pass scores it at the native frame size like the other CholecSeg8k models
(predictions upsampled bilinearly, as ``evaluation.native_resolution``); the saved counts and
metrics are those of the second pass, the check is done on the first.

    python scripts/eval_test_counts.py --out DIR [--native] RUN_DIR:LR [RUN_DIR:LR ...]

Output per run: ``DIR/counts.npz`` (frame_ids, groups, confusion [n, k, k] int64, class_names)
and ``DIR/meta.json`` (metrics, per-class metrics, paper mIoU, checks, run identity). With several
runs, DIR gets one sub-folder per run named after the run directory.

Paper mIoU (INSID3 protocol, src/insid3/evaluation.py::paper_iou): per class, sum TP / sum
(TP + FP + FN) over the test frames whose ground truth holds the class, then the mean over the
classes; the binary mask of a class is "pixels predicted as that class" of the multi-class map.
Background is NOT included: INSID3 queries only the foreground classes, so its paper mIoU covers
them only (as in the INSID3 paper).

Unless ``--no-wandb``, the results are added to the run's ORIGINAL W&B run under ``test_counts/``
(summary scalars, per-class paper IoU, the confusion matrix as image and raw-count table); no
logged key is changed.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine.evaluator import to_native_resolution  # noqa: E402
from src.engine.run_loader import load_run  # noqa: E402

COMPARED = ("dice", "iou", "dice_acc", "iou_acc")


def dataset_key(dataset) -> str:
    name = type(dataset).__name__.lower()
    if "cholec" in name:
        return "cholec_seg8k"
    if "dsad" in name:
        return "dsad"
    if "sar" in name:
        return "sarrarp50"
    raise ValueError(f"Unknown dataset class {type(dataset).__name__}")


def frame_identity(key: str, sample: dict) -> tuple[str, str]:
    """(frame_id, group): same ids as the INSID3 study (src/insid3/references.py)."""
    if key == "cholec_seg8k":
        return f"{sample['video']}/{sample['clip']}/{sample['frame']}", str(sample["video"])
    if key == "sarrarp50":
        return f"{sample['video']}/{sample['frame']}", str(sample["surgery"])
    if key == "dsad":
        return f"{sample['surgery_id']}/{sample['frame_id']}", str(sample["surgery_id"])
    raise ValueError(key)


def paper_iou(confusion: np.ndarray, evaluated: list[int]) -> dict[int, float]:
    """INSID3 paper protocol on per-image confusion matrices [n, k, k] (rows = ground truth)."""
    out = {}
    for c in evaluated:
        tp = confusion[:, c, c]
        fn = confusion[:, c, :].sum(axis=1) - tp
        fp = confusion[:, :, c].sum(axis=1) - tp
        present = (tp + fn) > 0
        out[c] = float(tp[present].sum() / (tp + fp + fn)[present].sum()) if present.any() else float("nan")
    return out


def log_wandb(checkpoint: dict, meta: dict, confusion: np.ndarray, class_names: list[str]) -> None:
    import wandb  # noqa: PLC0415
    from src.utils.wandb_logging import confusion_matrix_image  # noqa: PLC0415
    cfg = checkpoint["config"]["logging"]["wandb"]
    run = wandb.init(project=cfg["project"], entity=cfg.get("entity"), id=checkpoint["wandb_run_id"],
                     resume="must", reinit=True)
    p = "test_counts"
    summary = {f"{p}/paper_miou": meta["paper_miou"], f"{p}/grid": "x".join(map(str, meta["grid"])),
               f"{p}/native_resolution": meta["native_resolution"], f"{p}/n_frames": meta["n_frames"]}
    summary.update({f"{p}/{k}": v for k, v in meta["metrics"].items()})
    summary.update({f"{p}/paper_iou/{k}": v for k, v in meta["paper_iou"].items()})
    run.summary.update(summary)
    total = confusion.sum(axis=0)
    table = wandb.Table(columns=["ground_truth"] + class_names,
                        data=[[class_names[i]] + [int(v) for v in total[i]] for i in range(len(class_names))])
    run.log({f"{p}/confusion_matrix": wandb.Image(confusion_matrix_image(total, dict(enumerate(class_names)))),
             f"{p}/confusion_counts": table})
    run.finish()


def logged_metrics(run_dir: Path, lr: str, checkpoint: dict) -> tuple[dict, str]:
    path = run_dir / f"final_results_lr{lr}.json"
    if path.is_file():
        final = json.loads(path.read_text())["final"]["test_best"]["metrics"]
        return {k: float(final[k]) for k in COMPARED if k in final}, str(path)
    import wandb  # noqa: PLC0415
    cfg = checkpoint["config"]
    project = cfg["logging"]["wandb"]["project"]
    entity = cfg["logging"]["wandb"].get("entity")
    api = wandb.Api(timeout=120)
    run_path = f"{entity or api.default_entity}/{project}/{checkpoint['wandb_run_id']}"
    summary = api.run(run_path).summary
    out = {k: float(summary[f"final/test_best/{k}"]) for k in COMPARED if f"final/test_best/{k}" in summary}
    return out, f"wandb:{run_path}"


class Collector:
    """Batch hook: per-image confusion matrices on the grid the metrics use."""

    def __init__(self, manager, k: int):
        self.manager = manager
        self.k = k
        self.excluded = torch.as_tensor(list(manager.excluded_classes), dtype=torch.long)
        self.matrices: list[np.ndarray] = []
        self.size: tuple[int, int] | None = None

    def __call__(self, predictions: torch.Tensor, masks: torch.Tensor, batch: dict) -> None:
        if "mask_native" in batch:
            gt = batch["mask_native"].to(predictions.device).long()
            if gt.ndim == 3:
                gt = gt.unsqueeze(1)
            scores = to_native_resolution(predictions, gt.shape[-2:], self.manager.valid_region)
        else:
            gt, scores = masks.long(), predictions
            if self.manager.valid_region is not None:
                gt, scores = self.manager.valid_region.crop(gt), self.manager.valid_region.crop(scores)
        pred = scores.argmax(dim=1)
        gt = gt[:, 0]
        self.size = tuple(gt.shape[-2:])
        valid = (gt >= 0) & (gt < self.k)
        if self.excluded.numel():
            valid &= ~torch.isin(gt, self.excluded.to(gt.device))
        for b in range(gt.shape[0]):
            v = valid[b]
            idx = gt[b][v] * self.k + pred[b][v]
            self.matrices.append(torch.bincount(idx, minlength=self.k * self.k).reshape(self.k, self.k).cpu().numpy())


def run_pass(run, native: bool | None):
    if native is not None:
        run.cfg.evaluation.native_resolution = bool(native)
        from src.datasets.transformation.factory import TransformFactory  # noqa: PLC0415
        run.transforms = TransformFactory(run.cfg)
    manager = run.metric_manager()
    collector = Collector(manager, run.dataset.num_classes)
    evaluator = run.evaluator(manager)
    _, metrics, per_class, _ = evaluator.evaluate(run.loader("test"), extra=False, desc="test best",
                                                  batch_hook=collector)
    confusion = np.stack(collector.matrices).astype(np.int64)
    accumulated = manager.confusion_matrix().numpy()
    if not np.array_equal(confusion.sum(axis=0), accumulated):
        raise RuntimeError("per-image confusion matrices do not sum to the MetricManager's matrix")
    return metrics, per_class, confusion, collector.size


def evaluate(spec: str, out: Path, native: bool, tolerance: float, use_wandb: bool) -> str:
    run_dir, lr = spec.rsplit(":", 1)
    run_dir = Path(run_dir)
    run = load_run(run_dir, lr, tags=("best",))
    checkpoint = run.load_weights("best")
    key = dataset_key(run.dataset)
    samples = run.samples("test")
    ids = [frame_identity(key, s) for s in samples]

    was_native = bool((run.cfg.get("evaluation") or {}).get("native_resolution", False))
    metrics, per_class, confusion, size = run_pass(run, None)
    logged, source = logged_metrics(run_dir, lr, checkpoint)
    checks = {k: {"logged": logged[k], "now": float(metrics[k]), "diff": abs(float(metrics[k]) - logged[k])}
              for k in COMPARED if k in logged and k in metrics}
    bad = {k: v for k, v in checks.items() if v["diff"] > tolerance}
    for k, v in checks.items():
        print(f"  {k:8s} logged={v['logged']:.4f} now={v['now']:.4f}", flush=True)
    if not checks or bad:
        raise RuntimeError(f"recomputed test metrics differ from {source}: {bad or 'nothing to compare'}")

    first = {"metrics": {k: float(v) for k, v in metrics.items()}, "grid": list(size)}
    second_pass = native and not was_native and key == "cholec_seg8k"
    if second_pass:
        metrics, per_class, confusion, size = run_pass(run, True)
    if len(confusion) != len(ids):
        raise RuntimeError(f"{len(confusion)} matrices for {len(ids)} test samples")

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "counts.npz", frame_ids=np.array([i[0] for i in ids]),
                        groups=np.array([i[1] for i in ids]), confusion=confusion,
                        class_names=np.array(run.class_names))
    excluded = set(run.metric_manager().excluded_classes)
    evaluated = [c for c in range(run.dataset.num_classes)
                 if c not in excluded and run.class_names[c].lower() != "background"]
    if len(evaluated) != run.dataset.num_classes - len(excluded) - 1:
        raise RuntimeError(f"background class not found in {run.class_names}")
    piou = paper_iou(confusion, evaluated)
    valid = [v for v in piou.values() if v == v]
    meta = {
        "paper_miou": float(np.mean(valid)) if valid else float("nan"),
        "paper_iou": {run.class_names[c]: v for c, v in piou.items()},
        "run_dir": str(run_dir), "lr": lr, "dataset": key, "wandb_run_id": checkpoint.get("wandb_run_id"),
        "best_epoch": checkpoint.get("epoch"), "excluded_classes": list(run.metric_manager().excluded_classes),
        "native_resolution": was_native or second_pass, "rescored_native": second_pass,
        "grid": list(size), "n_frames": len(ids),
        "metrics": {k: float(v) for k, v in metrics.items()},
        "per_class": {k: float(v) for k, v in per_class.items()},
        "check": {"source": source, "tolerance": tolerance, "values": checks, "first_pass": first},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"  paper mIoU {meta['paper_miou']:.4f}", flush=True)
    if use_wandb:
        log_wandb(checkpoint, meta, confusion, run.class_names)
    return f"{run_dir}: {len(ids)} frames, grid {size}, written to {out}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="RUN_DIR:LR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--native", action="store_true", help="CholecSeg8k: score at the native frame size")
    ap.add_argument("--tolerance", type=float, default=2e-3)
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()
    failed = 0
    for spec in args.runs:
        out = args.out if len(args.runs) == 1 else args.out / Path(spec.rsplit(":", 1)[0]).name
        try:
            print(evaluate(spec, out, args.native, args.tolerance, not args.no_wandb), flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            traceback.print_exc()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
