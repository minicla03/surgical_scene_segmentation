"""SAR-RARP50 segmentation: mIoU, mNSD and score with the official challenge protocol.

Protocol of the official evaluation code (github.com/surgical-vision/SAR_RARP50-evaluation,
sarrarp50/metrics/segmentation.py + scripts/evaluate.py), reproduced here frame by frame:
  - masks at the native resolution (1920x1080): our class scores (384x672) are upsampled
    bilinearly to the native annotation (src/engine/trainer.py::to_native_resolution), then argmax;
  - per frame, the 9 instrument classes (background excluded):
      IoU = monai MeanIoU(include_background=False, ignore_empty=False)   -> both empty = 1
      NSD = monai SurfaceDiceMetric(tau=10 px, include_background=False),
            then both empty = 1 and the remaining NaN (only one empty) = 0;
  - frame score = mean over the 9 classes; video score = mean over its frames;
    mIoU / mNSD = mean over the videos; segmentation score = sqrt(mIoU * mNSD).

For each run the requested checkpoints (default: best) are evaluated on the requested splits
(default: test). Inference uses exactly the transforms of training. Nothing is written to W&B.

    python scripts/eval_sarrarp50_official.py --out res.json <ckpt dir>:<lr> ...

--save-pred DIR writes the predicted masks as DIR/<run>/<tag>/<split>/video_XX/segmentation/*.png,
the layout read by the official scripts/evaluate.py (used to check this script against it).
"""
import argparse
import json
import math
import os
import sys
import tempfile
import traceback
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.transformation.transform_dataset import TransformDataset  # noqa: E402
from src.datasets.transformation.factory import TransformFactory  # noqa: E402
from src.engine.trainer import Trainer, to_native_resolution  # noqa: E402
from src.metrics.metric_manager import MetricManager  # noqa: E402
from src.utils.repro import set_seed  # noqa: E402

N_CLASSES = 9  # instrument classes, background excluded (official n_classes=9)
NSD_TAU = 10   # pixels at native resolution (official NSD_tau)

_IOU = _NSD = None


def _init_worker() -> None:
    global _IOU, _NSD
    torch.set_num_threads(1)
    import monai
    _IOU = monai.metrics.MeanIoU(include_background=False, reduction="mean",
                                 get_not_nans=False, ignore_empty=False)
    _NSD = monai.metrics.SurfaceDiceMetric([NSD_TAU] * N_CLASSES, include_background=False,
                                           reduction="mean")


def _one_hot(mask: np.ndarray) -> torch.Tensor:
    import monai
    t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)
    return monai.networks.utils.one_hot(t, N_CLASSES + 1, dim=1)


def frame_scores(pair: tuple[np.ndarray, np.ndarray]) -> tuple[list[float], list[float]]:
    """Official per-frame IoU and NSD of the 9 classes (get_val_func, fix_nans for NSD)."""
    pred_mask, ref_mask = pair
    pred, ref = _one_hot(pred_mask), _one_hot(ref_mask)
    with torch.no_grad():
        iou = _IOU(pred, ref)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nsd = _NSD(pred, ref)
        r_m, p_m = ref.mean(axis=(2, 3)), pred.mean(axis=(2, 3))
        both_empty = ((r_m == 0) * (p_m == 0))[:, 1:]
        nsd[both_empty] = 1
        nsd.nan_to_num_()
    return iou.reshape(-1).tolist(), nsd.reshape(-1).tolist()


def aggregate(frames: list[dict], class_names: list[str]) -> dict:
    by_video = defaultdict(list)
    for f in frames:
        by_video[f["video"]].append(f)
    per_video = {}
    for video, fs in sorted(by_video.items()):
        iou = np.array([f["iou"] for f in fs])
        nsd = np.array([f["nsd"] for f in fs])
        per_video[video] = {"n_frames": len(fs), "mIoU": float(iou.mean(1).mean()),
                            "mNSD": float(nsd.mean(1).mean())}
    miou = float(np.mean([v["mIoU"] for v in per_video.values()]))
    mnsd = float(np.mean([v["mNSD"] for v in per_video.values()]))
    iou_all = np.array([f["iou"] for f in frames])
    nsd_all = np.array([f["nsd"] for f in frames])
    return {
        "n_frames": len(frames), "n_videos": len(per_video),
        "mIoU": miou, "mNSD": mnsd, "score": math.sqrt(miou * mnsd),
        "per_video": per_video,
        # per class: mean over all frames (official --class_errors describes them per video)
        "per_class": {name: {"IoU": float(iou_all[:, c].mean()), "NSD": float(nsd_all[:, c].mean())}
                      for c, name in enumerate(class_names)},
    }


def evaluate_run(run_dir: Path, lr: str, tags: list[str], splits: list[str], pool,
                 save_pred: Path | None, tmp: str) -> dict:
    paths = {}
    for tag in tags:
        found = list(run_dir.glob(f"{tag}_*_lr_{lr}.pt"))
        if len(found) != 1:
            raise FileNotFoundError(f"{run_dir}: expected one {tag}_*_lr_{lr}.pt, found {found}")
        paths[tag] = found[0]
    first = torch.load(paths[tags[0]], map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(first["config"])
    OmegaConf.set_struct(cfg, False)
    cfg.output_dir = tmp
    if cfg.data.name != "sarrarp50":
        raise ValueError(f"{run_dir}: not a SAR-RARP50 run ({cfg.data.name})")
    cfg.evaluation.native_resolution = True  # loader also yields mask_native (1080x1920)

    set_seed(cfg.experiment.seed)
    device = torch.device("cuda")
    dataset = instantiate(cfg.data.dataset)
    split = cfg.data.split
    _, val_set, test_set = dataset.create_split(
        strategy=split.strategy, group_by=split.group_by,
        validation=OmegaConf.to_container(split.validation, resolve=True))
    subsets = {"val": val_set, "test": test_set}
    transforms = TransformFactory(cfg)
    if not transforms.native_resolution:
        raise RuntimeError("native-resolution masks not enabled")
    workers = int(cfg.train.num_workers)

    def loader(subset, transform):
        return DataLoader(
            TransformDataset(subset, transform=transform), batch_size=cfg.train.batch_size,
            shuffle=False, num_workers=workers, pin_memory=True,
            multiprocessing_context=cfg.train.get("multiprocessing_context", "spawn") if workers > 0 else None,
        )

    loaders = {"val": loader(val_set, transforms.build_val_transform()),
               "test": loader(test_set, transforms.build_test_transform())}
    model = instantiate(cfg.model.architecture).to(device)
    optimizer = instantiate(cfg.train.optimizer, params=[p for p in model.parameters() if p.requires_grad])
    # only for the Trainer's forward helpers; the official metrics are computed below
    manager = MetricManager(
        metrics={n: instantiate(m) for n, m in cfg.evaluation.metrics.items()},
        num_classes=dataset.num_classes, dataset_name=cfg.data.name,
        class_names=dict(enumerate(dataset.CLASS_NAMES)), evaluable_classes=None,
        valid_region=transforms.valid_region(), excluded_classes=[],
    )
    trainer = Trainer(
        model=model, train_loader=None, val_loader=loaders["val"], optimizer=optimizer, scheduler=None,
        loss_fn=instantiate(cfg.train.loss), scaler=None, metric_manager=manager, cfg=cfg,
        device=device, logger=None,
    )
    valid_region = transforms.valid_region()
    class_names = list(dataset.CLASS_NAMES)[1:]

    out = {"wandb_run_id": first.get("wandb_run_id"), "seed": int(cfg.experiment.seed)}
    for tag in tags:
        ckpt = first if tag == tags[0] else torch.load(paths[tag], map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        out[tag] = {"epoch": int(ckpt["epoch"])}
        for split_name in splits:
            samples = [dataset.samples[i] for i in subsets[split_name].indices]
            pending, position = [], 0
            with torch.no_grad():
                for batch in loaders[split_name]:
                    images, masks = trainer._prepare_batch(batch)
                    with trainer._autocast():
                        predictions, _ = trainer._forward(images, masks)
                    native = batch["mask_native"]
                    native = native[:, 0] if native.ndim == 4 else native
                    scores = to_native_resolution(predictions.float(), native.shape[-2:], valid_region)
                    pred = scores.argmax(1).to(torch.uint8).cpu().numpy()
                    ref = native.to(torch.uint8).numpy()
                    for p, r in zip(pred, ref):
                        info = samples[position]
                        position += 1
                        if save_pred is not None:
                            d = save_pred / tag / split_name / info["video"] / "segmentation"
                            d.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(d / f"{info['frame']:09d}.png"), p)
                        pending.append((info["video"], info["frame"], pool.submit(frame_scores, (p, r))))
            if position != len(samples):
                raise RuntimeError(f"{split_name}: {position} predictions for {len(samples)} samples")
            frames = []
            for video, frame, fut in pending:
                iou, nsd = fut.result()
                frames.append({"video": video, "frame": frame, "iou": iou, "nsd": nsd})
            res = aggregate(frames, class_names)
            out[tag][split_name] = res
            print(f"  {tag:4s} {split_name:4s} frames={res['n_frames']} videos={res['n_videos']} "
                  f"mIoU={res['mIoU']:.4f} mNSD={res['mNSD']:.4f} score={res['score']:.4f}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="<checkpoint dir>:<lr>")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tags", nargs="+", default=["best"], choices=["best", "last"])
    parser.add_argument("--splits", nargs="+", default=["test"], choices=["test", "val"])
    parser.add_argument("--nsd-workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--save-pred", type=Path, default=None)
    args = parser.parse_args()

    results, failed = {}, False
    with ProcessPoolExecutor(args.nsd_workers, initializer=_init_worker,
                             mp_context=torch.multiprocessing.get_context("spawn")) as pool:
        for item in args.runs:
            run_dir, lr = item.rsplit(":", 1)
            print(f"=== {run_dir} lr={lr}", flush=True)
            save = None
            if args.save_pred is not None:
                save = args.save_pred / "_".join(Path(run_dir).parts[-2:])
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    results[item] = evaluate_run(Path(run_dir), lr, args.tags, args.splits, pool, save, tmp)
            except Exception as error:  # one broken run must not stop the others
                traceback.print_exc()
                results[item] = {"error": str(error)}
                failed = True
            Path(args.out).write_text(json.dumps(results, indent=1))
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
