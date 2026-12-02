"""DSAD multi-organ: Dice/IoU with the protocol of Jenke et al. (IJCARS 2024, arXiv 2402.19340).

Jenke: "the dice is calculated per image and averaged subsequently over all images"; a class
absent from both target and prediction scores 1; the overall score is the mean of the per-class
averages (background included). IoU is computed with the same convention (Jenke reports none).

For each run, the LAST and BEST checkpoints are evaluated on validation and test with exactly the
pipeline of training (same transforms, same crop / native-resolution handling, same argmax). Our
standard metrics are recomputed too, as a sanity check against the values logged on W&B.
Nothing is written to W&B; the results go to a JSON file.

    python scripts/eval_jenke_protocol.py --out results.json <run dir>:<lr> ...
"""
import argparse
import json
import sys
import tempfile
import traceback
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.transformation.transform_dataset import TransformDataset  # noqa: E402
from src.datasets.transformation.factory import TransformFactory  # noqa: E402
from src.engine.trainer import Trainer  # noqa: E402
from src.metrics.metric_manager import MetricManager  # noqa: E402
from src.utils.repro import set_seed  # noqa: E402


class JenkeAccumulator:
    """Per-image, per-class Dice and IoU over ALL images; empty-vs-empty = 1."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()

    def reset(self) -> None:
        self.dice, self.iou, self.gt_present = [], [], []

    def add(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        # predictions / targets: [B,1,H,W] class maps, already cropped as for our metrics
        p = predictions[:, 0]
        t = targets[:, 0]
        classes = torch.arange(self.num_classes, device=p.device).view(1, -1, 1, 1)
        p1 = (p.unsqueeze(1) == classes).flatten(2)
        t1 = (t.unsqueeze(1) == classes).flatten(2)
        inter = (p1 & t1).sum(2).double()
        ps, ts = p1.sum(2).double(), t1.sum(2).double()
        union = ps + ts - inter
        empty = (ps + ts) == 0
        dice = torch.where(empty, torch.ones_like(inter), 2 * inter / (ps + ts).clamp(min=1))
        iou = torch.where(empty, torch.ones_like(inter), inter / union.clamp(min=1))
        self.dice.append(dice.cpu())
        self.iou.append(iou.cpu())
        self.gt_present.append((ts > 0).cpu())

    def compute(self, class_names: list[str]) -> dict:
        dice, iou = torch.cat(self.dice), torch.cat(self.iou)
        present = torch.cat(self.gt_present).any(0)  # class in the GT of at least one image
        per_class = {}
        for c, name in enumerate(class_names):
            if present[c]:
                per_class[name] = {"dice": float(dice[:, c].mean()), "iou": float(iou[:, c].mean())}
        organs = [n for n in per_class if n != "background"]
        return {
            "n_images": int(dice.shape[0]),
            "per_class": per_class,
            "mean_dice_with_bg": sum(v["dice"] for v in per_class.values()) / len(per_class),
            "mean_iou_with_bg": sum(v["iou"] for v in per_class.values()) / len(per_class),
            "mean_dice_no_bg": sum(per_class[n]["dice"] for n in organs) / len(organs),
            "mean_iou_no_bg": sum(per_class[n]["iou"] for n in organs) / len(organs),
        }


def hook(manager: MetricManager, acc: JenkeAccumulator) -> None:
    """Feed the accumulator with exactly what MetricManager.update sees, after its crop."""
    original = manager.update

    def update(predictions, targets, extra=True, native=False):
        p, t = manager._class_map(predictions), manager._class_map(targets)
        if manager.valid_region is not None and not native:
            p, t = manager.valid_region.crop(p), manager.valid_region.crop(t)
        acc.add(p, t)
        return original(predictions, targets, extra=extra, native=native)

    manager.update = update


def evaluate_run(run_dir: Path, lr: str, tmp: str) -> dict:
    paths = {}
    for tag in ("last", "best"):
        found = list(run_dir.glob(f"{tag}_*_lr_{lr}.pt"))
        if len(found) != 1:
            raise FileNotFoundError(f"{run_dir}: expected one {tag}_*_lr_{lr}.pt, found {found}")
        paths[tag] = found[0]
    checkpoints = {t: torch.load(p, map_location="cpu", weights_only=False) for t, p in paths.items()}
    cfg = OmegaConf.create(checkpoints["best"]["config"])
    OmegaConf.set_struct(cfg, False)
    cfg.output_dir = tmp

    set_seed(cfg.experiment.seed)
    device = torch.device("cuda")
    dataset = instantiate(cfg.data.dataset)
    split = cfg.data.split
    if split.strategy != "official":
        raise NotImplementedError("only the official DSAD split is supported")
    _, val_set, test_set = dataset.create_split(strategy=split.strategy, group_by=split.group_by)
    transforms = TransformFactory(cfg)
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
    manager = MetricManager(
        metrics={n: instantiate(m) for n, m in cfg.evaluation.metrics.items()},
        num_classes=dataset.num_classes, dataset_name=cfg.data.name,
        class_names=dict(enumerate(dataset.CLASS_NAMES)), evaluable_classes=None,
        valid_region=transforms.valid_region(),
        excluded_classes=[dataset.CLASS_NAMES.index(n) for n in (cfg.data.get("excluded_classes") or [])],
    )
    acc = JenkeAccumulator(dataset.num_classes)
    hook(manager, acc)
    optimizer = instantiate(cfg.train.optimizer, params=[p for p in model.parameters() if p.requires_grad])
    trainer = Trainer(
        model=model, train_loader=None, val_loader=loaders["val"], optimizer=optimizer, scheduler=None,
        loss_fn=instantiate(cfg.train.loss), scaler=None, metric_manager=manager, cfg=cfg,
        device=device, logger=None,
    )

    out = {"wandb_run_id": checkpoints["best"].get("wandb_run_id")}
    for tag in ("last", "best"):
        model.load_state_dict(checkpoints[tag]["model_state_dict"])
        out[tag] = {"epoch": int(checkpoints[tag]["epoch"])}
        for split_name, dl in loaders.items():
            acc.reset()
            _, metrics, _, _ = trainer.validate(max(out[tag]["epoch"], 1), extra=False, loader=dl,
                                                desc=f"{split_name} {tag}")
            res = acc.compute(list(dataset.CLASS_NAMES))
            res["ours"] = {k: float(metrics[k]) for k in ("dice", "iou", "dice_acc", "iou_acc") if k in metrics}
            out[tag][split_name] = res
            print(f"  {tag:4s} {split_name:4s} jenke dice={res['mean_dice_with_bg']:.4f} "
                  f"iou={res['mean_iou_with_bg']:.4f} | ours dice={res['ours'].get('dice', float('nan')):.4f} "
                  f"dice_acc={res['ours'].get('dice_acc', float('nan')):.4f}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="<checkpoint dir>:<lr>")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    results, failed = {}, False
    for item in args.runs:
        run_dir, lr = item.rsplit(":", 1)
        print(f"=== {run_dir} lr={lr}", flush=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                results[item] = evaluate_run(Path(run_dir), lr, tmp)
        except Exception as error:  # one broken run must not stop the others
            traceback.print_exc()
            results[item] = {"error": str(error)}
            failed = True
        Path(args.out).write_text(json.dumps(results, indent=1))
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
