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
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine.evaluator import to_native_resolution  # noqa: E402
from src.engine.run_loader import load_run  # noqa: E402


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


def jenke_hook(manager, acc: JenkeAccumulator):
    """Batch hook feeding the accumulator with the class maps the metrics see: padding cropped
    at the model input size, nothing cropped at the native size (evaluation.native_resolution)."""

    def hook(predictions, masks, batch) -> None:
        if "mask_native" in batch:
            targets = batch["mask_native"].to(predictions.device).long()
            targets = targets.unsqueeze(1) if targets.ndim == 3 else targets
            p = manager.class_map(to_native_resolution(predictions, targets.shape[-2:],
                                                       manager.valid_region))
            t = manager.class_map(targets)
        else:
            p, t = manager.class_map(predictions), manager.class_map(masks)
            if manager.valid_region is not None:
                p, t = manager.valid_region.crop(p), manager.valid_region.crop(t)
        acc.add(p, t)

    return hook


def evaluate_run(run_dir: Path, lr: str) -> dict:
    run = load_run(run_dir, lr, tags=("last", "best"))
    manager = run.metric_manager()
    acc = JenkeAccumulator(run.dataset.num_classes)
    evaluator = run.evaluator(manager)
    loaders = {"val": run.loader("val"), "test": run.loader("test")}

    out = {"wandb_run_id": run.checkpoint("best").get("wandb_run_id")}
    for tag in ("last", "best"):
        checkpoint = run.load_weights(tag)
        out[tag] = {"epoch": int(checkpoint["epoch"])}
        for split_name, dl in loaders.items():
            acc.reset()
            _, metrics, _, _ = evaluator.evaluate(dl, extra=False, desc=f"{split_name} {tag}",
                                                  batch_hook=jenke_hook(manager, acc))
            res = acc.compute(run.class_names)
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
            results[item] = evaluate_run(Path(run_dir), lr)
        except Exception as error:  # one broken run must not stop the others
            traceback.print_exc()
            results[item] = {"error": str(error)}
            failed = True
        Path(args.out).write_text(json.dumps(results, indent=1))
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
