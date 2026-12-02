"""Test-only pass of finished runs: add the test qualitative tables and confusion matrices to
their ORIGINAL W&B run. No training, no checkpoint is written, no logged metric is changed.

Everything (model, transforms, split, W&B run id) comes from the configuration stored inside the
checkpoint. For each run the LAST and BEST weights are evaluated on the test set and the
recomputed metrics are compared with the ones the run logged: if they differ by more than
--tolerance, nothing is uploaded for that run.

    python scripts/log_test_qualitatives.py [--no-upload] <run dir>:<lr> ...
    e.g.  .../checkpoint/dsad/U-Net/seed42:1e-3
"""
import argparse
import sys
import tempfile
import traceback
from pathlib import Path

import torch
import wandb
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.transformation.transform_dataset import TransformDataset  # noqa: E402
from src.datasets.transformation.factory import TransformFactory  # noqa: E402
from src.engine.trainer import Trainer  # noqa: E402
from src.metrics.metric_manager import MetricManager  # noqa: E402
from src.utils.wandb_logging import WandbLogger  # noqa: E402
from src.utils.repro import set_seed  # noqa: E402

COMPARED = ("dice", "iou", "dice_acc", "iou_acc")


def evaluate_run(run_dir: Path, lr: str, upload: bool, tolerance: float, tmp: str) -> str:
    paths = {}
    for tag in ("last", "best"):
        found = list(run_dir.glob(f"{tag}_*_lr_{lr}.pt"))
        if len(found) != 1:
            raise FileNotFoundError(f"{run_dir}: expected one {tag}_*_lr_{lr}.pt, found {found}")
        paths[tag] = found[0]
    checkpoints = {t: torch.load(p, map_location="cpu", weights_only=False) for t, p in paths.items()}
    ids = {c["wandb_run_id"] for c in checkpoints.values()}
    if len(ids) != 1 or None in ids:
        raise RuntimeError(f"last/best checkpoints do not belong to one W&B run: {ids}")
    run_id = ids.pop()

    cfg = OmegaConf.create(checkpoints["best"]["config"])
    OmegaConf.set_struct(cfg, False)
    cfg.output_dir = tmp  # Trainer creates this directory: never the checkpoint one
    project, entity = cfg.logging.wandb.project, cfg.logging.wandb.get("entity")
    api = wandb.Api()
    api_path = f"{entity or api.default_entity}/{project}/{run_id}"
    summary = api.run(api_path).summary
    if "qualitative/test_best" in summary.keys() and "qualitative/test_last" in summary.keys():
        return f"{run_id}: already has the test qualitatives, skipped"

    set_seed(cfg.experiment.seed)
    device = torch.device("cuda")
    dataset = instantiate(cfg.data.dataset)
    split = cfg.data.split
    if split.strategy != "official" or split.get("validation") is not None:
        raise NotImplementedError("only the plain official split (DSAD) is supported")
    _, _, test_set = dataset.create_split(strategy=split.strategy, group_by=split.group_by)
    transforms = TransformFactory(cfg)
    loader = DataLoader(
        TransformDataset(test_set, transform=transforms.build_test_transform()),
        batch_size=cfg.train.batch_size, shuffle=False, num_workers=int(cfg.train.num_workers),
        pin_memory=True,
        # as in training: forked workers segfault once CUDA / W&B threads exist
        multiprocessing_context=cfg.train.get("multiprocessing_context", "spawn")
        if int(cfg.train.num_workers) > 0 else None,
    )
    model = instantiate(cfg.model.architecture).to(device)
    excluded = [dataset.CLASS_NAMES.index(n) for n in (cfg.data.get("excluded_classes") or [])]
    manager = MetricManager(
        metrics={n: instantiate(m) for n, m in cfg.evaluation.metrics.items()},
        num_classes=dataset.num_classes,
        dataset_name=cfg.data.name,
        class_names=dict(enumerate(dataset.CLASS_NAMES)),
        evaluable_classes=None,
        valid_region=transforms.valid_region(),
        excluded_classes=excluded,
    )
    optimizer = instantiate(cfg.train.optimizer, params=[p for p in model.parameters() if p.requires_grad])
    trainer = Trainer(
        model=model, train_loader=None, val_loader=loader, optimizer=optimizer, scheduler=None,
        loss_fn=instantiate(cfg.train.loss), scaler=None, metric_manager=manager, cfg=cfg,
        device=device, logger=None,
    )

    batches, mismatches = {}, []
    for tag in ("last", "best"):
        model.load_state_dict(checkpoints[tag]["model_state_dict"])
        _, metrics, _, batches[tag] = trainer.validate(
            max(int(checkpoints[tag]["epoch"]), 1), extra=True, loader=loader, desc=f"test {tag}"
        )
        for name in COMPARED:
            logged = summary.get(f"final/test_{tag}/{name}")
            if logged is None or name not in metrics:
                continue
            diff = abs(float(metrics[name]) - float(logged))
            print(f"  {tag:4s} {name:8s} logged={float(logged):.4f} now={float(metrics[name]):.4f}", flush=True)
            if diff > tolerance:
                mismatches.append(f"{tag}/{name} differs by {diff:.4f}")
        if summary.get(f"final/test_{tag}/dice") is None:
            mismatches.append(f"{tag}: the run logged no test Dice, nothing to compare with")
    if mismatches:
        raise RuntimeError(f"{run_id}: NOT uploaded: " + "; ".join(mismatches))
    if not upload:
        return f"{run_id}: metrics match (no upload requested)"

    # console="off" / no config: the original run's log, config and tags stay as they are
    wandb.init(
        project=project, entity=entity, id=run_id, resume="must",
        settings=wandb.Settings(console="off", disable_code=True),
    )
    try:
        logger = WandbLogger(enabled=True)
        for tag, batch in batches.items():
            logger.log_final_test_artifacts(tag, batch, manager.class_names)
    finally:
        wandb.finish()
    return f"{run_id}: uploaded"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="<checkpoint dir>:<lr>")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.005)
    args = parser.parse_args()

    outcomes = []
    for item in args.runs:
        run_dir, lr = item.rsplit(":", 1)
        print(f"=== {run_dir} lr={lr}", flush=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                outcome = evaluate_run(Path(run_dir), lr, not args.no_upload, args.tolerance, tmp)
        except Exception as error:  # one broken run must not stop the others
            traceback.print_exc()
            outcome = f"FAILED {error}"
        outcomes.append(f"{run_dir} lr={lr} -> {outcome}")
        print(outcomes[-1], flush=True)
    print("\n===== SUMMARY =====\n" + "\n".join(outcomes), flush=True)
    sys.exit(any("FAILED" in o for o in outcomes))


if __name__ == "__main__":
    main()
