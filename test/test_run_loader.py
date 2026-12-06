"""load_run / Evaluator: a checkpoint re-evaluated without a Trainer gives the Trainer's metrics."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.datasets.transformation.factory import TransformFactory
from src.datasets.transformation.transform_dataset import TransformDataset
from src.engine.builders import build_metric_manager
from src.engine.run_loader import find_checkpoints, load_run
from src.engine.trainer import Trainer
from src.utils.checkpoint import atomic_torch_save
from test.test_resume import TinySegNet

NUM_CLASSES = 4


class FakeSplitDataset(torch.utils.data.Dataset):
    """12 frames of 4 videos with an official split: videos 0-1 train, 2 val, 3 test."""

    CLASS_NAMES = ["background", "a", "b", "c"]

    def __init__(self, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.images = torch.rand(12, 16, 16, 3, generator=gen) * 255
        self.masks = torch.randint(0, NUM_CLASSES, (12, 16, 16), generator=gen)
        self.samples = [{"video": f"v{i // 3}"} for i in range(12)]

    @property
    def num_classes(self) -> int:
        return len(self.CLASS_NAMES)

    def __len__(self) -> int:
        return 12

    def __getitem__(self, index: int) -> dict:
        return {"image": self.images[index].numpy(), "mask": self.masks[index].numpy()}

    def create_split(self, strategy: str, group_by: str = "video"):
        assert strategy == "official"
        return Subset(self, list(range(6))), Subset(self, [6, 7, 8]), Subset(self, [9, 10, 11])


def _cfg(tmp_path: Path):
    return OmegaConf.create({
        "experiment": {"seed": 7},
        "output_dir": str(tmp_path),
        "data": {
            "name": "fake", "num_classes": NUM_CLASSES, "excluded_classes": None,
            "dataset": {"_target_": "test.test_run_loader.FakeSplitDataset", "seed": 3},
            "split": {"strategy": "official", "group_by": "video"},
        },
        "preprocessing": {
            "image": {"channel_first": True, "normalize": True, "dtype": "float32"},
            "mask": {"channel_first": True, "dtype": "int64"},
        },
        "model": {"name": "Tiny", "architecture": {
            "_target_": "test.test_resume.TinySegNet", "num_classes": NUM_CLASSES}},
        "train": {
            "batch_size": 2, "num_workers": 0, "precision": "32",
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 1e-3},
            "early_stopping": {"enabled": False, "monitor": "loss", "mode": "min"},
            "loss": {"_target_": "monai.losses.DiceFocalLoss", "include_background": True,
                     "to_onehot_y": True, "softmax": True},
        },
        "evaluation": {"metrics": {
            "dice": {"_target_": "monai.metrics.DiceMetric", "include_background": True,
                     "reduction": "mean"},
        }},
        "checkpoint": {"upload_best_to_wandb": False, "upload_last_to_wandb": False},
        "logging": {"qualitative": {"enabled": False}},
    })


@pytest.fixture
def saved_run(tmp_path):
    cfg = _cfg(tmp_path)
    torch.manual_seed(0)
    weights = {}
    for tag in ("last", "best"):
        model = TinySegNet(NUM_CLASSES)
        weights[tag] = model.state_dict()
        atomic_torch_save({"epoch": 3 if tag == "last" else 2, "model_state_dict": model.state_dict(),
                           "config": cfg, "wandb_run_id": "abc"},
                          tmp_path / f"{tag}_fake_Tiny_lr_1e-3.pt")
    return tmp_path, cfg, weights


def test_find_checkpoints_requires_exactly_one(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_checkpoints(tmp_path, "1e-3", ["best"])


def test_load_run_rebuilds_split_and_weights(saved_run):
    run_dir, _, weights = saved_run
    run = load_run(run_dir, "1e-3", tags=("last", "best"), device="cpu")

    assert [list(run.splits[s].indices) for s in ("train", "val", "test")] == \
        [list(range(6)), [6, 7, 8], [9, 10, 11]]
    assert [s["video"] for s in run.samples("test")] == ["v3"] * 3
    assert run.checkpoint("best")["wandb_run_id"] == "abc"

    run.load_weights("last")
    for key, value in weights["last"].items():
        assert torch.equal(run.model.state_dict()[key], value)


def test_configure_changes_the_config_before_building(saved_run):
    run_dir, _, _ = saved_run

    def native(cfg):
        cfg.evaluation.native_resolution = True

    run = load_run(run_dir, "1e-3", tags=("best",), device="cpu", configure=native)
    assert run.transforms.native_resolution()


def test_evaluator_matches_trainer_validate(saved_run, tmp_path):
    """What the re-evaluation scripts did before (a Trainer built only to call validate)."""
    run_dir, cfg, _ = saved_run
    run = load_run(run_dir, "1e-3", tags=("best",), device="cpu")
    run.load_weights("best")
    new = run.evaluator(run.metric_manager()).evaluate(run.loader("test"), extra=False)

    # previous path: same model weights, a Trainer around them
    dataset = FakeSplitDataset(seed=3)
    transforms = TransformFactory(cfg)
    loader = DataLoader(TransformDataset(Subset(dataset, [9, 10, 11]),
                                         transform=transforms.build_test_transform()),
                        batch_size=2, shuffle=False)
    model = TinySegNet(NUM_CLASSES)
    model.load_state_dict(run.checkpoint("best")["model_state_dict"])
    cfg_old = OmegaConf.create(OmegaConf.to_container(cfg))
    cfg_old.output_dir = str(tmp_path / "old")
    from hydra.utils import instantiate
    trainer = Trainer(
        model=model, train_loader=None, val_loader=loader,
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-3), scheduler=None,
        loss_fn=instantiate(cfg.train.loss), scaler=None,
        metric_manager=build_metric_manager(cfg, dataset, transforms),
        cfg=cfg_old, device=torch.device("cpu"),
    )
    old = trainer.validate(1, extra=False, loader=loader)

    assert new[0] == pytest.approx(old[0])
    assert new[1] == pytest.approx(old[1], nan_ok=True)
    assert new[2] == pytest.approx(old[2], nan_ok=True)


def test_batch_hook_sees_every_batch(saved_run):
    run_dir, _, _ = saved_run
    run = load_run(run_dir, "1e-3", tags=("best",), device="cpu")
    seen = []
    run.evaluator(run.metric_manager()).evaluate(
        run.loader("val"), extra=False,
        batch_hook=lambda predictions, masks, batch: seen.append(tuple(predictions.shape)),
    )
    assert seen == [(2, NUM_CLASSES, 16, 16), (1, NUM_CLASSES, 16, 16)]
