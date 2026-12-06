"""create_split_kwargs: the split arguments shared by training and the INSID3 scripts."""
from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.datasets.split_config import allows_no_validation, create_split_kwargs

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _split_cfg(dataset: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=[f"dataset=baseline/{dataset}", f"training=baseline/{dataset}"])
    return cfg.data.split, int(cfg.experiment.seed)


def test_cholecseg8k_kfold_arguments():
    split_cfg, seed = _split_cfg("cholec_seg8k")
    kwargs = create_split_kwargs(split_cfg, seed, fold_index=2)
    assert kwargs["strategy"] == "kfold"
    assert kwargs["group_by"] == "video"
    assert kwargs["fold_index"] == 2
    assert kwargs["n_folds"] == 4
    # split seed, not the training seed: all folds share one partition
    assert kwargs["seed"] == split_cfg.seed
    assert kwargs["inner_validation"] == OmegaConf.to_container(split_cfg.inner_validation, resolve=True)
    assert kwargs["pin_exempt_classes"] == []


def test_kfold_fold_index_defaults_to_config():
    split_cfg, seed = _split_cfg("cholec_seg8k")
    assert create_split_kwargs(split_cfg, seed)["fold_index"] == int(split_cfg.fold_index)


@pytest.mark.parametrize("dataset", ["dsad", "sarrarp50"])
def test_official_split_arguments(dataset):
    split_cfg, seed = _split_cfg(dataset)
    kwargs = create_split_kwargs(split_cfg, seed)
    assert kwargs["strategy"] == "official"
    assert kwargs["group_by"] == "surgery"
    if split_cfg.get("validation") is not None:
        assert kwargs["validation"] == OmegaConf.to_container(split_cfg.validation, resolve=True)
    else:
        assert "validation" not in kwargs
    # kfold-only options never leak into an official split
    assert "fold_index" not in kwargs and "n_folds" not in kwargs


def test_fixed_split_without_validation():
    split_cfg = OmegaConf.create({"strategy": "fixed", "group_by": "video",
                                  "fixed": {"name": "x", "test": [1], "validation": None}})
    assert create_split_kwargs(split_cfg, 0) == {
        "strategy": "fixed", "group_by": "video", "fixed": {"name": "x", "test": [1], "validation": None}}
    assert allows_no_validation(split_cfg)
    assert not allows_no_validation(OmegaConf.create({"strategy": "fixed", "group_by": "video",
                                                      "fixed": {"name": "x", "test": [1]}}))
