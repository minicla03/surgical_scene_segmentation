"""Checkpoint directory, W&B name / group / tags of real campaigns (src/engine/run_identity.py).

Names follow ``logging.experiment_name = ${name}_${model.name}`` of configs/config.yaml (the
``logging`` blocks of configs/training/*.yaml are overridden by it: ``_self_`` comes last).
The expected values are the directories that exist on /work for runs already trained or queued:
``resume.auto`` finds a run's checkpoints only if these stay the same. A failure here means
existing runs would no longer find (or would overwrite) their checkpoints.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.engine.run_identity import artifact_base_name, resolve_run_identity

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")
CKPT = "/work/tesi_cmininno/checkpoint"


def _cfg(*overrides: str):
    with initialize_config_dir(config_dir=CONFIGS, version_base=None):
        cfg = compose(config_name="config", overrides=list(overrides))
    OmegaConf.set_struct(cfg, False)
    return cfg


def _identity(*overrides: str):
    return resolve_run_identity(_cfg(*overrides), log=lambda _: None)


CHOLEC_DEJONG = ("dataset=dejong/cholec_seg8k", "training=dejong/cholec_seg8k",
                 "model=baseline/mask2former_r50", "train.optimizer.lr=1e-4", "logging.run_tag=cvA",
                 "data.training_classes=evaluated")
SAR_M2F = ("dataset=baseline/sarrarp50", "training=baseline/sarrarp50", "model=baseline/mask2former",
           "model.name=Mask2Former-Pretrained", "model.pretrained.enabled=true",
           "model.pretrained.source=ade20k", "train.initialization=pretrained",
           "train.optimizer.lr=1e-5", "experiment.seed=42", "experiment.seed_runs=true")


class TestRealCampaigns:
    def test_dejong_cholecseg8k_fold(self):
        ident = _identity(*CHOLEC_DEJONG, "data.split.fold_index=2")
        assert ident.output_dir == f"{CKPT}/cholecseg8k/Mask2Former-R50-deJong/train9cls/cvA/fold2"
        assert ident.name == "cholecseg8k_Mask2Former-R50-deJong_train9cls_cvA_lr1e-4_fold2"
        assert ident.group == "cholecseg8k_Mask2Former-R50-deJong_train9cls_cvA_lr1e-4_cv"
        assert ident.tags == ["train_classes:9", "run:cvA", "kfold", "fold:2"]
        assert ident.kfold and ident.fold_index == 2
        assert ident.training_classes == "evaluated"

    def test_dejong_grammatikopoulou_fixed_split(self):
        ident = _identity(*CHOLEC_DEJONG, "data.split.strategy=fixed",
                          "train.early_stopping.enabled=false")
        assert ident.output_dir == f"{CKPT}/cholecseg8k/Mask2Former-R50-deJong/train9cls/cvA/grammatikopoulou"
        assert ident.name == "cholecseg8k_Mask2Former-R50-deJong_train9cls_cvA_lr1e-4_grammatikopoulou"
        assert ident.group is None
        assert not ident.kfold and ident.fold_index is None

    def test_sarrarp50_mask2former_seed(self):
        ident = _identity(*SAR_M2F)
        assert ident.output_dir == f"{CKPT}/sarrarp50/Mask2Former-Pretrained/seed42"
        assert ident.name == "sarrarp50_Mask2Former-Pretrained_lr1e-5_seed42"
        assert ident.group == "sarrarp50_Mask2Former-Pretrained_lr1e-5_seeds"
        assert ident.tags[-2:] == ["seeds", "seed:42"]

    def test_sarrarp50_umamba_seed(self):
        ident = _identity("dataset=baseline/sarrarp50", "training=baseline/sarrarp50",
                          "model=baseline/u_mamba", "train.optimizer.lr=1e-5", "experiment.seed=43",
                          "experiment.seed_runs=true")
        assert ident.output_dir == f"{CKPT}/sarrarp50/U-Mamba/seed43"
        assert ident.name == "sarrarp50_U-Mamba_lr1e-5_seed43"
        assert ident.group == "sarrarp50_U-Mamba_lr1e-5_seeds"

    def test_cfg_is_not_modified(self):
        cfg = _cfg(*CHOLEC_DEJONG, "data.split.fold_index=1")
        before = OmegaConf.to_container(cfg)
        resolve_run_identity(cfg, log=lambda _: None)
        assert OmegaConf.to_container(cfg) == before


class TestArtifactName:
    def test_kfold_has_fold_not_run_tag(self):
        cfg = _cfg(*CHOLEC_DEJONG, "data.split.fold_index=3")
        assert artifact_base_name(cfg, 1e-4) == "cholecseg8k_Mask2Former-R50-deJong_lr_1e-4_fold3"

    def test_seed_runs_have_seed(self):
        assert artifact_base_name(_cfg(*SAR_M2F), 1e-5) == "sarrarp50_Mask2Former-Pretrained_lr_1e-5_seed42"


class TestInvalidOptions:
    def test_fold_out_of_range(self):
        with pytest.raises(ValueError, match="fold_index"):
            _identity(*CHOLEC_DEJONG, "data.split.fold_index=4")

    def test_seed_runs_with_kfold(self):
        with pytest.raises(ValueError, match="seed_runs"):
            _identity(*CHOLEC_DEJONG, "experiment.seed_runs=true")

    def test_evaluated_classes_need_excluded_classes(self):
        with pytest.raises(ValueError, match="excluded_classes"):
            _identity("dataset=baseline/dsad", "training=baseline/dsad",
                      "+data.training_classes=evaluated")

    def test_unknown_training_classes(self):
        with pytest.raises(ValueError, match="training_classes"):
            _identity(*CHOLEC_DEJONG[:-1], "data.training_classes=some")
