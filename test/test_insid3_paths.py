"""Locations of the INSID3 work: one module, defaults equal to the ones used so far, env overrides."""
from __future__ import annotations

import importlib
from pathlib import Path

from omegaconf import OmegaConf

from src.insid3 import paths


def test_defaults_equal_the_locations_used_so_far(monkeypatch):
    for name in ("INSID3_ROOT", "INSID3_ENCODER_WEIGHTS", "INSID3_WORK", "INSID3_COCO", "INSID3_REPORTS", "DINOV3_HUB"):
        monkeypatch.delenv(name, raising=False)
    p = importlib.reload(paths)
    work = Path("/work/tesi_cmininno/insid3")
    assert p.INSID3_ROOT == Path("/homes/cmininno/tesi/INSID3")
    assert p.ENCODER_WEIGHTS == Path("/work/tesi_cmininno/pretrained")
    assert p.COCO_ROOT == Path("/work/tesi_cmininno/insid3_data/COCO2014")
    assert p.RUNS == work / "runs" and p.MANIFESTS == work / "manifests" and p.MANIFESTS_N5 == work / "manifests_n5"
    assert p.CALIBRATION == work / "calibration" and p.COCO_VAL == work / "coco_val"
    assert p.ANALYSIS == work / "analysis" and p.BASELINES == work / "baselines"
    assert p.REPORTS == Path("/homes/cmininno/tesi/insid3_confronto")


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("INSID3_WORK", str(tmp_path))
    try:
        assert importlib.reload(paths).RUNS == tmp_path / "runs"
    finally:
        monkeypatch.delenv("INSID3_WORK")
        importlib.reload(paths)


def test_config_resolver():
    cfg = OmegaConf.create({"out": "${insid3_path:runs}"})
    assert cfg.out == str(paths.RUNS)
