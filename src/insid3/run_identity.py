"""Identity of the INSID3 runs: names, fingerprints and run directories.

A run directory is ``<root>/<name>/<fingerprint id>``. The fingerprint holds everything that determines the
results (configuration, manifest, code hashes, GPU model): a rerun with the same fingerprint resumes, any
other gets a new directory, and outputs of two configurations are never mixed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from src.insid3 import paths
from src.insid3.bookkeeping import atomic_write_text, fingerprint_id, git_commit, jsonable, sha256_file
from src.insid3.paths import REPO_ROOT

RUNNER_VERSION = 2   # 2: INSID3 diagnostics and composition conflicts

# Files whose content determines the results: their hash is part of the fingerprint.
_MODEL_CODE = ("src/insid3/fast.py", "src/insid3/model_factory.py", "src/insid3/params.py")
_COCO_CODE = _MODEL_CODE + ("src/insid3/encoders.py", "src/insid3/calibration.py", "src/insid3/episodes.py")
CODE_FILES = {
    "experiment": _MODEL_CODE + ("src/insid3/probe.py", "src/insid3/compose.py", "src/insid3/masks.py",
                                 "src/insid3/protocols.py", "src/insid3/references.py", "src/insid3/runner.py"),
    "encoder": ("src/insid3/encoders.py",),
    "calibration": _COCO_CODE,
    "coco_val": _COCO_CODE + ("src/insid3/coco_benchmark.py", "insid3_coco_eval.py"),
}
INSID3_CODE_FILES = ("models/insid3.py", "models/__init__.py", "utils/data.py", "utils/clustering.py")

# Keys of configs/insid3/experiment.yaml that do not change the results
NOT_IN_FINGERPRINT = ("stop_after", "out_root", "manifest_dir", "encode_batch", "wandb")


def sanitize_id(text: str) -> str:
    """``text`` with every character W&B refuses in an id replaced by ``-``."""
    return re.sub(r"[^A-Za-z0-9_-]", "-", text)


def run_name(cfg: Mapping[str, Any]) -> str:
    """``<dataset>_<split>_<eval_split>[_<encoder>][_<tag>]`` (configuration or ``fingerprint["config"]``)."""
    parts = [cfg["dataset"], cfg["split"], cfg["eval_split"], cfg.get("encoder"), cfg.get("tag")]
    return "_".join(str(p) for p in parts if p)


def flat_name(key: str) -> str:
    """File name of a frame id, a cell or a probe (``/`` -> ``__``)."""
    return key.replace("/", "__")


def target_file(run_dir: Path, frame_id: str) -> Path:
    return Path(run_dir) / "targets" / (flat_name(frame_id) + ".npz")


def probe_file(run_dir: Path, key: str) -> Path:
    return Path(run_dir) / "probes" / (flat_name(key) + ".pt")


def code_hashes(tool: str) -> dict[str, str]:
    return {f: sha256_file(REPO_ROOT / f) for f in CODE_FILES[tool]}


def official_code_hashes() -> dict[str, str]:
    root = paths.INSID3_ROOT
    return {f"INSID3/{f}": sha256_file(root / f) for f in INSID3_CODE_FILES if (root / f).exists()}


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def environment() -> dict[str, str]:
    """The official INSID3 output changes with the GPU model (bf16/TF32 kernels; check_fast_equivalence on A40
    vs L40S, 2026-12-07): a run never mixes GPU models, a resume on another model gets a new directory."""
    return {"torch": torch.__version__, "gpu": gpu_name()}


def experiment_fingerprint(config: Mapping[str, Any], context, manifest_path: Path, encoder_config=None) -> dict:
    """Fingerprint of ``insid3_experiment.py``. ``config``: the resolved configuration; ``context``:
    ``BenchmarkContext``; ``encoder_config``: the encoder preset of the encoder study, if any."""
    fingerprint = {
        "runner_version": RUNNER_VERSION, "config": {k: v for k, v in config.items() if k not in NOT_IN_FINGERPRINT},
        "manifest_sha256": sha256_file(manifest_path), "insid3_commit": git_commit(paths.INSID3_ROOT),
        "code": {**code_hashes("experiment"), **official_code_hashes()},
        "split_kwargs": jsonable(context.split_kwargs), "metric_size": context.metric_size,
        "excluded_classes": sorted(context.excluded), **environment(),
    }
    if encoder_config is not None:
        from src.insid3.encoders import ENCODERS  # noqa: PLC0415
        spec = ENCODERS[str(config["encoder"])]
        fingerprint["encoder"] = {"spec": spec.describe(), "weights_bytes": spec.weights.stat().st_size,
                                  "config": dict(encoder_config), "code": code_hashes("encoder")}
    return fingerprint


def coco_fingerprint(tool: str, config: Mapping[str, Any], not_in_fingerprint, spec, grid, **extra: Any) -> dict:
    """Fingerprint of the COCO-20i jobs (``tool``: ``calibration`` or ``coco_val``)."""
    from src.insid3.encoders import basis_mode  # noqa: PLC0415
    return {"config": {k: v for k, v in config.items() if k not in not_in_fingerprint}, "grid": grid.describe(),
            "encoder": spec.describe(), "positional_basis": basis_mode(spec),
            "weights_bytes": spec.weights.stat().st_size, "code": code_hashes(tool),
            "insid3_code": official_code_hashes(), **environment(), **extra}


class RunDirectory:
    """One output directory, bound to a fingerprint."""

    def __init__(self, path: Path, fingerprint: dict[str, Any]) -> None:
        self.path = Path(path)
        self.fingerprint = fingerprint
        self.fp_id = fingerprint_id(fingerprint)

    @classmethod
    def under(cls, root: Path, name: str, fingerprint: dict[str, Any]) -> "RunDirectory":
        return cls(Path(root) / name / fingerprint_id(fingerprint), fingerprint)

    def prepare(self, *subdirectories: str) -> None:
        for sub in subdirectories or (".",):
            (self.path / sub).mkdir(parents=True, exist_ok=True)
        self.write_once("fingerprint.json", json.dumps(self.fingerprint, indent=1, sort_keys=True, default=str),
                        "holds another configuration: refusing to mix outputs. Use a new run directory.")

    def write_once(self, name: str, text: str, message: str) -> None:
        """Write a JSON file, or check that the existing one has the same content."""
        path = self.path / name
        if not path.exists():
            atomic_write_text(path, text)
        elif json.loads(path.read_text()) != json.loads(text):
            raise RuntimeError(f"{path} {message}")

    def has(self, path: Path) -> bool:
        """True if the output file exists; a file written with another fingerprint stops the run."""
        if not path.exists():
            return False
        with np.load(path) as data:
            if str(data["fingerprint_id"]) != self.fp_id:
                raise RuntimeError(f"{path} was written by another configuration")
        return True

    @property
    def done(self) -> bool:
        return (self.path / "DONE").exists()

    def mark_done(self, **info: Any) -> None:
        atomic_write_text(self.path / "DONE", json.dumps({**info, "fingerprint_id": self.fp_id}))
