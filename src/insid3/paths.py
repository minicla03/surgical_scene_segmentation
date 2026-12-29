"""Every location used by the INSID3 code. Defaults are overridable with the environment variables below.

Configuration files refer to them as ``${insid3_path:runs}`` (resolver registered on import).
"""
from __future__ import annotations

import os
from pathlib import Path

from omegaconf import OmegaConf


def _path(variable: str, default: str | Path) -> Path:
    return Path(os.environ.get(variable, default))


REPO_ROOT = Path(__file__).resolve().parents[2]

# code and weights of others
INSID3_ROOT = _path("INSID3_ROOT", "/homes/cmininno/tesi/INSID3")                 # official repository, never modified
FORIS_ROOT = _path("FORIS_ROOT", "/homes/cmininno/tesi/FoRIS")                    # official repository, never modified
DINOV3_HUB = _path("DINOV3_HUB", Path.home() / ".cache/torch/hub/facebookresearch_dinov3_main")
ENCODER_WEIGHTS = _path("INSID3_ENCODER_WEIGHTS", "/work/tesi_cmininno/pretrained")

# data
COCO_ROOT = _path("INSID3_COCO", "/work/tesi_cmininno/insid3_data/COCO2014")
DATASETS = _path("INSID3_DATASETS", "/work/tesi_cmininno/dataset")

# outputs
WORK = _path("INSID3_WORK", "/work/tesi_cmininno/insid3")
RUNS = WORK / "runs"                        # runner outputs and their evaluations
MANIFESTS = WORK / "manifests"              # reference draws, N = 1, 2, 4, 8, 16
MANIFESTS_N5 = WORK / "manifests_n5"        # the same draws with N = 5 added
CACHE = WORK / "cache"
CALIBRATION = WORK / "calibration"
COCO_VAL = WORK / "coco_val"
ANALYSIS = WORK / "analysis"
BASELINES = WORK / "baselines"              # supervised baselines re-evaluated on the same test frames
PIPELINE_TRACE = WORK / "pipeline_trace"
FEATURE_SPACE = WORK / "feature_space"
FORIS_RUNS = WORK / "foris/runs"            # FoRIS (src/foris), same format as RUNS
FORIS_MANIFESTS = WORK / "foris/manifests"  # one folder per target video: random + INCISE references
INCISE_MANIFESTS = WORK / "reference_selection/manifests_test"
REPORTS = _path("INSID3_REPORTS", "/homes/cmininno/tesi/insid3_confronto")        # thesis tables and figures

OmegaConf.register_new_resolver("insid3_path", lambda name: str(globals()[name.upper()]), replace=True)
