"""The only place that builds the official FoRIS model (``FORIS_ROOT``, never modified).

The official ``build_foris`` with its default parameters. The only thing replaced is ``models._build_encoder``: the
repository hard-codes the authors' paths of the DINOv3 code and weights; ours are the same hub model and weights.
FoRIS and INSID3 both call their packages ``models`` and ``utils``: one process can hold only one of the two.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import torch

from src.insid3 import paths

WEIGHTS = "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"          # the file named by the official models/__init__.py
CODE_FILES = ("models/foris.py", "models/__init__.py", "utils/data.py", "utils/clustering.py", "utils/refinement.py")


@lru_cache(maxsize=1)
def import_official():
    """The official modules ``models`` and ``models.foris``."""
    root = str(paths.FORIS_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    import models  # noqa: PLC0415
    import models.foris  # noqa: PLC0415
    if Path(models.__file__).resolve().parent != (paths.FORIS_ROOT / "models").resolve():
        raise RuntimeError(f"package `models` is {models.__file__}, not FoRIS: INSID3 was imported in this process")
    return models


def build_encoder(model_size: str = "large"):
    if model_size != "large":
        raise ValueError("only DINOv3-L, the encoder of the paper")
    return torch.hub.load(str(paths.DINOV3_HUB), "dinov3_vitl16", source="local",
                          weights=str(paths.INSID3_ROOT / "pretrain" / WEIGHTS))


def build_model(mask_refiner: str = "crf"):
    """Official defaults; ``resize_to_orig_size=True`` (the official default) gives masks at the frame size."""
    models = import_official()
    models._build_encoder = build_encoder
    return models.build_foris(mask_refiner=mask_refiner).eval()
