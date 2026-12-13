"""INSID3 around one of the encoder-study encoders, for the surgical campaign (design doc section 11).

The default campaign builds the official model with ``fast.build_official_model`` (DINOv3-L from the
official hub). The encoder study builds the same official ``INSID3`` object around ``encoders.DenseHub``,
with the campaign's settings: CRF refinement available, masks at the original size. Only the encoder and
the three hyperparameters change; everything else (positional basis, debiasing, clustering, matching,
aggregation, CRF) is the official code.

The hyperparameters come from ``configs/insid3/encoder/<name>.yaml``, written by
``scripts/insid3/make_encoder_configs.py`` from the encoder's COCO-20i calibration.
"""
from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
ENCODER_CONFIG_DIR = REPO_ROOT / "configs" / "insid3" / "encoder"
CODE_FILES = ("src/insid3/encoder_model.py", "src/insid3/encoders.py")


def basis_columns(channels: int, stride: int, image_size: int) -> int:
    """Columns of the full positional basis: min(channels, patches) of the constant image (``Grid.ranks``)."""
    return min(channels, (image_size // stride) ** 2)


def svd_components(s_frac: float, channels: int, stride: int, image_size: int) -> int:
    """Debiasing rank of a fraction of the basis columns, rounded as in the calibration (``Grid.ranks``)."""
    return int(round(s_frac * basis_columns(channels, stride, image_size)))


def load_encoder_config(name: str):
    path = ENCODER_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path}: no config for encoder {name} (scripts/insid3/make_encoder_configs.py)")
    cfg = OmegaConf.load(path)
    if cfg.name != name:
        raise ValueError(f"{path} is the config of {cfg.name}, not {name}")
    return cfg


def build_encoder_model(name: str, *, image_size: int, svd_components: int, tau: float, merge_threshold: float,
                        crf_size: int, device: str = "cuda"):
    """Official ``INSID3`` around encoder ``name``: as ``fast.build_official_model`` (CRF initialised, masks
    at the original size), with the encoder of the study in place of the official DINOv3 hub model.
    ``svd_components`` = 0 keeps no positional direction (no debiasing), as the official ``U[:, :0]``."""
    from src.insid3 import encoders as E  # noqa: PLC0415
    from src.insid3.fast import _cwd, _import_official, INSID3_ROOT  # noqa: PLC0415
    _import_official()                                   # puts INSID3 on sys.path
    from models.insid3 import INSID3  # noqa: PLC0415
    enc = E.build_encoder(name, device=device)
    with _cwd(INSID3_ROOT), E.official_basis_mode(enc):
        model = INSID3(encoder=E.DenseHub(enc), image_size=image_size, svd_components=svd_components, tau=tau,
                       merge_threshold=merge_threshold, mask_refiner="crf", crf_size=crf_size,
                       resize_to_orig_size=True, device=device)
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device).eval()
