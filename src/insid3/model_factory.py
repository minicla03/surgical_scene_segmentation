"""The only place that builds an INSID3 model.

Always the official ``INSID3`` object (``INSID3_ROOT/models``), around one of two encoders:

- ``encoder=None``: the official DINOv3 hub model, through the official ``build_insid3`` (main campaign);
- a name of ``encoders.ENCODERS``: an encoder of the study behind ``encoders.DenseHub``. Only the encoder
  and the hyperparameters change; positional basis, debiasing, clustering, matching, aggregation and CRF
  are the official code.

``build_model`` is the model of the experiments (masks at the original size, CRF available);
``build_calibration_model`` the one of the COCO-20i jobs (masks at ``image_size``, full basis).
"""
from __future__ import annotations

import contextlib
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch

from src.insid3 import encoders as E
from src.insid3 import paths
from src.insid3.params import Insid3Params

BASES = ("official", "eval")


@lru_cache(maxsize=1)
def import_official() -> dict:
    """The official INSID3 functions (packages ``models`` and ``utils``), importable after this call."""
    root = str(paths.INSID3_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models import build_insid3  # noqa: PLC0415
    from utils.clustering import agglomerative_clustering, compute_cluster_prototypes  # noqa: PLC0415
    from utils.data import build_transform, downsample_mask, load_image, load_mask  # noqa: PLC0415
    return {"build_insid3": build_insid3, "agglomerative_clustering": agglomerative_clustering,
            "compute_cluster_prototypes": compute_cluster_prototypes, "build_transform": build_transform,
            "downsample_mask": downsample_mask, "load_image": load_image, "load_mask": load_mask}


@contextlib.contextmanager
def _cwd(path: Path):
    """The official code resolves the DINOv3 weights as ``pretrain/...`` relative to the working directory."""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def build_model(encoder: str | None = None, params: Insid3Params = Insid3Params(), *, basis: str = "official",
                mask_refiner: str = "crf", device: str = "cuda"):
    """Model of the experiments. Seed torch first: the official DINOv3 basis depends on it.

    ``basis`` (study encoders only): ``official`` builds the positional basis as the official constructor does
    (``encoders.official_basis_mode``); ``eval`` keeps the encoder in eval mode (latency benchmark, whose
    published times were taken this way; the time does not depend on it).
    """
    if basis not in BASES:
        raise ValueError(f"basis must be one of {BASES}, got {basis}")
    if encoder is None:
        official = import_official()
        with _cwd(paths.INSID3_ROOT):
            model = official["build_insid3"](
                model_size=params.model_size, image_size=params.image_size, svd_components=params.svd_components,
                tau=params.tau, merge_threshold=params.merge_threshold, mask_refiner=mask_refiner,
                crf_size=params.crf_size, resize_to_orig_size=True, device=device)
        return model.to(device).eval()
    return _around(E.build_encoder(encoder, device=device), basis, device, image_size=params.image_size,
                   svd_components=params.svd_components, tau=params.tau, merge_threshold=params.merge_threshold,
                   mask_refiner=mask_refiner, crf_size=params.crf_size, resize_to_orig_size=True)


def build_calibration_model(encoder: str, image_size: int = 1024, crf_size: int | None = None, device: str = "cuda"):
    """Model of the COCO-20i jobs: bilinear upsampling, masks at ``image_size`` (``resize_to_orig_size=False``, as
    the official evaluation). The positional basis has all its columns (``svd_components = C``, at most
    min(C, patches)): the grid slices it. With ``crf_size`` the official CRF is initialised too, while
    ``mask_refiner`` stays ``bilinear``: ``predict_mask`` is unchanged and ``FastINSID3.finalize(..., 'crf')``
    gives the CRF masks. Torch is seeded with 0, the seed of the campaign."""
    torch.manual_seed(0)
    enc = E.build_encoder(encoder, device=device)
    model = _around(enc, "official", device, image_size=image_size, svd_components=enc.spec.channels,
                    mask_refiner="bilinear", resize_to_orig_size=False)
    if crf_size is not None:                                # as the constructor does for mask_refiner='crf'
        from utils.refinement import init_crf  # noqa: PLC0415
        model.crf_size = int(crf_size)
        model._crf_size = (model.crf_size, model.crf_size)
        model._crf, model._crf_band_px, model._crf_p_core = init_crf(model.crf_size, device)
    return model


def _around(enc: E.Encoder, basis: str, device: str, **insid3_kwargs):
    import_official()
    from models.insid3 import INSID3  # noqa: PLC0415
    mode = E.official_basis_mode(enc) if basis == "official" else contextlib.nullcontext()
    with _cwd(paths.INSID3_ROOT), mode:
        model = INSID3(encoder=E.DenseHub(enc), device=device, **insid3_kwargs)
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device).eval()
