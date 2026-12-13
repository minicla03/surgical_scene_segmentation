"""Frozen encoders of the INSID3 encoder study (design doc, section 10).

Every encoder maps a batch of images, normalised with the ImageNet mean / std and resized to a
square ``image_size`` (``utils.data.build_transform`` of INSID3), to a dense feature map
(B, C, h, w). The INSID3 steps that follow (L2 normalisation, positional debiasing, clustering)
are the same for every encoder.

- ``dinov3_{s,b,l}``: Meta DINOv3 ViT/16 (LVD-1689M), built by the DINOv3 hub code exactly as
  INSID3 builds it (``models/__init__.py``); last layer through ``get_intermediate_layers(n=1)``.
- ``surgenetxl_{s,b,l}``: DINOv3-style ViT/16 trained from scratch on SurgeNetXL (de Jong et al.,
  MIDL 2026). Architecture from the authors' training config (``dinov3_configs/config_dinov3_vit*.yaml``):
  no register tokens, ``mask_k_bias`` off, LayerNorm, RoPE in bf16 without coordinate rescaling.
  The checkpoint names layer scales ``gamma_1`` / ``gamma_2``; they are renamed to ``ls1.gamma`` /
  ``ls2.gamma`` and loaded with ``strict=True``. (The authors' timm loader builds a model with 4
  register tokens and loads with ``strict=False``, leaving the registers random: not used here.)
- ``lemonfm_s3`` / ``lemonfm_s4``: LemonFM, a torchvision ConvNeXt-Large trained with DINO on
  LEMON. The checkpoint's ``teacher`` weights, ``backbone.`` prefix removed. Dense maps are the
  outputs of stage 3 (stride 16, 768 channels) and stage 4 (stride 32, 1536 channels) of
  ``net.features``; no normalisation is added (torchvision applies its final LayerNorm only after
  global pooling).

Mixed precision follows ``INSID3._extract_features``: bf16 autocast on CUDA. The positional basis is
estimated as ``INSID3._build_positional_basis`` does (a constant image, fp32, SVD) for any encoder.
"""
from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DINOV3_HUB = Path(os.environ.get("DINOV3_HUB", Path.home() / ".cache/torch/hub/facebookresearch_dinov3_main"))
INSID3_ROOT = Path(os.environ.get("INSID3_ROOT", "/homes/cmininno/tesi/INSID3"))
PRETRAINED = Path(os.environ.get("INSID3_ENCODER_WEIGHTS", "/work/tesi_cmininno/pretrained"))

_VIT = {"s": dict(embed_dim=384, depth=12, num_heads=6),
        "b": dict(embed_dim=768, depth=12, num_heads=12),
        "l": dict(embed_dim=1024, depth=24, num_heads=16)}
_META_HUB = {"s": "dinov3_vits16", "b": "dinov3_vitb16", "l": "dinov3_vitl16"}
_META_FILE = {"s": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
              "b": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
              "l": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"}


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    family: str          # dinov3 | surgenetxl | lemonfm
    size: str            # s | b | l (ViT) or the ConvNeXt stage (s3 | s4)
    stride: int
    channels: int
    weights: Path

    def describe(self) -> dict:
        return {"name": self.name, "family": self.family, "size": self.size, "stride": self.stride,
                "channels": self.channels, "weights": str(self.weights)}


def _specs() -> dict[str, EncoderSpec]:
    out = {}
    for s in "sbl":
        c = _VIT[s]["embed_dim"]
        out[f"dinov3_{s}"] = EncoderSpec(f"dinov3_{s}", "dinov3", s, 16, c, INSID3_ROOT / "pretrain" / _META_FILE[s])
        out[f"surgenetxl_{s}"] = EncoderSpec(f"surgenetxl_{s}", "surgenetxl", s, 16, c,
                                             PRETRAINED / "surgenetxl_dinov3" / f"DINOv3_ViT{s}16_size336_SurgeNetXL.pth")
    lemon = PRETRAINED / "lemonfm" / "lemonfm.pth"
    out["lemonfm_s3"] = EncoderSpec("lemonfm_s3", "lemonfm", "s3", 16, 768, lemon)
    out["lemonfm_s4"] = EncoderSpec("lemonfm_s4", "lemonfm", "s4", 32, 1536, lemon)
    return out


ENCODERS = _specs()


# ------------------------------------------------------------------------------- state dicts
def load_checkpoint(path: Path) -> dict:
    """``torch.load`` with ``weights_only=True``; DINO checkpoints may also hold an ``argparse.Namespace``."""
    import argparse  # noqa: PLC0415
    with torch.serialization.safe_globals([argparse.Namespace]):
        return torch.load(path, map_location="cpu", weights_only=True)


def surgenetxl_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """SurgeNetXL-DINOv3 checkpoint -> DinoVisionTransformer keys (layer-scale names)."""
    out = {}
    for k, v in state.items():
        k = k.replace(".gamma_1", ".ls1.gamma").replace(".gamma_2", ".ls2.gamma")
        out[k] = v
    return out


def lemonfm_feature_state_dict(checkpoint: dict) -> dict[str, torch.Tensor]:
    """``features.*`` weights of the LemonFM teacher, keys relative to ``net.features``."""
    teacher = checkpoint["teacher"]
    backbone = {k[len("backbone."):]: v for k, v in teacher.items() if k.startswith("backbone.")}
    feats = {k[len("features."):]: v for k, v in backbone.items() if k.startswith("features.")}
    if not feats:
        raise ValueError("no backbone.features.* weights in the LemonFM checkpoint")
    return feats


# ------------------------------------------------------------------------------- encoders
class Encoder(nn.Module):
    """Frozen dense encoder: ``forward(x)`` (B, 3, S, S) -> (B, C, S / stride, S / stride)."""

    def __init__(self, spec: EncoderSpec, net: nn.Module) -> None:
        super().__init__()
        self.spec = spec
        self.net = net.eval()
        for p in self.net.parameters():
            p.requires_grad = False

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if self.spec.family == "lemonfm":
            stop = {"s3": 6, "s4": 8}[self.spec.size]   # features[5] = stage 3, features[7] = stage 4
            for layer in list(self.net)[:stop]:
                x = layer(x)
            return x
        return self.net.get_intermediate_layers(x, n=1, reshape=True)[0]

    @torch.no_grad()
    def forward(self, x: torch.Tensor, autocast: bool = True) -> torch.Tensor:
        if autocast and x.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return self._features(x)
        return self._features(x)


class DenseHub(nn.Module):
    """Gives any ``Encoder`` the ``get_intermediate_layers(x, n=1, reshape=True)`` call that the official
    ``INSID3`` uses (``_extract_features``, ``_build_positional_basis``)."""

    def __init__(self, encoder: Encoder) -> None:
        super().__init__()
        self.enc = encoder

    def get_intermediate_layers(self, x, n=1, reshape=True):  # noqa: ARG002
        return (self.enc._features(x),)


# How the positional basis of the DINOv3 encoders is built; recorded in the calibration fingerprints, so that
# the calibrations made before 2026-12-13 (basis in eval mode, not the official one) are never selected.
DINOV3_BASIS = "train_mode_seed0"


def basis_mode(spec: EncoderSpec) -> str:
    """Identifier of the positional basis of an encoder (see ``official_basis_mode``)."""
    return DINOV3_BASIS if spec.family == "dinov3" else "eval_mode"


@contextlib.contextmanager
def official_basis_mode(encoder: Encoder):
    """Mode of the encoder while the ``INSID3`` constructor builds the positional basis.

    The official code builds the basis in the constructor, on the hub model still in train mode (``.eval()``
    comes later). The Meta DINOv3 models then rescale the RoPE coordinates at random
    (``pos_embed_rope_rescale_coords=2``), so the basis depends on the torch seed and differs from the eval
    one: the masks change (jobs 256760, 258505). Reproduced for DINOv3 only: SurgeNetXL has no coordinate
    augmentation, and the ConvNeXt of LemonFM would apply stochastic depth, which is not part of INSID3.
    Seed torch before building the encoder."""
    train = encoder.spec.family == "dinov3"
    if train:
        encoder.net.train()
    try:
        yield
    finally:
        encoder.net.eval()


def _dinov3_module():
    root = str(DINOV3_HUB)
    if root not in sys.path:
        sys.path.insert(0, root)
    from dinov3.models.vision_transformer import DinoVisionTransformer  # noqa: PLC0415
    return DinoVisionTransformer


def build_encoder(name: str, device: str = "cuda") -> Encoder:
    spec = ENCODERS[name]
    if not spec.weights.exists():
        raise FileNotFoundError(spec.weights)
    if spec.family == "dinov3":
        # as INSID3 (models/__init__.py), from the local copy of the hub repository
        net = torch.hub.load(str(DINOV3_HUB), _META_HUB[spec.size], source="local", weights=str(spec.weights))
    elif spec.family == "surgenetxl":
        vit = _dinov3_module()
        net = vit(img_size=336, patch_size=16, in_chans=3, ffn_ratio=4.0, qkv_bias=True, proj_bias=True,
                  ffn_bias=True, layerscale_init=1.0e-5, norm_layer="layernorm", ffn_layer="mlp",
                  n_storage_tokens=0, mask_k_bias=False, pos_embed_rope_base=100.0,
                  pos_embed_rope_normalize_coords="separate", pos_embed_rope_rescale_coords=None,
                  pos_embed_rope_dtype="bf16", **_VIT[spec.size])
        state = load_checkpoint(spec.weights)
        net.load_state_dict(surgenetxl_state_dict(state), strict=True)
    elif spec.family == "lemonfm":
        import torchvision  # noqa: PLC0415
        convnext = torchvision.models.convnext_large()
        state = load_checkpoint(spec.weights)
        convnext.features.load_state_dict(lemonfm_feature_state_dict(state), strict=True)
        net = convnext.features
    else:
        raise ValueError(spec.family)
    return Encoder(spec, net).to(device)


# ------------------------------------------------------------------------------- INSID3 steps
@torch.no_grad()
def encode(encoder: Encoder, images: torch.Tensor) -> torch.Tensor:
    """(B, 3, S, S) -> (B, C, h, w) L2-normalised features (``fmaps_norm`` of INSID3)."""
    return F.normalize(encoder(images), p=2, dim=1)


@torch.no_grad()
def positional_basis(encoder: Encoder, image_size: int, device: str = "cuda") -> torch.Tensor:
    """Full left singular basis (C, min(C, h*w)) of the features of a constant image.

    ``INSID3._build_positional_basis``: zero image normalised with the ImageNet statistics, fp32
    features, L2 normalisation over channels, centring, SVD. Debiasing with rank s uses ``[:, :s]``.
    Encoder in its current (eval) mode: for DINOv3 the official basis is the one of ``official_basis_mode``.
    """
    x = torch.zeros(1, 3, image_size, image_size, device=device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    feats = F.normalize(encoder(((x - mean) / std).float(), autocast=False).float(), p=2, dim=1)
    e = feats[0].reshape(feats.shape[1], -1)
    e = e - e.mean(dim=1, keepdim=True)
    u, _, _ = torch.linalg.svd(e, full_matrices=False)
    return u


def debias(feats_norm: torch.Tensor, basis: torch.Tensor, rank: int) -> torch.Tensor:
    """``INSID3._debias_features`` on (B, C, h, w) features with the first ``rank`` directions."""
    b, c, h, w = feats_norm.shape
    if rank <= 0:
        return feats_norm
    if rank >= c:
        raise ValueError(f"rank {rank} removes the whole {c}-channel space")
    q = basis[:, :rank].to(device=feats_norm.device, dtype=feats_norm.dtype)
    p_perp = torch.eye(c, device=feats_norm.device, dtype=feats_norm.dtype) - q @ q.T
    x = torch.matmul(p_perp.unsqueeze(0), feats_norm.reshape(b, c, h * w)).reshape(b, c, h, w)
    return F.normalize(x, p=2, dim=1)
