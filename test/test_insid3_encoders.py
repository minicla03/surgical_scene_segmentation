"""Encoders of the INSID3 encoder study (src/insid3/encoders.py), on CPU without the real weights."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.insid3.encoders import (ENCODERS, Encoder, EncoderSpec, debias, encode, lemonfm_feature_state_dict,
                                 official_basis_mode, positional_basis, surgenetxl_state_dict)


def test_registry_has_every_encoder_and_two_lemon_stages():
    assert sorted(ENCODERS) == sorted([f"{f}_{s}" for f in ("dinov3", "surgenetxl") for s in "sbl"]
                                      + ["lemonfm_s3", "lemonfm_s4", "surge_h"])
    assert ENCODERS["lemonfm_s3"].stride == 16 and ENCODERS["lemonfm_s4"].stride == 32
    assert {ENCODERS[f"dinov3_{s}"].channels for s in "sbl"} == {384, 768, 1024}


def test_surgenetxl_layer_scale_names_are_renamed():
    state = {"blocks.0.gamma_1": torch.ones(2), "blocks.0.gamma_2": torch.zeros(2), "norm.weight": torch.ones(2)}
    out = surgenetxl_state_dict(state)
    assert set(out) == {"blocks.0.ls1.gamma", "blocks.0.ls2.gamma", "norm.weight"}


def test_lemonfm_keeps_only_backbone_features():
    ckpt = {"teacher": {"backbone.features.0.0.weight": torch.ones(1), "backbone.classifier.2.weight": torch.ones(1),
                        "head.mlp.0.weight": torch.ones(1)}, "args": None}
    assert list(lemonfm_feature_state_dict(ckpt)) == ["0.0.weight"]
    with pytest.raises(ValueError):
        lemonfm_feature_state_dict({"teacher": {"head.w": torch.ones(1)}})


@pytest.mark.parametrize("stage,stride,channels", [("s3", 16, 384), ("s4", 32, 768)])
def test_convnext_stages_give_stride_16_and_32(stage, stride, channels):
    net = torchvision.models.convnext_tiny().features     # same layout as convnext_large, smaller widths
    enc = Encoder(EncoderSpec("t", "lemonfm", stage, stride, channels, weights=None), net)
    out = enc(torch.randn(1, 3, 128, 128))
    assert out.shape == (1, channels, 128 // stride, 128 // stride)


def _insid3_debias(fmaps_norm, basis):           # INSID3._debias_features, (B, T, C, H, W) layout
    b, t, c, h, w = fmaps_norm.shape
    x = fmaps_norm.reshape(b * t, c, h * w)
    p_perp = torch.eye(c) - basis @ basis.T
    return F.normalize(torch.matmul(p_perp.unsqueeze(0), x).reshape(b, t, c, h, w), p=2, dim=2)


def test_debias_matches_insid3():
    feats = F.normalize(torch.randn(2, 16, 5, 5), dim=1)
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    ours = debias(feats, q, rank=6)
    ref = _insid3_debias(feats.unsqueeze(0), q[:, :6])[0]
    assert torch.allclose(ours, ref, atol=1e-6)
    assert torch.equal(debias(feats, q, rank=0), feats)
    with pytest.raises(ValueError):
        debias(feats, q, rank=16)


class _Conv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=4, stride=4)

    def get_intermediate_layers(self, x, n=1, reshape=True):  # noqa: ARG002
        return (self.conv(x),)


def test_positional_basis_is_orthonormal_and_follows_insid3():
    enc = Encoder(EncoderSpec("t", "dinov3", "s", 4, 8, weights=None), _Conv())
    u = positional_basis(enc, image_size=32, device="cpu")
    assert u.shape == (8, 8)
    assert torch.allclose(u.T @ u, torch.eye(8), atol=1e-5)
    # INSID3: normalised zero image, L2 over channels, centred, SVD
    x = (torch.zeros(1, 3, 32, 32) - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) \
        / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    e = F.normalize(enc.net.conv(x), dim=1)[0].reshape(8, -1)
    ref, _, _ = torch.linalg.svd(e - e.mean(1, keepdim=True), full_matrices=False)
    assert torch.allclose(u[:, :3] @ u[:, :3].T, ref[:, :3] @ ref[:, :3].T, atol=1e-5)


def test_encode_is_unit_norm_over_channels():
    enc = Encoder(EncoderSpec("t", "dinov3", "s", 4, 8, weights=None), _Conv())
    out = encode(enc, torch.randn(2, 3, 16, 16))
    assert torch.allclose(out.norm(dim=1), torch.ones(2, 4, 4), atol=1e-5)


@pytest.mark.skipif(not ENCODERS["surgenetxl_s"].weights.exists(), reason="SurgeNetXL weights not available")
def test_surgenetxl_small_loads_strictly_on_cpu():
    from src.insid3.encoders import build_encoder
    enc = build_encoder("surgenetxl_s", device="cpu")
    assert enc.net.n_storage_tokens == 0
    out = enc(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 384, 4, 4)


def test_surge_h_has_exactly_the_tensors_of_its_checkpoint():
    """Names and shapes against the header of the weights, without allocating the model."""
    from safetensors import safe_open
    from src.insid3 import encoders as E
    spec = ENCODERS["surge_h"]
    if not spec.weights.exists():
        pytest.skip("SURGE weights not available")
    with safe_open(spec.weights, framework="pt") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
        with pytest.MonkeyPatch.context() as mp, torch.device("meta"):
            mp.setattr(E, "load_checkpoint", lambda path: {k: torch.empty(v) for k, v in shapes.items()})
            net = E.FAMILIES[spec.family].build(spec)
    assert {k: tuple(v.shape) for k, v in net.state_dict().items()} == shapes
    assert net.n_storage_tokens == 4 and net.embed_dim == spec.channels


@pytest.mark.parametrize("family,train", [("dinov3", True), ("surgenetxl", False), ("surge", False), ("lemonfm", False)])
def test_official_basis_mode_is_train_only_for_dinov3_and_restores_eval(family, train):
    enc = Encoder(EncoderSpec("t", family, "s", 4, 8, weights=None), _Conv())
    assert not enc.net.training
    with official_basis_mode(enc):
        assert enc.net.training is train and enc.net.conv.training is train
    assert not enc.net.training and not enc.net.conv.training
    with pytest.raises(RuntimeError), official_basis_mode(enc):
        raise RuntimeError
    assert not enc.net.training


def test_finished_calibration_ignores_the_old_dinov3_basis(tmp_path):
    import json
    from src.insid3 import calibration as C

    def run(encoder, name, **extra):
        d = tmp_path / encoder / name
        d.mkdir(parents=True)
        (d / "DONE").write_text("{}")
        (d / "fingerprint.json").write_text(json.dumps({"grid": C.GRIDS["ext"].describe(), **extra}))
        return d

    run("dinov3_s", "old")
    with pytest.raises(RuntimeError):
        C.finished_calibration(tmp_path, "dinov3_s", "ext")
    new = run("dinov3_s", "new", positional_basis="train_mode_seed0")
    assert C.finished_calibration(tmp_path, "dinov3_s", "ext") == new
    old = run("surgenetxl_s", "old")                       # runs without the field stay valid for the others
    assert C.finished_calibration(tmp_path, "surgenetxl_s", "ext") == old
