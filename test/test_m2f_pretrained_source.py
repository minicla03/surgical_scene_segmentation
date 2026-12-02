"""
Pretrained-source selection for Mask2Former (ADE20k full model vs ImageNet backbone only)
and the normalization read from the weights that are actually loaded.

Everything runs offline on tiny checkpoints written to tmp_path.
"""
from __future__ import annotations

import json

import pytest
import torch
from transformers import (
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
    ResNetBackbone,
    ResNetConfig,
    SwinConfig,
    SwinModel,
)

from src.datasets.transformation.factory import TransformFactory
from src.models.mask2former_wrapper import Mask2FormerWrapper
from src.models.pretrained_normalization import resolve_pretrained_normalization

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NUM_LABELS = 5


def _swin_config(embed_dim: int = 16) -> SwinConfig:
    return SwinConfig(
        embed_dim=embed_dim,
        depths=[1, 1, 1, 1],
        num_heads=[1, 1, 1, 1],
        window_size=4,
        image_size=64,
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )


def _write_preprocessor(path, mean, std, rescale_factor=1 / 255):
    cfg = {"image_mean": mean, "image_std": std}
    if rescale_factor is not None:
        cfg["rescale_factor"] = rescale_factor
    (path / "preprocessor_config.json").write_text(json.dumps(cfg))


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    """A tiny 'ADE20k' Mask2Former checkpoint and a tiny 'ImageNet' Swin checkpoint."""
    root = tmp_path_factory.mktemp("ckpts")

    torch.manual_seed(0)
    m2f_cfg = Mask2FormerConfig(
        backbone_config=_swin_config(),
        num_labels=7,  # != NUM_LABELS: the class head must be re-initialised
        feature_size=32,
        mask_feature_size=32,
        hidden_dim=32,
        encoder_feedforward_dim=64,
        encoder_layers=1,
        decoder_layers=2,
        num_attention_heads=2,
        dim_feedforward=64,
        num_queries=10,
    )
    ade = root / "ade"
    Mask2FormerForUniversalSegmentation(m2f_cfg).save_pretrained(ade)
    _write_preprocessor(ade, IMAGENET_MEAN, IMAGENET_STD)

    torch.manual_seed(1)
    imagenet = root / "imagenet"
    SwinModel(_swin_config(), add_pooling_layer=False).save_pretrained(imagenet)
    _write_preprocessor(imagenet, [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], rescale_factor=None)

    torch.manual_seed(2)
    wrong = root / "wrong_swin"
    SwinModel(_swin_config(embed_dim=24), add_pooling_layer=False).save_pretrained(wrong)

    return {"ade": str(ade), "imagenet": str(imagenet), "wrong": str(wrong)}


def _state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


# ---------------------------------------------------------------- weights


class TestPretrainedSource:
    def test_ade20k_loads_the_whole_model(self, ckpts):
        model = Mask2FormerWrapper(
            checkpoint=ckpts["ade"], num_labels=NUM_LABELS, pretrained=True, pretrained_source="ade20k"
        )
        reference = Mask2FormerForUniversalSegmentation.from_pretrained(ckpts["ade"])
        ours = _state(model.model.model.pixel_level_module.decoder)
        theirs = _state(reference.model.pixel_level_module.decoder)
        assert all(torch.equal(ours[k], theirs[k]) for k in theirs)
        assert model.model.config.num_labels == NUM_LABELS

    def test_imagenet_loads_only_the_backbone(self, ckpts):
        model = Mask2FormerWrapper(
            checkpoint=ckpts["ade"],
            num_labels=NUM_LABELS,
            pretrained=True,
            pretrained_source="imagenet",
            backbone_checkpoint=ckpts["imagenet"],
        )
        swin = _state(SwinModel.from_pretrained(ckpts["imagenet"], add_pooling_layer=False))
        encoder = _state(model.model.model.pixel_level_module.encoder)
        backbone_keys = [k for k in encoder if not k.startswith("hidden_states_norms.")]
        assert backbone_keys, "no backbone parameters found"
        for key in backbone_keys:
            assert torch.equal(encoder[key], swin[key]), key

        # The pixel decoder must NOT come from the ADE20k checkpoint.
        reference = Mask2FormerForUniversalSegmentation.from_pretrained(ckpts["ade"])
        ours = _state(model.model.model.pixel_level_module.decoder)
        theirs = _state(reference.model.pixel_level_module.decoder)
        float_keys = [k for k in theirs if theirs[k].is_floating_point() and theirs[k].numel() > 1]
        assert any(not torch.equal(ours[k], theirs[k]) for k in float_keys)

        # Same architecture as the ADE20k checkpoint.
        assert model.model.config.backbone_config.embed_dim == 16
        assert model.model.config.num_queries == 10

    def test_imagenet_rejects_incompatible_backbone(self, ckpts):
        with pytest.raises(ValueError, match="embed_dim"):
            Mask2FormerWrapper(
                checkpoint=ckpts["ade"],
                num_labels=NUM_LABELS,
                pretrained=True,
                pretrained_source="imagenet",
                backbone_checkpoint=ckpts["wrong"],
            )

    def test_imagenet_requires_backbone_checkpoint(self, ckpts):
        with pytest.raises(ValueError, match="backbone_checkpoint"):
            Mask2FormerWrapper(
                checkpoint=ckpts["ade"], num_labels=NUM_LABELS, pretrained=True, pretrained_source="imagenet"
            )

    def test_unknown_source_rejected(self, ckpts):
        with pytest.raises(ValueError, match="pretrained_source"):
            Mask2FormerWrapper(
                checkpoint=ckpts["ade"], num_labels=NUM_LABELS, pretrained=True, pretrained_source="coco"
            )

    def test_freeze_works_with_imagenet_backbone(self, ckpts):
        model = Mask2FormerWrapper(
            checkpoint=ckpts["ade"],
            num_labels=NUM_LABELS,
            pretrained=True,
            pretrained_source="imagenet",
            backbone_checkpoint=ckpts["imagenet"],
            freeze_backbone_stages=4,
        )
        encoder = model.model.model.pixel_level_module.encoder
        assert not any(p.requires_grad for n, p in encoder.named_parameters() if n.startswith("encoder."))

    def test_forward_runs(self, ckpts):
        model = Mask2FormerWrapper(
            checkpoint=ckpts["ade"],
            num_labels=NUM_LABELS,
            pretrained=True,
            pretrained_source="imagenet",
            backbone_checkpoint=ckpts["imagenet"],
        )
        images = torch.randn(2, 3, 64, 64)
        masks = torch.randint(0, NUM_LABELS, (2, 1, 64, 64))
        scores, loss = model(images, masks)
        assert scores.shape == (2, NUM_LABELS, 64, 64)
        assert torch.isfinite(loss)


# ---------------------------------------------------------- normalization


def _pretrained_cfg(ckpts, source, mean=None, std=None, enabled=True):
    return {
        "enabled": enabled,
        "source": source,
        "checkpoint": ckpts["ade"],
        "backbone_checkpoint": ckpts["imagenet"],
        "normalization": {"enabled": True, "mean": mean, "std": std},
    }


class TestPretrainedNormalization:
    def test_ade20k_reads_the_mask2former_processor(self, ckpts):
        mean, std = resolve_pretrained_normalization(_pretrained_cfg(ckpts, "ade20k"))
        assert mean == pytest.approx(IMAGENET_MEAN)
        assert std == pytest.approx(IMAGENET_STD)

    def test_imagenet_reads_the_backbone_processor(self, ckpts):
        mean, std = resolve_pretrained_normalization(_pretrained_cfg(ckpts, "imagenet"))
        assert mean == pytest.approx([0.5, 0.5, 0.5])
        assert std == pytest.approx([0.25, 0.25, 0.25])

    def test_explicit_values_matching_the_weights_are_accepted(self, ckpts):
        mean, std = resolve_pretrained_normalization(
            _pretrained_cfg(ckpts, "ade20k", mean=IMAGENET_MEAN, std=IMAGENET_STD)
        )
        assert mean == pytest.approx(IMAGENET_MEAN)

    def test_explicit_values_contradicting_the_weights_fail(self, ckpts):
        with pytest.raises(ValueError, match="does not match"):
            resolve_pretrained_normalization(
                _pretrained_cfg(ckpts, "imagenet", mean=IMAGENET_MEAN, std=IMAGENET_STD)
            )

    def test_mean_on_0_255_scale_fails(self, ckpts, tmp_path):
        _write_preprocessor(tmp_path, [123.675, 116.28, 103.53], [58.395, 57.12, 57.375])
        cfg = _pretrained_cfg(ckpts, "ade20k")
        cfg["checkpoint"] = str(tmp_path)
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            resolve_pretrained_normalization(cfg)

    def test_disabled_returns_none(self, ckpts):
        assert resolve_pretrained_normalization(_pretrained_cfg(ckpts, "ade20k", enabled=False)) is None

    def test_transform_factory_applies_the_resolved_values(self, ckpts):
        config = {
            "preprocessing": {"image": {"channel_first": False, "normalize": False}, "mask": {}},
            "model": {"pretrained": _pretrained_cfg(ckpts, "imagenet")},
        }
        transform = TransformFactory(config).build_val_transform()
        image = torch.full((3, 8, 8), 0.75)
        out = transform({"image": image, "mask": torch.zeros(1, 8, 8, dtype=torch.long)})
        # (0.75 - 0.5) / 0.25 = 1.0 with the ImageNet-backbone processor values.
        assert torch.allclose(torch.as_tensor(out["image"]), torch.ones(3, 8, 8))


# ------------------------------------------------- ResNet backbone (de Jong)


def _resnet_config(depths=(1, 1, 1, 1)) -> ResNetConfig:
    return ResNetConfig(
        embedding_size=8,
        hidden_sizes=[16, 24, 32, 40],
        depths=list(depths),
        layer_type="bottleneck",
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )


@pytest.fixture(scope="module")
def resnet_ckpts(tmp_path_factory):
    root = tmp_path_factory.mktemp("resnet_ckpts")
    torch.manual_seed(0)
    cfg = Mask2FormerConfig(
        backbone_config=_resnet_config(), num_labels=7, feature_size=32, mask_feature_size=32,
        hidden_dim=32, encoder_feedforward_dim=64, encoder_layers=1, decoder_layers=2,
        num_attention_heads=2, dim_feedforward=64, num_queries=10,
    )
    Mask2FormerForUniversalSegmentation(cfg).save_pretrained(root / "ade")
    torch.manual_seed(1)
    ResNetBackbone(_resnet_config()).save_pretrained(root / "imagenet")
    torch.manual_seed(2)
    ResNetBackbone(_resnet_config(depths=(1, 1, 2, 1))).save_pretrained(root / "wrong")
    return {k: str(root / k) for k in ("ade", "imagenet", "wrong")}


class TestImageNetResNetBackbone:
    def _build(self, ckpts, backbone):
        return Mask2FormerWrapper(
            checkpoint=ckpts["ade"], num_labels=NUM_LABELS, pretrained=True,
            pretrained_source="imagenet", backbone_checkpoint=ckpts[backbone],
        )

    def test_loads_every_backbone_tensor_including_batchnorm_buffers(self, resnet_ckpts):
        model = self._build(resnet_ckpts, "imagenet")
        expected = _state(ResNetBackbone.from_pretrained(resnet_ckpts["imagenet"]))
        encoder = _state(model.model.model.pixel_level_module.encoder)
        assert encoder.keys() == expected.keys()
        for key in expected:
            assert torch.equal(encoder[key], expected[key]), key

    def test_rejects_a_different_resnet(self, resnet_ckpts):
        with pytest.raises(ValueError, match="depths"):
            self._build(resnet_ckpts, "wrong")

    def test_forward_runs(self, resnet_ckpts):
        model = self._build(resnet_ckpts, "imagenet")
        scores, loss = model(torch.randn(2, 3, 64, 64), torch.randint(0, NUM_LABELS, (2, 1, 64, 64)))
        assert scores.shape == (2, NUM_LABELS, 64, 64)
        assert torch.isfinite(loss)
