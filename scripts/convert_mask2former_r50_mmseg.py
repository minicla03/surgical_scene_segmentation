"""Convert the MMSegmentation Mask2Former R50 ADE20K checkpoint to the HF `transformers` format.

de Jong et al. (arXiv 2412.03401) take their ADE20K weights from MMSegmentation; no Mask2Former
R50 ADE20K checkpoint exists on the HF hub, so the MMSegmentation one is converted here:

    mask2former_r50_8xb2-160k_ade20k-512x512_20221204_000055-2d1f55f1.pth
    https://download.openmmlab.com/mmsegmentation/v0.5/mask2former/mask2former_r50_8xb2-160k_ade20k-512x512/

The output directory is a normal HF checkpoint (config.json, model.safetensors,
preprocessor_config.json) that the existing `Mask2FormerWrapper` loads with
`model.pretrained.source=ade20k` and `model.pretrained.checkpoint=<output dir>`.

Checks (the conversion fails on any of them):
* every source tensor is used exactly once and every target tensor is written, same shape;
* the converted backbone gives the same output as a torchvision ResNet-50 holding the same
  weights (stride placement, BatchNorm, stem).

    python scripts/convert_mask2former_r50_mmseg.py --source <.pth> --output <dir>
"""
from __future__ import annotations

import argparse
import json
import pickle
import types
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Safe loading: the MMSegmentation file also pickles mmengine objects (training metadata).
# They are replaced by inert stubs; only torch tensors are rebuilt, no foreign code runs.
# ---------------------------------------------------------------------------
_ALLOWED_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"),
    ("torch", "device"),
    *(("torch", f"{t}Storage") for t in ("Float", "Long", "Int", "Half", "Double", "Byte", "Bool")),
}


class _Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        return type(f"Stub_{module}_{name}".replace(".", "_"), (_Stub,), {})


_SAFE_PICKLE = types.SimpleNamespace(Unpickler=_SafeUnpickler, load=pickle.load, __name__="safe_pickle")


def load_mmseg_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(str(path), map_location="cpu", pickle_module=_SAFE_PICKLE)
    state = checkpoint.get("state_dict", checkpoint)
    return {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
ADE20K_NUM_CLASSES = 150
RESNET50_DEPTHS = (3, 4, 6, 3)
IMAGENET_MEAN = [0.485, 0.456, 0.406]   # MMSeg data_preprocessor: [123.675, 116.28, 103.53] / 255
IMAGENET_STD = [0.229, 0.224, 0.225]    # MMSeg data_preprocessor: [58.395, 57.12, 57.375] / 255


def build_hf_model(num_labels: int = ADE20K_NUM_CLASSES):
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, ResNetConfig

    backbone = ResNetConfig(
        depths=list(RESNET50_DEPTHS),
        hidden_sizes=[256, 512, 1024, 2048],
        embedding_size=64,
        layer_type="bottleneck",
        downsample_in_bottleneck=False,   # stride in the 3x3 conv ("pytorch" style, as MMSeg)
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    # Defaults of Mask2FormerConfig = MMSeg mask2former_r50 head: 100 queries, 9 decoder layers
    # (decoder_layers=10 counts the initial prediction), 6 pixel-decoder layers, hidden 256,
    # FFN 2048 (decoder) / 1024 (pixel decoder), 8 heads, no-object weight 0.1,
    # loss weights class 2 / mask 5 / dice 5.
    config = Mask2FormerConfig(backbone_config=backbone, num_labels=num_labels)
    return Mask2FormerForUniversalSegmentation(config)


# ---------------------------------------------------------------------------
# Key mapping MMSeg -> HF
# ---------------------------------------------------------------------------
def _bn(mapping: dict, src: str, dst: str) -> None:
    for p in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        mapping[f"{src}.{p}"] = f"{dst}.normalization.{p}"


def backbone_mapping() -> dict[str, str]:
    m: dict[str, str] = {}
    enc = "model.pixel_level_module.encoder"
    m["backbone.conv1.weight"] = f"{enc}.embedder.embedder.convolution.weight"
    _bn(m, "backbone.bn1", f"{enc}.embedder.embedder")
    for stage, depth in enumerate(RESNET50_DEPTHS):
        for block in range(depth):
            src = f"backbone.layer{stage + 1}.{block}"
            dst = f"{enc}.encoder.stages.{stage}.layers.{block}"
            for i in range(3):
                m[f"{src}.conv{i + 1}.weight"] = f"{dst}.layer.{i}.convolution.weight"
                _bn(m, f"{src}.bn{i + 1}", f"{dst}.layer.{i}")
            if block == 0:
                m[f"{src}.downsample.0.weight"] = f"{dst}.shortcut.convolution.weight"
                _bn(m, f"{src}.downsample.1", f"{dst}.shortcut")
    return m


def _pair(m: dict, src: str, dst: str) -> None:
    m[f"{src}.weight"] = f"{dst}.weight"
    m[f"{src}.bias"] = f"{dst}.bias"


def head_mapping(num_encoder_layers: int = 6, num_decoder_layers: int = 9) -> dict[str, str]:
    m: dict[str, str] = {}
    src_pd, dst_pd = "decode_head.pixel_decoder", "model.pixel_level_module.decoder"
    for i in range(3):   # level 0 = lowest resolution (2048 channels) in both
        _pair(m, f"{src_pd}.input_convs.{i}.conv", f"{dst_pd}.input_projections.{i}.0")
        _pair(m, f"{src_pd}.input_convs.{i}.gn", f"{dst_pd}.input_projections.{i}.1")
    m[f"{src_pd}.level_encoding.weight"] = f"{dst_pd}.level_embed"
    for i in range(num_encoder_layers):
        s, d = f"{src_pd}.encoder.layers.{i}", f"{dst_pd}.encoder.layers.{i}"
        for name in ("sampling_offsets", "attention_weights", "value_proj", "output_proj"):
            _pair(m, f"{s}.self_attn.{name}", f"{d}.self_attn.{name}")
        _pair(m, f"{s}.ffn.layers.0.0", f"{d}.fc1")
        _pair(m, f"{s}.ffn.layers.1", f"{d}.fc2")
        _pair(m, f"{s}.norms.0", f"{d}.self_attn_layer_norm")
        _pair(m, f"{s}.norms.1", f"{d}.final_layer_norm")
    m[f"{src_pd}.lateral_convs.0.conv.weight"] = f"{dst_pd}.adapter_1.0.weight"
    _pair(m, f"{src_pd}.lateral_convs.0.gn", f"{dst_pd}.adapter_1.1")
    m[f"{src_pd}.output_convs.0.conv.weight"] = f"{dst_pd}.layer_1.0.weight"
    _pair(m, f"{src_pd}.output_convs.0.gn", f"{dst_pd}.layer_1.1")
    _pair(m, f"{src_pd}.mask_feature", f"{dst_pd}.mask_projection")

    src_td, dst_tm = "decode_head", "model.transformer_module"
    for i in range(num_decoder_layers):
        s, d = f"{src_td}.transformer_decoder.layers.{i}", f"{dst_tm}.decoder.layers.{i}"
        # cross-attention: nn.MultiheadAttention in both (packed in_proj)
        m[f"{s}.cross_attn.attn.in_proj_weight"] = f"{d}.cross_attn.in_proj_weight"
        m[f"{s}.cross_attn.attn.in_proj_bias"] = f"{d}.cross_attn.in_proj_bias"
        _pair(m, f"{s}.cross_attn.attn.out_proj", f"{d}.cross_attn.out_proj")
        # self-attention: packed in MMSeg, split q/k/v in HF (see _split_qkv)
        _pair(m, f"{s}.self_attn.attn.out_proj", f"{d}.self_attn.out_proj")
        _pair(m, f"{s}.ffn.layers.0.0", f"{d}.fc1")
        _pair(m, f"{s}.ffn.layers.1", f"{d}.fc2")
        # MMSeg operation order: cross_attn, norm, self_attn, norm, ffn, norm (= HF forward_post)
        _pair(m, f"{s}.norms.0", f"{d}.cross_attn_layer_norm")
        _pair(m, f"{s}.norms.1", f"{d}.self_attn_layer_norm")
        _pair(m, f"{s}.norms.2", f"{d}.final_layer_norm")
    _pair(m, f"{src_td}.transformer_decoder.post_norm", f"{dst_tm}.decoder.layernorm")
    m[f"{src_td}.query_embed.weight"] = f"{dst_tm}.queries_embedder.weight"
    m[f"{src_td}.query_feat.weight"] = f"{dst_tm}.queries_features.weight"
    m[f"{src_td}.level_embed.weight"] = f"{dst_tm}.level_embed.weight"
    for src_i, dst_i in ((0, 0), (2, 1), (4, 2)):
        _pair(m, f"{src_td}.mask_embed.{src_i}", f"{dst_tm}.decoder.mask_predictor.mask_embedder.{dst_i}.0")
    _pair(m, f"{src_td}.cls_embed", "class_predictor")
    return m


def _split_qkv(src: dict, dst: dict, used: set, num_decoder_layers: int = 9) -> None:
    for i in range(num_decoder_layers):
        s = f"decode_head.transformer_decoder.layers.{i}.self_attn.attn"
        d = f"model.transformer_module.decoder.layers.{i}.self_attn"
        for kind in ("weight", "bias"):
            key = f"{s}.in_proj_{kind}"
            q, k, v = src[key].chunk(3, dim=0)
            dst[f"{d}.q_proj.{kind}"], dst[f"{d}.k_proj.{kind}"], dst[f"{d}.v_proj.{kind}"] = q, k, v
            used.add(key)


def convert(src: dict[str, torch.Tensor], target_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return the HF state dict; raise on any unused, missing or mis-shaped tensor."""
    mapping = {**backbone_mapping(), **head_mapping()}
    out: dict[str, torch.Tensor] = {}
    used: set[str] = set()
    for s, d in mapping.items():
        if s not in src:
            raise KeyError(f"Source tensor missing: {s}")
        if d in out:
            raise KeyError(f"Target tensor written twice: {d}")
        out[d] = src[s]
        used.add(s)
    _split_qkv(src, out, used)

    unused = sorted(set(src) - used)
    # criterion.empty_weight is a buffer built from the config (no-object weight), not a weight
    missing = sorted(k for k in target_state if k not in out and not k.startswith("criterion."))
    unexpected = sorted(k for k in out if k not in target_state)
    shape = sorted(
        f"{k}: {tuple(out[k].shape)} vs {tuple(target_state[k].shape)}"
        for k in out if k in target_state and out[k].shape != target_state[k].shape
    )
    problems = {"unused source": unused, "missing target": missing, "unexpected": unexpected, "shape": shape}
    if any(problems.values()):
        raise RuntimeError("Conversion mismatch:\n" + json.dumps({k: v[:20] for k, v in problems.items()}, indent=1))
    for k in target_state:
        if k.startswith("criterion."):
            out[k] = target_state[k]
    return out


# ---------------------------------------------------------------------------
# Check: HF backbone == torchvision ResNet-50 with the same weights
# ---------------------------------------------------------------------------
def check_backbone(model, src: dict[str, torch.Tensor]) -> float:
    import torchvision

    reference = torchvision.models.resnet50(weights=None)
    ref_state = {k[len("backbone."):]: v for k, v in src.items() if k.startswith("backbone.")}
    result = reference.load_state_dict(ref_state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) - {"fc.weight", "fc.bias"}:
        raise RuntimeError(f"torchvision reference does not fit: {result}")
    reference.eval()
    encoder = model.model.pixel_level_module.encoder.eval()

    torch.manual_seed(0)
    x = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        hf_maps = encoder(x).feature_maps
        r = reference
        y = r.maxpool(r.relu(r.bn1(r.conv1(x))))
        ref_maps = []
        for layer in (r.layer1, r.layer2, r.layer3, r.layer4):
            y = layer(y)
            ref_maps.append(y)
    worst = 0.0
    for level, (a, b) in enumerate(zip(hf_maps, ref_maps)):
        if a.shape != b.shape:
            raise RuntimeError(f"Backbone stage {level + 1}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
        worst = max(worst, float((a - b).abs().max() / b.abs().max()))
    if worst > 1e-4:
        raise RuntimeError(f"Backbone differs from torchvision ResNet-50: max relative error {worst:.2e}")
    return worst


def ade20k_id2label() -> dict[int, str]:
    """ADE20K class names, same order as MMSeg ADE20KDataset (from the HF Swin ADE checkpoint)."""
    from transformers import Mask2FormerConfig

    reference = Mask2FormerConfig.from_pretrained("facebook/mask2former-swin-base-ade-semantic")
    return {int(k): v for k, v in reference.id2label.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="MMSegmentation .pth checkpoint")
    parser.add_argument("--output", required=True, help="output directory (HF format)")
    args = parser.parse_args()

    from transformers import Mask2FormerImageProcessor

    src = load_mmseg_state_dict(args.source)
    print(f"Source: {len(src)} tensors, {sum(v.numel() for v in src.values()) / 1e6:.2f} M parameters")

    model = build_hf_model()
    state = convert(src, model.state_dict())
    model.load_state_dict(state, strict=True)
    print(f"Converted: all {len(src)} source tensors used, all target tensors written.")

    error = check_backbone(model, src)
    print(f"Backbone check vs torchvision ResNet-50: max relative error {error:.2e}")

    id2label = ade20k_id2label()
    model.config.id2label = id2label
    model.config.label2id = {v: k for k, v in id2label.items()}

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    Mask2FormerImageProcessor(
        image_mean=IMAGENET_MEAN,
        image_std=IMAGENET_STD,
        do_rescale=True,
        rescale_factor=1 / 255,
        size={"height": 512, "width": 512},
        ignore_index=255,
        do_reduce_labels=True,
    ).save_pretrained(output)
    (output / "SOURCE.txt").write_text(
        f"Converted by scripts/convert_mask2former_r50_mmseg.py from\n{Path(args.source).resolve()}\n"
        "MMSegmentation mask2former_r50_8xb2-160k_ade20k-512x512 (sha256 prefix 2d1f55f1)\n"
    )
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
