"""torchvision ResNet-50 ImageNet-1k weights (IMAGENET1K_V1) -> HF ResNetBackbone directory.

These are the weights MMSegmentation starts its ResNet-50 models from (torchvision://resnet50),
so the ImageNet and ADE20K Mask2Former runs share the same ImageNet initialisation chain.
The conversion is checked: the four stage features must equal those of torchvision.
"""
import json
import re
import sys
from pathlib import Path

import torch
import torchvision
from transformers import ResNetBackbone, ResNetConfig

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/work/tesi_cmininno/pretrained/resnet50-imagenet1k-v1-torchvision")
WEIGHTS = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
PART = {"conv": "convolution", "bn": "normalization", "0": "convolution", "1": "normalization"}


def hf_key(key):
    if m := re.match(r"(conv|bn)1\.(.+)", key):
        return f"embedder.embedder.{PART[m[1]]}.{m[2]}"
    if m := re.match(r"layer(\d)\.(\d+)\.(conv|bn)(\d)\.(.+)", key):
        return f"encoder.stages.{int(m[1]) - 1}.layers.{m[2]}.layer.{int(m[4]) - 1}.{PART[m[3]]}.{m[5]}"
    if m := re.match(r"layer(\d)\.(\d+)\.downsample\.([01])\.(.+)", key):
        return f"encoder.stages.{int(m[1]) - 1}.layers.{m[2]}.shortcut.{PART[m[3]]}.{m[4]}"
    raise KeyError(key)


reference = torchvision.models.resnet50(weights=WEIGHTS).eval()
state = {hf_key(k): v for k, v in reference.state_dict().items() if not k.startswith("fc.")}
model = ResNetBackbone(ResNetConfig(out_features=["stage1", "stage2", "stage3", "stage4"])).eval()
model.load_state_dict(state, strict=True)

image = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(0))
with torch.no_grad():
    ours = model(image).feature_maps
    x = reference.maxpool(reference.relu(reference.bn1(reference.conv1(image))))
    for i, feature in enumerate(ours, start=1):
        x = getattr(reference, f"layer{i}")(x)
        assert torch.allclose(feature, x, atol=1e-5), f"stage{i} differs from torchvision"

model.save_pretrained(OUT)
(OUT / "preprocessor_config.json").write_text(json.dumps(
    {"image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225], "rescale_factor": 1 / 255}))
(OUT / "SOURCE.txt").write_text(f"Converted by scripts/convert_resnet50_torchvision.py from {WEIGHTS.url}\n")
print(f"OK: {len(state)} tensors, stage features identical to torchvision -> {OUT}")
