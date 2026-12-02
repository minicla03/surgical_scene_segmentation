"""Semantic check of the converted Mask2Former R50 (scripts/convert_mask2former_r50_mmseg.py).

Evaluates the converted checkpoint on the ADE20K validation set with the MMSegmentation test
protocol and compares the mIoU with the value MMSegmentation reports for the same weights
(mask2former_r50_8xb2-160k_ade20k-512x512: 47.87 mIoU, single scale). A wrong mapping of any
block gives a mIoU far below it; a correct one gives a value within about 1 point.

Protocol (MMSegmentation ADE20K test pipeline):
* resize keeping the aspect ratio to scale (2048, 512), i.e. short side 512, bilinear;
* ImageNet mean/std normalization (RGB);
* whole-image inference; the input is padded to a multiple of 32 and the padding cropped away;
* semantic map = softmax(class)[:, :-1] x sigmoid(mask), upsampled to the original size;
* labels: reduce_zero_label (0 -> ignored, 1..150 -> 0..149);
* mIoU = mean over the 150 classes of the IoU accumulated over the whole set.

    python scripts/check_mask2former_r50_ade20k.py --checkpoint <dir> --ade-root <ADEChallengeData2016>
    python scripts/check_mask2former_r50_ade20k.py ... --limit 500   # faster, noisier
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MMSEG_REPORTED_MIOU = 47.87
NUM_CLASSES = 150


@torch.no_grad()
def predict(model, image: np.ndarray, mean: torch.Tensor, std: torch.Tensor, device) -> torch.Tensor:
    h0, w0 = image.shape[:2]
    scale = min(2048 / max(h0, w0), 512 / min(h0, w0))
    h, w = int(h0 * scale + 0.5), int(w0 * scale + 0.5)

    x = torch.from_numpy(image).to(device).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    x = (x / 255.0 - mean) / std
    ph, pw = math.ceil(h / 32) * 32, math.ceil(w / 32) * 32
    x = F.pad(x, (0, pw - w, 0, ph - h))

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        out = model(pixel_values=x)
    cls = out.class_queries_logits.float().softmax(-1)[..., :-1]
    masks = F.interpolate(out.masks_queries_logits.float(), size=(ph, pw), mode="bilinear", align_corners=False)
    scores = torch.einsum("bqc,bqhw->bchw", cls, masks.sigmoid())[..., :h, :w]
    scores = F.interpolate(scores, size=(h0, w0), mode="bilinear", align_corners=False)
    return scores.argmax(1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ade-root", required=True, help="ADEChallengeData2016 directory")
    parser.add_argument("--limit", type=int, default=None, help="first N validation images only")
    args = parser.parse_args()

    from transformers import Mask2FormerForUniversalSegmentation
    from transformers.utils import cached_file
    import json

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.checkpoint).to(device).eval()
    with open(cached_file(args.checkpoint, "preprocessor_config.json")) as f:
        processor = json.load(f)
    mean = torch.tensor(processor["image_mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(processor["image_std"], device=device).view(1, 3, 1, 1)

    root = Path(args.ade_root)
    images = sorted((root / "images" / "validation").glob("*.jpg"))[: args.limit]
    intersection = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    union = torch.zeros(NUM_CLASSES, dtype=torch.float64)

    for i, path in enumerate(images, 1):
        image = np.asarray(Image.open(path).convert("RGB"))
        label = np.asarray(Image.open(root / "annotations" / "validation" / f"{path.stem}.png"), dtype=np.int64)
        label = torch.from_numpy(label).to(device) - 1          # reduce_zero_label: 0 -> -1 (ignored)
        pred = predict(model, image, mean, std, device)
        valid = label >= 0
        p, t = pred[valid], label[valid]
        inter = torch.bincount(p[p == t], minlength=NUM_CLASSES).cpu().double()
        area_p = torch.bincount(p, minlength=NUM_CLASSES).cpu().double()
        area_t = torch.bincount(t, minlength=NUM_CLASSES).cpu().double()
        intersection += inter
        union += area_p + area_t - inter
        if i % 250 == 0 or i == len(images):
            present = union > 0
            miou = 100 * float((intersection[present] / union[present]).mean())
            print(f"[{i:4d}/{len(images)}] mIoU so far {miou:.2f}", flush=True)

    present = union > 0
    miou = 100 * float((intersection[present] / union[present]).mean())
    print(f"\nmIoU on {len(images)} ADE20K validation images: {miou:.2f} "
          f"(MMSegmentation reports {MMSEG_REPORTED_MIOU} on all 2000; classes with data: {int(present.sum())})")


if __name__ == "__main__":
    main()
