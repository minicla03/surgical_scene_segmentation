"""GPU checks of the encoders of the INSID3 encoder study (design doc 10.3).

1. ``dinov3_l``: our encoder against the official INSID3 model on the same images, same 1024 input:
   L2-normalised features must be identical, and the positional subspace of rank 500 the same.
2. Every encoder: builds (``strict=True`` loads), output shape at 1024, peak memory, time, and the
   norms of the raw patch features (high-norm outlier patches, expected without register tokens).

    python scripts/insid3/checks/check_encoders.py --out result.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.insid3 import encoders as E  # noqa: E402
from src.insid3 import paths as P  # noqa: E402
from src.insid3.fast import FastINSID3  # noqa: E402
from src.insid3.model_factory import build_model  # noqa: E402

IMAGE_SIZE = 1024


def sample_images() -> list[str]:
    coco = sorted(glob.glob(str(P.COCO_ROOT / "val2014/*.jpg")))[:2]
    sar = sorted(glob.glob(str(P.DATASETS / "SARRARP50/val/video_24/frames/*.jpg")))[:1]
    chole = sorted(glob.glob(str(P.DATASETS / "CholecSeg8k/video18/*/*endo.png")))[:1]
    paths = coco + sar + chole
    if len(paths) < 2:
        raise FileNotFoundError("no sample images found")
    return paths


def load_batch(paths, model) -> torch.Tensor:
    fast = FastINSID3(model)
    return torch.cat([fast.load_image(Image.open(p).convert("RGB"))[0] for p in paths])


def check_official(paths) -> dict:
    model = build_model(mask_refiner="bilinear")
    images = load_batch(paths, model)
    official = F.normalize(model._extract_features(images.unsqueeze(0))[0].float(), p=2, dim=1)
    enc = E.build_encoder("dinov3_l")
    ours = E.encode(enc, images).float()
    basis = E.positional_basis(enc, IMAGE_SIZE)
    q_off, q_our = model.positional_basis.float(), basis[:, :500].float()
    proj_diff = (q_off @ q_off.T - q_our @ q_our.T).abs().max().item()
    deb_off = model._debias_features(official.unsqueeze(0))[0]
    deb_our = E.debias(ours, basis, 500)
    out = {"images": paths, "feature_max_abs_diff": (official - ours).abs().max().item(),
           "features_identical": bool(torch.equal(official, ours)),
           "projector_max_abs_diff": proj_diff,
           "debiased_max_abs_diff": (deb_off - deb_our).abs().max().item()}
    del model, enc
    torch.cuda.empty_cache()
    return out, images


def check_encoder(name: str, images: torch.Tensor) -> dict:
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    enc = E.build_encoder(name)
    t_build = time.perf_counter() - t0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    raw = enc(images).float()
    torch.cuda.synchronize()
    t_fwd = time.perf_counter() - t0
    norms = raw.norm(dim=1).flatten(1)                       # (B, h*w)
    med = norms.median(dim=1, keepdim=True).values
    basis = E.positional_basis(enc, IMAGE_SIZE)
    out = {"spec": enc.spec.describe(), "shape": list(raw.shape), "build_s": t_build,
           "forward_s_batch": t_fwd, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
           "finite": bool(torch.isfinite(raw).all()),
           "norm_median": med.squeeze(1).tolist(),
           "norm_max_over_median": (norms.max(dim=1).values / med.squeeze(1)).tolist(),
           "outlier_fraction_gt_3x_median": (norms > 3 * med).float().mean(dim=1).tolist(),
           "basis_shape": list(basis.shape)}
    del enc
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoders", nargs="+", default=list(E.ENCODERS), choices=list(E.ENCODERS))
    args = ap.parse_args()
    paths = sample_images()
    result = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    result["official_dinov3_l"], images = check_official(paths)
    print(json.dumps(result["official_dinov3_l"], indent=1), flush=True)
    result["encoders"] = {}
    for name in args.encoders:
        try:
            result["encoders"][name] = check_encoder(name, images)
        except Exception as exc:  # noqa: BLE001
            result["encoders"][name] = {"error": repr(exc)}
        print(name, json.dumps(result["encoders"][name]), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
