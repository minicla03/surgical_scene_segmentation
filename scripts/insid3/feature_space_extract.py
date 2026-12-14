"""DINOv3 feature space on the surgical datasets (input of ``notebooks/dinov3_feature_space.ipynb``).

Same encoder and input as the INSID3 runs (DINOv3-L, 1024x1024, last layer, L2-normalised; the debiased
features are INSID3's projection off the 500-dimensional positional subspace). For a stratified sample of
frames of the evaluated split (round robin over videos / surgeries, fixed seed):

- **patch samples**: patches whose 16x16 pixels are at least ``--purity`` of one class (ground truth resized
  to 1024 like INSID3's masks; excluded classes and invalid labels dropped), at most ``--per-frame`` per
  frame, balanced across the classes of the frame: raw and debiased features (float16), class, frame,
  video, grid position, purity, and the share of the feature in the positional subspace;
- **full frames** (``--full-frames``, different videos): the whole 64x64 grid of raw and debiased
  features, the attention of the CLS token to every patch in each head of the last block (RoPE applied,
  as in the forward pass), the positional energy map, the image and the ground truth.

    python scripts/insid3/feature_space_extract.py --datasets cholec_seg8k:fold0 dsad:official \
        sarrarp50:official --split val --out /work/tesi_cmininno/insid3/feature_space
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class CLSAttention:
    """Wraps ``compute_attention`` of a DINOv3 attention module to keep the CLS row of the attention."""

    def __init__(self, attn_module):
        self.module = attn_module
        self.original = attn_module.compute_attention
        self.last = None
        attn_module.compute_attention = self

    def __call__(self, qkv, attn_bias=None, rope=None):
        m = self.module
        b, n, _ = qkv.shape
        c = m.qkv.in_features
        q, k, _ = torch.unbind(qkv.reshape(b, n, 3, m.num_heads, c // m.num_heads), 2)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        if rope is not None:
            q, k = m.apply_rope(q, k, rope)
        scale = q.shape[-1] ** -0.5
        self.last = torch.softmax((q[:, :, :1].float() @ k.float().transpose(-1, -2)) * scale, dim=-1)[:, :, 0]
        return self.original(qkv, attn_bias=attn_bias, rope=rope)

    def restore(self):
        self.module.compute_attention = self.original


def patch_labels(mask: np.ndarray, size: int, grid: int, k: int, excluded: set[int]):
    """Majority class and its share in every patch (mask resized to ``size`` by nearest, like INSID3)."""
    m = torch.from_numpy(np.asarray(mask).astype(np.int64))
    up = F.interpolate(m[None, None].float(), size=(size, size), mode="nearest")[0, 0].long()
    valid = (up >= 0) & (up < k)
    for c in excluded:
        valid &= up != c
    onehot = F.one_hot(up.clamp(0, k - 1), k).permute(2, 0, 1).float() * valid[None]
    share = F.avg_pool2d(onehot[None], size // grid)[0]          # (k, grid, grid)
    purity, label = share.max(0)
    covered = F.avg_pool2d(valid[None, None].float(), size // grid)[0, 0]
    label[covered < 0.5] = -1
    return label.numpy(), (purity / covered.clamp_min(1e-6)).clamp(max=1).numpy()


def stratified_frames(ids: list[str], groups: list[str], n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    for g in by_group:
        rng.shuffle(by_group[g])
    order, out = sorted(by_group), []
    while len(out) < min(n, len(ids)):
        for g in order:
            if by_group[g] and len(out) < n:
                out.append(by_group[g].pop())
    return out


@torch.no_grad()
def extract(dataset_name: str, split: str, eval_split: str, args, fast, attn: CLSAttention):
    from hydra.utils import instantiate  # noqa: PLC0415
    from insid3_experiment import benchmark_cfg  # noqa: PLC0415
    from src.datasets.split_config import create_split_kwargs  # noqa: PLC0415
    from src.datasets.validation import _load_raw_sample, get_class_names  # noqa: PLC0415
    from src.insid3.references import frame_identity  # noqa: PLC0415

    bcfg = benchmark_cfg(dataset_name)
    dataset = instantiate(bcfg.data.dataset)
    class_names = get_class_names(dataset)
    excluded = {class_names.index(n) for n in (bcfg.data.get("excluded_classes") or [])}
    fold = None if split == "official" else int(split.removeprefix("fold"))
    train, val, test = dataset.create_split(**create_split_kwargs(bcfg.data.split, int(bcfg.experiment.seed),
                                                                  fold_index=fold))
    indices = sorted(int(i) for i in {"val": val, "test": test}[eval_split].indices)
    idents = [frame_identity(dataset_name, dataset.samples[i]) for i in indices]
    order = sorted(range(len(indices)), key=lambda j: idents[j][0])
    indices, idents = [indices[j] for j in order], [idents[j] for j in order]
    chosen = stratified_frames([x[0] for x in idents], [x[1] for x in idents], args.frames, args.seed)
    rng = np.random.default_rng(args.seed)

    model = fast.model
    size = model.image_size
    basis = model.positional_basis.float()
    k = len(class_names)
    samples = {key: [] for key in ("raw", "deb", "label", "frame", "row", "col", "purity", "pos_energy")}
    frames, full, full_groups = [], {}, set()
    for fi, j in enumerate(chosen):
        idx = indices[j]
        frame_id, group = idents[j][0], idents[j][1]
        s = _load_raw_sample(dataset, idx)
        image, orig = fast.load_image(Image.fromarray(s["image"]))
        fmaps = fast._encode(image)                                     # (1, 1, C, h, w), L2-normalised
        deb = model._debias_features(fmaps)[0, 0].float()               # (C, h, w)
        raw = fmaps[0, 0].float()
        c, h, w = raw.shape
        pos = (basis.T @ raw.reshape(c, -1)).pow(2).sum(0).reshape(h, w)   # energy in the positional subspace
        label, purity = patch_labels(s["mask"], size, h, k, excluded)
        frames.append({"frame_id": frame_id, "group": group, "index": idx})
        keep = np.flatnonzero((label.reshape(-1) >= 0) & (purity.reshape(-1) >= args.purity))
        if len(keep):
            lab = label.reshape(-1)[keep]
            classes = np.unique(lab)
            quota = max(1, args.per_frame // len(classes))
            pick = np.concatenate([rng.permutation(keep[lab == cl])[:quota] for cl in classes])
            raw_f, deb_f = raw.reshape(c, -1).T, deb.reshape(c, -1).T
            samples["raw"].append(raw_f[pick].half().cpu().numpy())
            samples["deb"].append(deb_f[pick].half().cpu().numpy())
            samples["label"].append(label.reshape(-1)[pick].astype(np.int16))
            samples["frame"].append(np.full(len(pick), fi, dtype=np.int32))
            samples["row"].append((pick // w).astype(np.int16))
            samples["col"].append((pick % w).astype(np.int16))
            samples["purity"].append(purity.reshape(-1)[pick].astype(np.float16))
            samples["pos_energy"].append(pos.reshape(-1)[pick].cpu().numpy().astype(np.float16))
        if len(full) < args.full_frames and group not in full_groups:
            full_groups.add(group)
            hh, ww = np.asarray(s["mask"]).shape
            scale = min(1.0, args.max_side / max(hh, ww))
            small = (max(1, round(hh * scale)), max(1, round(ww * scale)))
            img_small = F.interpolate(torch.from_numpy(np.asarray(s["image"])).permute(2, 0, 1)[None].float(),
                                      size=small, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
            gt_small = F.interpolate(torch.from_numpy(np.asarray(s["mask"]).astype(np.int64))[None, None].float(),
                                     size=small, mode="nearest")[0, 0]
            prefix = 1 + int(getattr(model.encoder, "n_storage_tokens", 0))
            att = attn.last[0, :, prefix:].reshape(-1, h, w)
            full[f"f{len(full)}"] = {
                "frame_id": frame_id, "group": group,
                "arrays": {"image": img_small.clamp(0, 255).byte().numpy(), "gt": gt_small.numpy().astype(np.int16),
                           "raw": raw.half().cpu().numpy(), "deb": deb.half().cpu().numpy(),
                           "attention": att.half().cpu().numpy(), "pos_energy": pos.cpu().numpy().astype(np.float16),
                           "patch_label": label.astype(np.int16), "patch_purity": purity.astype(np.float16)}}
        if (fi + 1) % 25 == 0:
            print(f"[features] {dataset_name} {fi + 1}/{len(chosen)}", flush=True)

    out = args.out / f"{dataset_name}_{split}_{eval_split}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "patches.npz", **{key: np.concatenate(v) for key, v in samples.items()})
    for key, f in full.items():
        np.savez_compressed(out / f"full_{key}.npz", **f["arrays"])
    meta = {"dataset": dataset_name, "split": split, "eval_split": eval_split, "class_names": class_names,
            "excluded": sorted(excluded), "frames": frames,
            "full_frames": {key: {"frame_id": f["frame_id"], "group": f["group"], "file": f"full_{key}.npz"}
                            for key, f in full.items()},
            "config": {k_: (str(v) if isinstance(v, Path) else v) for k_, v in vars(args).items()},
            "encoder": {"image_size": size, "grid": [h, w], "svd_components": int(basis.shape[1]),
                        "storage_tokens": int(getattr(model.encoder, "n_storage_tokens", 0)),
                        "heads": int(attn.module.num_heads)},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    n = sum(len(x) for x in samples["label"])
    print(f"[features] {dataset_name}: {len(frames)} frames, {n} patches, {len(full)} full frames -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", required=True, help="dataset:split, e.g. cholec_seg8k:fold0 dsad:official")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--per-frame", type=int, default=120)
    ap.add_argument("--purity", type=float, default=0.8)
    ap.add_argument("--full-frames", type=int, default=6)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from src.insid3 import fast as fast_mod  # noqa: PLC0415
    # paper configuration of the INSID3 runs (configs/insid3/experiment.yaml)
    model = fast_mod.build_official_model(model_size="large", image_size=1024, svd_components=500, tau=0.6,
                                          merge_threshold=0.2, mask_refiner="crf", crf_size=640)
    fast = fast_mod.FastINSID3(model)
    attn = CLSAttention(model.encoder.blocks[-1].attn)
    for spec in args.datasets:
        name, split = spec.split(":")
        extract(name, split, args.split, args, fast, attn)
    attn.restore()


if __name__ == "__main__":
    main()
