"""Check that the fast INSID3 path (src/insid3/fast.py) gives the official masks.

For real (references, target) cases drawn from the benchmark splits (CholecSeg8k fold 0 and
SAR-RARP50, whose thin instruments stress the small-object paths), three predictions are compared:

- ``official``: ``INSID3.predict_mask`` (references and target in one encoder batch);
- ``fast_joint``: the fast path fed with the features of that same joint batch. It isolates the
  re-implementation: masks must be identical;
- ``fast``: the fast path as it will be used (target and references encoded separately). Differences
  can only come from bf16 kernels depending on the batch; they must stay within the design
  tolerance (doc section 8.6): >= 99.9% identical pixels per mask, and mIoU against the ground
  truth equal to the first decimal.

Every case is run with bilinear upsampling and with CRF. Runs on a GPU node, insid3 env.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.split_config import create_split_kwargs  # noqa: E402
from src.datasets.validation import _load_raw_sample, compute_sample_counts, get_class_names  # noqa: E402
from src.insid3.fast import FastINSID3, TargetState, build_official_model  # noqa: E402

MIN_AREA = 0.0005  # decided min_area (design doc 5.2)


def _dataset_and_split(name: str, fold: int | None):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="config", overrides=[f"dataset=baseline/{name}", f"training=baseline/{name}"])
    dataset = instantiate(cfg.data.dataset)
    train, _val, test = dataset.create_split(**create_split_kwargs(cfg.data.split, int(cfg.experiment.seed), fold))
    excluded = set(cfg.data.get("excluded_classes") or [])
    return dataset, [int(i) for i in train.indices], [int(i) for i in test.indices], excluded


def _cases(dataset, train_idx, test_idx, excluded, shots, per_combo, rng):
    names = get_class_names(dataset)
    # a random subset keeps mask reading short (reading every SAR-RARP50 mask takes about an hour)
    train_idx = [int(i) for i in rng.choice(train_idx, size=min(1500, len(train_idx)), replace=False)]
    test_idx = [int(i) for i in rng.choice(test_idx, size=min(400, len(test_idx)), replace=False)]
    counts = compute_sample_counts(dataset, sorted(set(train_idx) | set(test_idx)))

    def area(i, c):
        pixels, ignored = counts[i]
        return pixels[c] / (pixels.sum() + ignored)

    cases = []
    for c, name in enumerate(names):
        if name in excluded or "background" in name.lower():
            continue
        pool = [i for i in train_idx if area(i, c) >= MIN_AREA]
        with_c = [i for i in test_idx if area(i, c) > 0]
        without_c = [i for i in test_idx if area(i, c) == 0]
        if len(pool) < max(shots) or not with_c:
            continue
        for s in shots:
            for j in range(per_combo):
                # mostly targets that contain the class; one without, to exercise the empty path
                targets = without_c if (j == per_combo - 1 and without_c) else with_c
                cases.append({"class_id": c, "class": name, "shots": s,
                              "refs": [int(x) for x in rng.choice(pool, size=s, replace=False)],
                              "target": int(rng.choice(targets))})
    return cases


def _iou(pred: torch.Tensor, gt: torch.Tensor) -> float:
    inter = (pred & gt).sum().item()
    union = (pred | gt).sum().item()
    return float("nan") if union == 0 else inter / union


def run_case(fast: FastINSID3, dataset, case, refiner: str) -> dict:
    model = fast.model
    tgt_sample = _load_raw_sample(dataset, case["target"])
    tgt_img, orig = fast.load_image(Image.fromarray(tgt_sample["image"]))
    gt = torch.from_numpy(tgt_sample["mask"] == case["class_id"]).to(model.device)
    ref_imgs, ref_masks = [], []
    for r in case["refs"]:
        s = _load_raw_sample(dataset, r)
        ref_imgs.append(fast.load_image(Image.fromarray(s["image"]))[0])
        ref_masks.append(fast.load_mask(torch.from_numpy(s["mask"] == case["class_id"])))
    ref_imgs, ref_masks = torch.cat(ref_imgs), torch.cat(ref_masks)   # (S,3,S,S), (S,S,S)

    out = {}
    # official
    model.mask_refiner = refiner
    model._orig_tgt_size = orig
    t0 = time.perf_counter()
    official = model.predict_mask(ref_imgs, ref_masks, tgt_img)
    torch.cuda.synchronize()
    out["t_official"] = time.perf_counter() - t0

    # fast path fed with the joint batch (isolates the re-implementation)
    joint = fast._encode(torch.cat([ref_imgs, tgt_img]))               # (1, S+1, C, h, w)
    deb = model._debias_features(joint)
    s_refs = ref_imgs.shape[0]
    state = fast.prepare_target(tgt_img, orig)
    joint_state = _state_from(fast, state, joint[:, s_refs], deb[:, s_refs])
    refs_deb_joint = deb[0, :s_refs]
    p = fast.predict(joint_state, refs_deb_joint, ref_masks,
                     [fast.nn_index(refs_deb_joint[i], joint_state) for i in range(s_refs)])
    fast_joint = fast.finalize(p.mask, joint_state, refiner)

    # fast path as used: separate encodings
    t0 = time.perf_counter()
    refs_deb = fast.encode_references(ref_imgs)
    p = fast.predict(state, refs_deb, ref_masks, [fast.nn_index(refs_deb[i], state) for i in range(s_refs)])
    fast_sep = fast.finalize(p.mask, state, refiner)
    torch.cuda.synchronize()
    out["t_fast_uncached"] = time.perf_counter() - t0

    n = official.numel()
    out.update({
        "agree_joint": (official == fast_joint).sum().item() / n,
        "agree_fast": (official == fast_sep).sum().item() / n,
        "iou_official": _iou(official, gt), "iou_fast": _iou(fast_sep, gt),
        "empty_official": bool(official.sum() == 0), "empty_fast": bool(fast_sep.sum() == 0),
        "gt_present": bool(gt.any()),
    })
    return out


def _state_from(fast: FastINSID3, base: TargetState, feat, feat_deb) -> TargetState:
    """Target state recomputed from given features (the joint-batch ones)."""
    official = fast.official
    _, c, h, w = feat.shape
    flat = feat[0].reshape(c, -1).permute(1, 0)
    labels = official["agglomerative_clustering"](flat, fast.model.tau).reshape(h, w)
    k = int(labels.max().item()) + 1
    deb_flat = feat_deb[0].reshape(c, -1).permute(1, 0)
    return TargetState(image=base.image, orig_size=base.orig_size, feat=feat, feat_deb=feat_deb, labels=labels,
                       num_clusters=k,
                       protos_deb=official["compute_cluster_prototypes"](deb_flat, labels.view(-1), k),
                       protos_orig=official["compute_cluster_prototypes"](flat, labels.view(-1), k))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--per-combo", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = build_official_model(mask_refiner="crf")
    fast = FastINSID3(model)
    rng = np.random.RandomState(args.seed)
    results = []
    for name, fold in (("cholec_seg8k", 0), ("sarrarp50", None)):
        dataset, train_idx, test_idx, excluded = _dataset_and_split(name, fold)
        cases = _cases(dataset, train_idx, test_idx, excluded, args.shots, args.per_combo, rng)
        print(f"[{name}] {len(cases)} cases", flush=True)
        for case in cases:
            for refiner in ("bilinear", "crf"):
                r = run_case(fast, dataset, case, refiner)
                results.append({"dataset": name, **case, "refiner": refiner, **r})
        print(f"[{name}] done", flush=True)

    args.out.write_text(json.dumps(results, indent=1))
    summarize(results)


def summarize(results: list[dict]) -> None:
    import pandas as pd
    df = pd.DataFrame(results)
    print(f"\n{len(df)} predictions")
    for refiner, g in df.groupby("refiner"):
        both = g[g.gt_present]
        miou_o, miou_f = 100 * both.iou_official.mean(), 100 * both.iou_fast.mean()
        print(f"[{refiner}] joint batch: identical masks {int((g.agree_joint == 1).sum())}/{len(g)}, "
              f"min agreement {g.agree_joint.min():.6f}")
        print(f"[{refiner}] fast path:   min agreement {g.agree_fast.min():.6f}, "
              f"masks below 99.9% {int((g.agree_fast < 0.999).sum())}, "
              f"mIoU official {miou_o:.2f} vs fast {miou_f:.2f}, "
              f"empty-mask decisions differ {int((g.empty_official != g.empty_fast).sum())}")
        for s, gs in g.groupby("shots"):
            print(f"    S={s:<2} official {gs.t_official.mean():.2f}s, fast uncached {gs.t_fast_uncached.mean():.2f}s")
    joint_ok = bool((df.agree_joint == 1).all())
    fast_ok = bool((df.agree_fast >= 0.999).all())
    miou_ok = all(
        round(100 * g[g.gt_present].iou_official.mean(), 1) == round(100 * g[g.gt_present].iou_fast.mean(), 1)
        for _, g in df.groupby("refiner"))
    print(f"\nRe-implementation exact (joint batch): {'PASS' if joint_ok else 'FAIL'}")
    print(f"Fast path within tolerance (>=99.9% pixels, mIoU to 1 decimal): "
          f"{'PASS' if fast_ok and miou_ok else 'FAIL'}")


if __name__ == "__main__":
    main()
