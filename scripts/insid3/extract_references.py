"""Draw the INSID3 reference frames and write one manifest per (dataset, split).

Design: docs/insid3_reference_extraction_design.md. Config: configs/insid3/references.yaml,
overridable with ``key=value`` arguments. CPU only: run it through Slurm, not on the login node.

The pool of a split is its TRAIN set built exactly as the benchmark builds it
(``create_split_kwargs``). The script refuses to write a manifest if any pool frame or group is
also in the split's validation or test set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.validation import compute_sample_counts, get_samples  # noqa: E402
from src.insid3.bookkeeping import git_commit  # noqa: E402
from src.insid3.context import BenchmarkContext  # noqa: E402
from src.insid3.params import load_config  # noqa: E402
from src.insid3.references import build_frames, build_manifest, frame_identity  # noqa: E402

SCRIPT_VERSION = 1


def pixel_counts(dataset, name: str, samples, cache_dir: Path) -> dict[int, tuple[np.ndarray, int]]:
    """Per-frame class pixel counts, cached on disk by stable frame id."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}_class_pixels.npz"
    ids = [frame_identity(name, s)[0] for s in samples]
    if path.exists():
        data = np.load(path, allow_pickle=False)
        by_id = {fid: (px, int(ig)) for fid, px, ig in zip(data["frame_ids"], data["pixels"], data["ignored"])}
        if set(by_id) == set(ids):
            print(f"[{name}] pixel counts from {path}", flush=True)
            return {i: by_id[fid] for i, fid in enumerate(ids)}
        print(f"[{name}] cache {path} does not match the dataset: recomputing", flush=True)
    print(f"[{name}] reading {len(samples)} masks...", flush=True)
    counts = compute_sample_counts(dataset, range(len(samples)))
    np.savez_compressed(path, frame_ids=np.array(ids), pixels=np.stack([counts[i][0] for i in range(len(ids))]),
                        ignored=np.array([counts[i][1] for i in range(len(ids))]))
    return counts


def main() -> None:
    cfg = load_config("references", sys.argv[1:])
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit(ROOT)
    for name in cfg.datasets:
        base = BenchmarkContext.load(name)
        samples = get_samples(base.dataset)
        class_names, evaluable = base.class_names, base.evaluable
        counts = pixel_counts(base.dataset, name, samples, Path(cfg.counts_cache))
        for split_name in base.split_names:
            context = base.with_split(split_name)
            pool = build_frames(name, samples, context.subsets["train"], counts)
            held_out = [i for k in ("val", "test") for i in context.subsets[k] or []]
            held = build_frames(name, samples, held_out, counts)
            leak_frames = {f.frame_id for f in pool} & {f.frame_id for f in held}
            leak_groups = {f.group for f in pool} & {f.group for f in held}
            if leak_frames or leak_groups:
                raise RuntimeError(f"{name}/{split_name}: pool overlaps validation/test "
                                   f"({len(leak_frames)} frames, groups {sorted(leak_groups)})")
            test_frames = build_frames(name, samples, context.subsets["test"], counts)
            header = {
                "script": "scripts/insid3/extract_references.py", "script_version": SCRIPT_VERSION,
                "git_commit": commit, "split_kwargs": context.split_kwargs,
                "pool_groups": sorted({f.group for f in pool}),
                "test": {"frames": len(test_frames), "groups": sorted({f.group for f in test_frames}),
                         "frames_with_class": {c: sum(1 for f in test_frames if f.areas[class_names.index(c)] > 0)
                                               for c in evaluable}},
            }
            manifest = build_manifest(dataset_name=name, split_name=split_name, frames=pool,
                                      class_names=class_names, evaluable=evaluable, n_list=list(cfg.n_list),
                                      draws=int(cfg.draws), base_seed=int(cfg.base_seed),
                                      min_area=float(cfg.min_area), header=header)
            path = out_dir / f"{name}_{split_name}.json"
            path.write_text(json.dumps(manifest, indent=1, default=str))
            _summary(manifest, path)


def _summary(m: dict, path: Path) -> None:
    print(f"\n== {m['dataset']} / {m['split']}: pool {m['pool']['frames']} frames, {m['pool']['groups']} groups "
          f"-> {path}")
    for name, info in m["per_class"].items():
        d0 = info["draws"][0]
        repeats = max(sum(r["video_repeat"] for r in d["references"]) for d in info["draws"]) if info["draws"] else 0
        test = m["test"]["frames_with_class"][name]
        print(f"  {name:<24} eligible {info['eligible_frames']:>5} frames / {info['eligible_groups']:>2} groups, "
              f"max N {max(d0['available_n'], default=0):>2}, repeats at max N {repeats:>2}, "
              f"test frames {test:>5}{'  N/A in test' if test == 0 else ''}")
    for d in m["frame_budget"]["draws"]:
        cov = {n: c["classes_covered"] for n, c in d["coverage"].items()}
        print(f"  frame budget draw {d['draw']}: classes covered by N {cov}")


if __name__ == "__main__":
    main()
