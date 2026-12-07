"""Check that the benchmark metrics give the same numbers in two Python environments.

The INSID3 runs compute their metrics in the insid3 conda env (torch 2.14, numpy 2), the
supervised benchmark in tesi_venv (torch 2.1, numpy 1). This script feeds MetricManager, built
exactly as start_experiment.py builds it from each dataset's training config, with deterministic
predictions and targets (structured blobs, not just noise, so that HD95 / ASSD are meaningful),
and writes every metric to JSON. Run it in both envs and compare with ``--compare``.

    <env-a>/python scripts/insid3/metric_env_check.py --out a.json
    <env-b>/python scripts/insid3/metric_env_check.py --out b.json
    python scripts/insid3/metric_env_check.py --compare a.json b.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATASETS = {  # name: (num_classes, excluded class ids, height, width)
    "cholec_seg8k": (13, [7, 8, 11, 12], 120, 213),
    "dsad": (8, [], 96, 120),
    "sarrarp50": (10, [], 96, 168),
}


def _maps(num_classes: int, h: int, w: int, n_images: int, seed: int):
    """Deterministic class maps made of rectangles, plus a perturbed copy as prediction."""
    import numpy as np  # local: the env under test provides it
    rng = np.random.RandomState(seed)  # legacy generator: identical stream across numpy 1 and 2
    targets, preds = [], []
    for _ in range(n_images):
        t = np.zeros((h, w), dtype=np.int64)
        for _ in range(8):
            c = rng.randint(0, num_classes)
            y0, x0 = rng.randint(0, h - 10), rng.randint(0, w - 10)
            t[y0:y0 + rng.randint(5, h // 2), x0:x0 + rng.randint(5, w // 2)] = c
        p = t.copy()
        shift = rng.randint(-4, 5)
        p = np.roll(p, shift, axis=1)
        flip = rng.rand(h, w) < 0.05
        p[flip] = rng.randint(0, num_classes, size=int(flip.sum()))
        targets.append(t)
        preds.append(p)
    return np.stack(targets), np.stack(preds)


def run(out: Path) -> None:
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    from src.metrics.metric_manager import MetricManager

    results = {"env": {"torch": torch.__version__, "numpy": np.__version__}}
    for name, (num_classes, excluded, h, w) in DATASETS.items():
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
            cfg = compose(config_name="config", overrides=[f"dataset=baseline/{name}", f"training=baseline/{name}"])
        metrics = {k: instantiate(v) for k, v in cfg.evaluation.metrics.items()}
        mm = MetricManager(metrics=metrics, num_classes=num_classes, dataset_name=name,
                           excluded_classes=excluded)
        targets, preds = _maps(num_classes, h, w, n_images=12, seed=0)
        for i in range(0, len(targets), 4):  # batches of 4
            t = torch.from_numpy(targets[i:i + 4]).unsqueeze(1)
            p = torch.nn.functional.one_hot(torch.from_numpy(preds[i:i + 4]), num_classes).permute(0, 3, 1, 2).float()
            mm.update(p, t, extra=True)
        values = {**mm.compute(), **{f"per_class/{k}": v for k, v in mm.compute_per_class().items()}}
        results[name] = {k: (None if isinstance(v, float) and math.isnan(v) else float(v)) for k, v in values.items()}
    out.write_text(json.dumps(results, indent=1, sort_keys=True))
    print(f"wrote {out}: torch {torch.__version__}, numpy {np.__version__}")


def compare(a: Path, b: Path, tol: float) -> int:
    ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
    print(f"A: {ra.pop('env')}\nB: {rb.pop('env')}")
    worst, n, bad = 0.0, 0, []
    for ds in DATASETS:
        if set(ra[ds]) != set(rb[ds]):
            bad.append(f"{ds}: different keys {sorted(set(ra[ds]) ^ set(rb[ds]))}")
            continue
        for k in ra[ds]:
            va, vb = ra[ds][k], rb[ds][k]
            n += 1
            if va is None or vb is None:
                if va is not vb:
                    bad.append(f"{ds}/{k}: {va} vs {vb}")
                continue
            d = abs(va - vb)
            worst = max(worst, d)
            # absolute tolerance, or relative 1e-6 (float32 rounding of large distances such as HD95)
            if d > tol and d > 1e-6 * max(abs(va), abs(vb)):
                bad.append(f"{ds}/{k}: {va} vs {vb} (diff {d:.3g})")
    print(f"{n} values compared, max abs difference {worst:.3g}, tolerance {tol:g} absolute or 1e-6 relative")
    for line in bad:
        print("MISMATCH", line)
    print("IDENTICAL within tolerance" if not bad else f"{len(bad)} MISMATCHES")
    return 1 if bad else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--tol", type=float, default=1e-6)
    args = parser.parse_args()
    if args.compare:
        sys.exit(compare(*args.compare, tol=args.tol))
    run(args.out)


if __name__ == "__main__":
    main()
