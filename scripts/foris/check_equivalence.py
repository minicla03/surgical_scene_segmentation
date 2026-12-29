"""FoRIS with stored results (src/foris/fast.py) against the untouched official ``segment`` on real frames.

    sbatch --job-name=foris-check-cholec-fold0 scripts/insid3/slurm/gpu.sh scripts/foris/check_equivalence.py --part 0/2

For every query (class, reference list of the runs, target), CRF at the frame size as in the runs:
- ``joint``: features of the official batch (references and target together). Must be identical;
- ``runs``: as in the runs, every image encoded once and one target used by many queries. Only the encoder batch differs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.foris.fast import FastFoRIS  # noqa: E402
from src.foris.manifests import cells_of  # noqa: E402
from src.foris.model import build_model  # noqa: E402
from src.insid3 import paths  # noqa: E402
from src.insid3.context import BenchmarkContext  # noqa: E402
from src.insid3.protocols import protocol  # noqa: E402


def iou(a, b) -> float:
    return float((a & b).sum() / (a | b).sum().clamp_min(1))


def clock() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cholec_seg8k")
    ap.add_argument("--group", default="video18")
    ap.add_argument("--split", default="fold0")
    ap.add_argument("--targets", type=int, default=3)
    ap.add_argument("--part", default="0/1", help="i/n: this job takes one query in n")
    args = ap.parse_args()
    part, parts = (int(v) for v in args.part.split("/"))
    torch.manual_seed(0)
    context = BenchmarkContext.load(args.dataset)
    manifest = json.loads((paths.FORIS_MANIFESTS / args.group / f"{args.dataset}_{args.split}.json").read_text())
    fast = FastFoRIS(build_model())
    m = fast.model
    print(torch.cuda.get_device_name(0), flush=True)

    # one list per (strategy, N): INCISE and the first random list
    cells = [c for c in cells_of(manifest) if c.draw in (0, 1)]
    queries = [(cls, refs) for c in cells for cls, refs in protocol(c.protocol).queries(manifest, c, context.class_ids).items()]
    queries = sorted(set(queries))[part::parts]
    frames = sorted(f for f in context.index_of if context.group(f) == args.group)
    targets = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, args.targets)]
    refs = {}
    for cls, names in queries:
        for f in names:
            if (f, cls) not in refs:
                s = context.sample(f)
                pil, mask = Image.fromarray(s["image"]), torch.from_numpy(np.asarray(s["mask"]) == cls)
                refs[f, cls] = (pil, mask, *fast.load_reference(pil, mask))
    features = {}
    for (f, _), r in refs.items():
        if f not in features:
            features[f] = fast.encode(r[2][None])[0]
    rows = []
    for t, frame in enumerate(targets):
        s = context.sample(frame)
        image, labels = Image.fromarray(s["image"]), torch.from_numpy(np.asarray(s["mask"])).cuda()
        mine = queries[t::len(targets)]                       # the official code is slow: every query on one target
        shared, stored = fast.prepare_target(image), []
        for cls, names in mine:
            t0 = clock()
            p = fast.predict(shared, torch.stack([features[f] for f in names]), torch.stack([refs[f, cls][3] for f in names]))
            stored.append((p, clock() - t0))
        for (cls, names), (p, seconds) in zip(mine, stored):
            for f in names:
                m.set_reference(*refs[f, cls][:2])
            m.set_target(image)
            t0 = clock()
            official = m.segment()
            t_official = clock() - t0
            joint = fast.encode(torch.stack([refs[f, cls][2] for f in names] + [shared.image]))
            q = fast.predict(fast.target(shared.image, shared.orig_size, joint[-1:]), joint[:-1],
                             torch.stack([refs[f, cls][3] for f in names]))
            gt = labels == cls
            rows.append(dict(n=len(names), present=bool(gt.any()), joint=bool(torch.equal(q.masks["crf"], official)),
                             agree=float((p.masks["crf"] == official).float().mean()), iou_o=iou(official, gt),
                             iou_r=iou(p.masks["crf"], gt), t_o=t_official, t=seconds, debiased=p.debiased,
                             fraction=float(official.float().mean())))
            print(json.dumps({"class": context.class_names[cls], "target": frame, **rows[-1]}), flush=True)
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    here = a["present"]
    print(f"\n{len(rows)} queries. joint batch identical: {a['joint'].sum()}/{len(rows)}")
    print(f"as in the runs: identical pixels min {a['agree'].min():.6f}, mean {a['agree'].mean():.6f}; "
          f"masks below 99.9%: {(a['agree'] < .999).sum()}; mean IoU official {a['iou_o'][here].mean():.4f}, runs {a['iou_r'][here].mean():.4f}")
    print(f"seconds per query: official {a['t_o'].mean():.2f}, runs {a['t'].mean():.2f} (median {np.median(a['t']):.2f})")
    print(f"clusterings {dict(fast.memo.count)}, largest rounding {fast.memo.largest_rounding:.1e}")
    ok = bool(a["joint"].all() and (a["agree"] >= .999).all())
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1              # the runs are submitted with --dependency=afterok on this job


if __name__ == "__main__":
    sys.exit(main())
