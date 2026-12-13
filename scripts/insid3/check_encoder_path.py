"""Equivalence check of the encoder-study path (design doc 11.3).

A run with ``encoder=dinov3_l`` (encoders.DenseHub around our DINOv3-L, paper values from
configs/insid3/encoder/dinov3_l.yaml) must give, on the targets it covers, exactly the outputs of the
existing campaign run built with the official hub model: every array of every target file (INSID3 maps
with bilinear and CRF, probe maps, binary masks, candidates, cluster counts, conflicts), except the
bookkeeping fields.

    python scripts/insid3/check_encoder_path.py <check run dir> <reference run dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SKIP = {"fingerprint_id", "seconds", "gpu"}


def main() -> int:
    check, ref = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted((check / "targets").glob("*.npz"))
    if not files:
        raise SystemExit(f"{check}: no target files")
    bad = 0
    for f in files:
        with np.load(f) as a, np.load(ref / "targets" / f.name) as b:
            if str(a["gpu"]) != str(b["gpu"]):
                raise SystemExit(f"{f.name}: GPU {a['gpu']} vs {b['gpu']}: not comparable")
            keys = set(a.files) - SKIP
            if keys != set(b.files) - SKIP:
                print(f"{f.name}: fields differ {sorted(keys ^ (set(b.files) - SKIP))}")
                bad += 1
                continue
            diff = [k for k in sorted(keys) if a[k].shape != b[k].shape
                    or not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f")]   # NaN = no seed
            if diff:
                bad += 1
                detail = {k: (int((a[k] != b[k]).sum()) if a[k].shape == b[k].shape else "shape") for k in diff}
                print(f"{f.name}: DIFFERENT {detail}")
            else:
                print(f"{f.name}: identical")
    print(f"{len(files) - bad}/{len(files)} targets identical")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
