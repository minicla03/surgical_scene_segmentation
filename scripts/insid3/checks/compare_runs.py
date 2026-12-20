"""Compare two INSID3 run directories array by array.

Every array of every target file (maps, binary counts, candidates, diagnostics, conflicts) and every probe fit
must be identical; the bookkeeping fields (fingerprint, time, GPU name) are not compared, but the two runs must
come from the same GPU model. Exit 0 if identical, 1 otherwise.

    python scripts/insid3/checks/compare_runs.py RUN_DIR_A RUN_DIR_B             # same targets (resume test)
    python scripts/insid3/checks/compare_runs.py CHECK_RUN REFERENCE --subset    # only the targets of the first one,
                                                                                 # and no probes (they are in the maps)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

BOOKKEEPING = {"fingerprint_id", "seconds", "gpu"}


def differing_arrays(a: Path, b: Path, skip: set[str] = BOOKKEEPING) -> list[str]:
    """Descriptions of the arrays of two ``.npz`` files that differ (NaN equals NaN)."""
    out = []
    with np.load(a) as x, np.load(b) as y:
        if "gpu" in skip and "gpu" in x.files and str(x["gpu"]) != str(y["gpu"]):
            return [f"GPU {x['gpu']} vs {y['gpu']}: not comparable"]
        keys, other = set(x.files) - skip, set(y.files) - skip
        if keys != other:
            return [f"fields {sorted(keys ^ other)} in one file only"]
        for k in sorted(keys):
            if x[k].shape != y[k].shape:
                out.append(f"{k}: shape {x[k].shape} vs {y[k].shape}")
            elif x[k].dtype != y[k].dtype:
                out.append(f"{k}: type {x[k].dtype} vs {y[k].dtype}")
            elif not np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f"):
                out.append(f"{k}: {float(np.mean(x[k] != y[k])):.2e} of the values differ")
    return out


def differing_probe(a: Path, b: Path) -> bool:
    x, y = (torch.load(p, weights_only=True)["fit"] for p in (a, b))
    return not (torch.equal(x["weight"], y["weight"]) and torch.equal(x["bias"], y["bias"]))


def compare(a: Path, b: Path, subset: bool = False) -> bool:
    fa, fb = ({p.name for p in (d / "targets").glob("*.npz")} for d in (a, b))
    ok = len(fa) > 0 and (fa <= fb if subset else fa == fb)
    print(f"targets: {len(fa)} vs {len(fb)}{'' if ok else '  (different sets)'}")
    for name in sorted(fa & fb):
        for line in differing_arrays(a / "targets" / name, b / "targets" / name):
            ok = False
            print(f"  DIFF {name} {line}")
    if not subset:
        pa, pb = ({p.name for p in (d / "probes").glob("*.pt")} for d in (a, b))
        ok &= pa == pb
        print(f"probes: {len(pa)} vs {len(pb)}")
        for name in sorted(pa & pb):
            if differing_probe(a / "probes" / name, b / "probes" / name):
                ok = False
                print(f"  DIFF probe {name}")
    print("IDENTICAL" if ok else "DIFFERENT")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--subset", action="store_true", help="the first run covers only some targets of the second")
    args = ap.parse_args()
    return 0 if compare(args.a, args.b, args.subset) else 1


if __name__ == "__main__":
    sys.exit(main())
