"""Compare two INSID3 run directories array by array (resume test, design doc 9.1).

Exit 0 if every target file and every probe fit hold identical arrays, 1 otherwise.
    python scripts/insid3/compare_runs.py RUN_DIR_A RUN_DIR_B
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ARRAYS = ("maps", "binary", "candidates", "forward_fallback", "seed_score", "merged_clusters", "conflicts",
          "num_clusters")


def main(a: Path, b: Path) -> int:
    fa = sorted(p.name for p in (a / "targets").glob("*.npz"))
    fb = sorted(p.name for p in (b / "targets").glob("*.npz"))
    ok = fa == fb and len(fa) > 0
    print(f"targets: {len(fa)} vs {len(fb)}{'' if fa == fb else '  (different sets)'}")
    for name in fa:
        if name not in fb:
            continue
        with np.load(a / "targets" / name) as x, np.load(b / "targets" / name) as y:
            for k in ARRAYS:
                if not np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f"):
                    ok = False
                    diff = float(np.mean(x[k] != y[k]))
                    print(f"  DIFF {name} {k}: {diff:.2e} of the values differ")
    pa = sorted(p.name for p in (a / "probes").glob("*.pt"))
    pb = sorted(p.name for p in (b / "probes").glob("*.pt"))
    ok &= pa == pb
    print(f"probes: {len(pa)} vs {len(pb)}")
    for name in pa:
        if name in pb:
            x = torch.load(a / "probes" / name, weights_only=True)["fit"]
            y = torch.load(b / "probes" / name, weights_only=True)["fit"]
            if not (torch.equal(x["weight"], y["weight"]) and torch.equal(x["bias"], y["bias"])):
                ok = False
                print(f"  DIFF probe {name}")
    print("IDENTICAL" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
