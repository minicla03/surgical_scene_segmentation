"""Compare the two output trees of golden.sh (old and new code): every result must be identical.

    python scripts/insid3/checks/compare_golden.py BEFORE AFTER [--parts runs calibration coco_val latency]

Run directories are matched by name: their last component is the fingerprint, which changes with the code.
- ``runs``: target arrays, probe fits, ``layout.json``, ``probes_summary.json``, evaluation (``results.json`` byte by
  byte, tables value by value);
- ``calibration``: chunks, ``selection.json``, official checks, episodes;
- ``coco_val``: folds and official checks;
- ``latency``: everything but the times: rows, setup values that are not times, label-map check against the runner.
Exit 0 if identical, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from fnmatch import fnmatch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_runs import compare, differing_arrays  # noqa: E402

ONLY = "*"        # --only: glob on the names of the run directories
PARTS = ("runs", "calibration", "coco_val", "latency")


def matched_dirs(before: Path, after: Path, problems: list[str]):
    """(name, before dir, after dir) of the single fingerprint directory under every name."""
    names = {p.name for root in (before, after) for p in root.iterdir() if p.is_dir()}
    for name in sorted(n for n in names if fnmatch(n, ONLY)):
        dirs = [[d for d in (root / name).glob("*/") if d.is_dir()] for root in (before, after)]
        if [len(d) for d in dirs] != [1, 1]:
            problems.append(f"{before.name}/{name}: {len(dirs[0])} directories before, {len(dirs[1])} after")
            continue
        yield name, dirs[0][0], dirs[1][0]


def same_json(a: Path, b: Path, problems: list[str], drop=()) -> None:
    if not (a.exists() and b.exists()):
        if a.exists() != b.exists():
            problems.append(f"{a if a.exists() else b}: on one side only")
        return
    x, y = json.loads(a.read_text()), json.loads(b.read_text())
    for k in drop:
        x.pop(k, None), y.pop(k, None)
    if json.dumps(x) != json.dumps(y):          # text: key order and NaN count
        problems.append(f"{b}: differs from {a}")


def same_npz(a: Path, b: Path, problems: list[str]) -> int:
    fa, fb = ({p.name for p in d.glob("*.npz")} for d in (a, b))
    if fa != fb or not fa:
        problems.append(f"{b}: files {sorted(fa)} vs {sorted(fb)}")
    for name in sorted(fa & fb):
        problems += [f"{b / name}: {line}" for line in differing_arrays(a / name, b / name)]
    return len(fa & fb)


def compare_runs_part(before: Path, after: Path, problems: list[str]) -> None:
    import pandas as pd  # noqa: PLC0415
    for name, a, b in matched_dirs(before, after, problems):
        print(f"-- {name}")
        if not compare(a, b):
            problems.append(f"{name}: run outputs differ")
        same_json(a / "layout.json", b / "layout.json", problems, drop=("fingerprint_id",))
        same_json(a / "probes_summary.json", b / "probes_summary.json", problems)
        ra, rb = a / "eval" / "results.json", b / "eval" / "results.json"
        if not ra.exists() or not rb.exists() or ra.read_bytes() != rb.read_bytes():
            problems.append(f"{name}: results.json missing or different")
        tables = sorted((a / "eval").glob("*.parquet"))
        for t in tables:
            other = b / "eval" / t.name
            if not other.exists() or not pd.read_parquet(t).equals(pd.read_parquet(other)):
                problems.append(f"{name}: {t.name} missing or different")
        print(f"evaluation: results.json and {len(tables)} tables compared")


def compare_calibration(before: Path, after: Path, problems: list[str]) -> None:
    for f in before.glob("episodes_*.json"):
        same_json(f, after / f.name, problems)
    for name, a, b in matched_dirs(before, after, problems):
        n = same_npz(a / "chunks", b / "chunks", problems)
        same_json(a / "selection.json", b / "selection.json", problems)
        check = [json.loads((d / "check_official.json").read_text()) for d in (a, b)]
        if any(c["identical"] != c["episodes"] for c in check):
            problems.append(f"{name}: official check {check}")
        print(f"-- {name}: {n} chunks, selection.json")


def compare_coco_val(before: Path, after: Path, problems: list[str]) -> None:
    for name, a, b in matched_dirs(before, after, problems):
        n = same_npz(a, b, problems)
        for kind in ("check_official.json", "check_official_crf.json"):
            check = [json.loads((d / kind).read_text()) for d in (a, b)]
            if any(c["identical"] != c["episodes"] for c in check):
                problems.append(f"{name}: {kind} {check}")
        print(f"-- {name}: {n} folds")


TIMES = ("_ms", "_s", "fps_", "peak_memory", "_s_all_cells", "ms_per_frame")


def _without_times(d: dict) -> dict:
    return {k: v for k, v in d.items() if not any(t in k for t in TIMES) and k not in ("host", "gpu", "std_ms")}


def compare_latency(before: Path, after: Path, problems: list[str]) -> None:
    for tree in ("latency", "latency_official"):
        x, y = (json.loads((root.parent / tree / "results.json").read_text()) for root in (before, after))
        rows = [[_without_times(r) for r in d["results"]] for d in (x, y)]
        setup = [{k: _without_times(v) for k, v in d["benchmark_insid3"]["setup"].items()} for d in (x, y)]
        for what, (p, q) in (("rows", rows), ("setup", setup)):
            if json.dumps(p) != json.dumps(q):
                problems.append(f"{tree}: {what} differ\n    {p}\n    {q}")
        worst = min(s["check_min_identical"] for s in setup[1].values())
        if worst != 1.0:
            problems.append(f"{tree}: label maps differ from the runner ({worst})")
        print(f"-- {tree}: {len(rows[0])} rows, setup of {sorted(setup[0])}, agreement with the runner {worst}")


def main() -> int:
    global ONLY
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--only", default=ONLY, help="glob on the names of the run directories")
    args = ap.parse_args()
    ONLY = args.only
    tools = dict(zip(PARTS, (compare_runs_part, compare_calibration, compare_coco_val, compare_latency)))
    problems: list[str] = []
    for part in args.parts:
        print(f"==== {part}")
        tools[part](args.before / part, args.after / part, problems)
    print("\n".join(f"PROBLEM {p}" for p in problems))
    print("GOLDEN IDENTICAL" if not problems else f"{len(problems)} PROBLEMS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
