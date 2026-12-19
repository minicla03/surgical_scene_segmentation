"""Pre-registered analysis of the INSID3 study (design doc 8.5; statistics: src/insid3/analysis.py).

    python scripts/insid3/reports/analysis.py                       # campaign: test split, refuses incomplete grids
    python scripts/insid3/reports/analysis.py --eval-split val --pilot --datasets cholec_seg8k --tag pilot

Finds, for every expected (dataset, split), the single evaluated run directory under the runs root
(``eval/results.json`` present), checks that every (dataset, split, protocol, N, draw) cell exists,
checks that the statistics recomputed from the per-image tables equal the evaluation's ``results.json``,
then writes curves, paired comparisons with bootstrap CIs, figures and a report, and logs them to a W&B
run (``job_type`` = ``insid3_analysis``). ``--pilot`` allows an incomplete grid and labels every output
as not pre-registered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.analysis import (B_DEFAULT, MAIN_INSID3, bootstrap_dataset, check_grid, comparison_table,  # noqa: E402
                                 curve_table, load_split, metrics_from_weights, protocol_table)
from src.insid3.params import load_config  # noqa: E402
from src.insid3.protocols import Cell  # noqa: E402
from src.insid3.results import find_runs, study_datasets  # noqa: E402

TOL = 1e-5   # MetricManager works in float32


def campaign_runs(root: Path, eval_split: str, tag: str, expected: dict[str, list[str]], *, main: dict | None = None) -> dict:
    """{(dataset, split): run} of one tag; ``main``: the runs that the runs of an extra tag must match one to one."""
    found = {(ds, r.split): r for ds, splits in expected.items()
             for r in find_runs(root, ds, eval_split=eval_split, tags=(tag or None,), splits=splits)}
    if main is not None and found.keys() != main.keys():
        raise SystemExit(f"runs tagged {tag} and main runs differ: {sorted(found.keys() ^ main.keys())}")
    return found


def check_against_results(data, results) -> list[str]:
    """Recomputed (no resampling) metrics must equal the evaluation's results.json."""
    p = metrics_from_weights(data, np.ones(len(data.videos)))
    errors = []
    for ci, cell in enumerate(data.cells):
        for mi, method in enumerate(data.methods):
            r = results[cell][method]
            ref = {"dice_classwise": r["metrics"].get("dice_classwise"), "dice_acc": r["metrics"].get("dice_acc"),
                   "paper_miou": r["paper"]["miou"]}
            for metric, value in ref.items():
                ours = float(p[metric][ci, mi])
                value = float("nan") if value is None else float(value)
                if not (np.isnan(ours) and np.isnan(value)) and not abs(ours - value) <= TOL:
                    errors.append(f"{data.dataset}/{data.split} {cell} {method} {metric}: {ours} vs {value}")
    return errors


def figure_curves(curves: pd.DataFrame, out: Path, banner: str) -> list[Path]:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    paths = []
    for (ds, metric), sub in curves.groupby(["dataset", "metric"]):
        protocols = sorted(sub.protocol.unique())
        fig, axes = plt.subplots(1, len(protocols), figsize=(5 * len(protocols), 3.6), squeeze=False)
        for ax, protocol in zip(axes[0], protocols):
            s = sub[sub.protocol == protocol]
            for method, m in s.groupby("method"):
                m = m.sort_values("N")
                ax.plot(m.N, m.value, marker="o", label=method)
                ax.fill_between(m.N, m.ci_low, m.ci_high, alpha=.2)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(s.N.unique()), sorted(s.N.unique()))
            ax.set_title(f"{ds} | {protocol}", fontsize=10)
            ax.set_xlabel("N")
            ax.set_ylabel(metric)
            ax.grid(alpha=.3)
        axes[0][-1].legend(fontsize=8)
        fig.suptitle(banner, fontsize=9, color="red" if banner else "black")
        fig.tight_layout()
        path = out / f"curve_{ds}_{metric}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    exp = load_config("experiment")
    ap.add_argument("--runs-root", type=Path, default=Path(exp.out_root))
    ap.add_argument("--out-root", type=Path, default=paths.ANALYSIS)
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pilot", action="store_true", help="allow an incomplete grid; outputs labelled as pilot")
    ap.add_argument("--datasets", nargs="*", default=None, help="pilot only: subset of datasets")
    ap.add_argument("--bootstrap", type=int, default=B_DEFAULT)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--extra-tags", nargs="*", default=[],
                    help="runs with extra N merged into the grid (e.g. n5: N=5 amendment of 2026-12-10)")
    args = ap.parse_args()
    if (args.datasets or args.eval_split != "test" or args.tag or args.bootstrap != B_DEFAULT) and not args.pilot:
        raise SystemExit("--datasets / --eval-split / --tag / --bootstrap change the pre-registered analysis: add --pilot")

    expected = {d: info.splits for d, info in study_datasets(args.datasets or None).items()}
    found = campaign_runs(args.runs_root, args.eval_split, args.tag, expected)
    extra = [campaign_runs(args.runs_root, args.eval_split, "_".join(t for t in (args.tag, e) if t), expected, main=found)
             for e in args.extra_tags]
    runs = {key: [run] + [e[key] for e in extra] for key, run in found.items()}
    loaded = {key: load_split(r) for key, r in runs.items()}
    n_list = sorted({Cell.parse(c).n for d, _ in loaded.values() for c in d.cells} | set(exp.n_list))
    missing = check_grid([d for d, _ in loaded.values()], expected, list(exp.protocols), n_list, int(exp.draws))
    if missing and not args.pilot:
        raise SystemExit(f"incomplete grid, {len(missing)} cells missing (first: {missing[:5]}): refusing to run")
    errors = [e for d, r in loaded.values() for e in check_against_results(d, r)]
    if errors:
        raise SystemExit("recomputed metrics differ from results.json:\n  " + "\n  ".join(errors[:20]))

    banner = "PILOT - not the pre-registered result" if args.pilot else ""
    name = (f"{args.eval_split}" + (f"_{args.tag}" if args.tag else "") + "".join(f"+{e}" for e in args.extra_tags)
            + ("_pilot" if args.pilot else ""))
    out = args.out_root / name
    out.mkdir(parents=True, exist_ok=True)

    curves, main_cmp, crf_cmp, proto = [], [], [], []
    for ds in expected:
        splits = [loaded[(ds, sp)][0] for sp in expected[ds] if (ds, sp) in loaded]
        if not splits:
            continue
        point, boot, methods = bootstrap_dataset(splits, b=args.bootstrap)
        curves.append(curve_table(ds, point, boot, methods))
        main_cmp.append(comparison_table(ds, point, boot, methods, MAIN_INSID3, "probe", "insid3_crf - probe"))
        crf_cmp.append(comparison_table(ds, point, boot, methods, "insid3_crf", "insid3_bilinear",
                                        "insid3_crf - insid3_bilinear"))
        proto.append(protocol_table(ds, point, boot, methods))
    tables = {"curves": pd.concat(curves), "insid3_vs_probe": pd.concat(main_cmp),
              "crf_vs_bilinear": pd.concat(crf_cmp), "per_class_vs_frame_budget": pd.concat(proto)}
    for key, df in tables.items():
        df.to_csv(out / f"{key}.csv", index=False)
    figures = figure_curves(tables["curves"], out, banner)

    inputs = {f"{d}/{s}": " + ".join(str(r.path) for r in rs) for (d, s), rs in runs.items()}
    lines = [f"# INSID3 analysis ({name})", ""]
    if banner:
        lines += [f"**{banner}.**", ""]
    if args.extra_tags:
        lines += [f"Grid extended with the runs tagged {', '.join(args.extra_tags)} (N=5 added on 2026-12-10, after the "
                  "pre-registration and before any N=5 result, to report the 5-shot setting of the in-context "
                  "segmentation literature). Same references: N=5 is the 5-prefix of the same sequences.", ""]
    lines += [f"Bootstrap B = {args.bootstrap}, seed 0, over test videos (stratified by split).",
              f"Missing cells: {len(missing)}.", "", "## Main comparison: INSID3 (CRF) - linear probe", ""]
    m = tables["insid3_vs_probe"]
    main_rows = m[m.metric.isin(["dice_classwise", "paper_miou"])].round(4)
    try:
        table_text = main_rows.to_markdown(index=False)
    except ImportError:                       # tabulate not installed: plain text in a code block
        table_text = "```\n" + main_rows.to_string(index=False) + "\n```"
    lines += [table_text, "",
              "## Inputs", ""] + [f"- {k}: `{v}`" for k, v in inputs.items()]
    (out / "report.md").write_text("\n".join(lines))
    (out / "inputs.json").write_text(json.dumps({"runs": inputs, "missing_cells": missing}, indent=1))
    print("\n".join(lines[:40]))
    print(f"\n[analysis] written to {out}")

    if not args.no_wandb:
        import wandb  # noqa: PLC0415
        from src.insid3.context import benchmark_cfg  # noqa: PLC0415
        wcfg = benchmark_cfg().logging.wandb
        digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:10]
        run = wandb.init(project=wcfg.project, entity=wcfg.entity, id=f"insid3-analysis-{name.replace('+', '-')}-{digest}",
                         resume="allow", name=f"insid3-analysis-{name}", job_type="insid3_analysis",
                         group="insid3-analysis", tags=["insid3_study", "analysis"] + (["pilot"] if args.pilot else []),
                         config={"inputs": inputs, "bootstrap": args.bootstrap, "seed": 0, "pilot": args.pilot,
                                 "missing_cells": len(missing)})
        run.log({**{f"tables/{k}": wandb.Table(dataframe=v.reset_index(drop=True)) for k, v in tables.items()},
                 **{f"figures/{p.stem}": wandb.Image(str(p)) for p in figures}})
        art = wandb.Artifact(f"insid3-analysis-{name.replace('+', '-')}", type="insid3-analysis")
        art.add_dir(str(out))
        run.log_artifact(art)
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
