"""Aggregate the runs of one experiment (folds or seeds) into mean ± std tables.

Usage (after all the runs have finished; use the python of the project venv):

    /homes/cmininno/tesi/tesi_venv/bin/python cv_summary.py --group dsad_U-Net_lr1e-4_seeds
    /homes/cmininno/tesi/tesi_venv/bin/python cv_summary.py --group-regex '^dsad_.*_seeds$' --no-wandb

The runs are the W&B runs of the given group, set by start_experiment.py:
  * ``data.split.strategy=kfold``  -> one run per fold (``data.split.fold_index``);
  * ``experiment.seed_runs=true``  -> one run per training seed on a fixed split (``experiment.seed``).
If a fold / seed was run more than once, the latest *finished* run wins.

For every weight set (``best``, ``last``, ``test_best``, ``test_last``) the script writes, in
``--out`` (default ``cv_summary/<group>``):
  * ``<tag>_macro.csv``       macro metrics, one row per run + mean, std (ddof=1), n_valid;
  * ``<tag>_per_class.csv``   per-class metrics, one column per run + mean, std, n_valid;
  * ``<tag>_pred_pixels.csv`` pixels assigned to every class (also the N/A ones) and n_valid
                              (number of runs in which the class is evaluable);
and ``epochs.csv`` (best / stop epoch of every run). With several groups, ``overview.csv`` in
``--out-root`` has one row per group (mean ± std of the macro metrics).

N/A convention (docs/metrics_convention.md): a class that is not evaluable in a run has no
``final/*_per_class/<metric>/<class>`` key; it is left out of mean and std and does not count in
n_valid. A class never evaluable has n_valid = 0 and mean N/A.
Unless ``--no-wandb``, a W&B run ``<group>_summary`` (job_type ``cv_summary``) gets the tables and
the scalars ``cv/<tag>/<metric>_mean|_std|_n``.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

TAGS = ("best", "last", "test_best", "test_last")
PIXEL_METRICS = ("pred_pixels", "pred_pixel_percentage")
DEFAULT_ENTITY = "mininnoclaudio-unimore"
DEFAULT_PROJECT = "surgical_scene_segmentation"


# ---------------------------------------------------------------------------
# Pure helpers (no W&B): tested in test/test_cv_summary.py
# ---------------------------------------------------------------------------

def _get(config: dict, dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def replicate_key(config: dict) -> tuple[str, int] | None:
    """('fold', fold_index) for a K-fold run, ('seed', seed) for a seed run, else None."""
    if _get(config, "data.split.strategy") == "kfold":
        fold = _get(config, "data.split.fold_index")
        return None if fold is None else ("fold", int(fold))
    if _get(config, "experiment.seed_runs"):
        seed = _get(config, "experiment.seed")
        return None if seed is None else ("seed", int(seed))
    return None


def select_replicates(runs: Iterable[dict]) -> tuple[dict[int, dict], str, list[str]]:
    """Latest finished run of every fold / seed.

    ``runs``: dicts with ``name``, ``state``, ``created_at`` (sortable), ``config``, ``summary``.
    Returns ({index: run}, label 'fold' | 'seed', warnings).
    """
    chosen: dict[int, dict] = {}
    labels: set[str] = set()
    warnings: list[str] = []
    for run in sorted(runs, key=lambda r: r["created_at"]):
        key = replicate_key(run["config"])
        if key is None:
            continue
        if run["state"] != "finished":
            warnings.append(f"run '{run['name']}' is in state '{run['state']}': skipped")
            continue
        labels.add(key[0])
        if key[1] in chosen:
            warnings.append(f"{key[0]} {key[1]}: '{chosen[key[1]]['name']}' replaced by the later "
                            f"'{run['name']}'")
        chosen[key[1]] = run
    if len(labels) > 1:
        raise ValueError(f"group mixes fold runs and seed runs: {sorted(labels)}")
    return dict(sorted(chosen.items())), (labels.pop() if labels else ""), warnings


def _number(value: Any) -> float:
    """Float value of a summary entry; NaN for missing / None / non-numeric / 'NaN'."""
    if value is None or isinstance(value, bool):
        return math.nan
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def _stats(values: pd.DataFrame) -> pd.DataFrame:
    """mean, std (ddof=1, NaN with < 2 values) and n_valid over the columns, NaN excluded."""
    return pd.DataFrame({
        "mean": values.mean(axis=1, skipna=True),
        "std": values.std(axis=1, ddof=1, skipna=True),
        "n_valid": values.notna().sum(axis=1).astype(int),
    })


def macro_table(summaries: dict[str, dict], tag: str) -> pd.DataFrame:
    """Rows = runs (+ mean, std, n_valid), columns = macro metrics of final/<tag>/."""
    prefix = f"final/{tag}/"
    metrics = sorted({k[len(prefix):] for s in summaries.values() for k in s
                      if k.startswith(prefix) and "/" not in k[len(prefix):]})
    per_run = pd.DataFrame(
        {name: {m: _number(s.get(prefix + m)) for m in metrics} for name, s in summaries.items()},
        index=metrics,
    )
    if per_run.empty:
        return pd.DataFrame()
    return pd.concat([per_run, _stats(per_run)], axis=1).T


def per_class_table(summaries: dict[str, dict], tag: str,
                    metrics_filter: Iterable[str] | None = None,
                    exclude: Iterable[str] = PIXEL_METRICS) -> pd.DataFrame:
    """Rows = (metric, class), columns = runs + mean, std, n_valid. Missing key = N/A."""
    prefix = f"final/{tag}_per_class/"
    exclude = set(exclude)
    keep = None if metrics_filter is None else set(metrics_filter)
    index: set[tuple[str, str]] = set()
    for s in summaries.values():
        for k in s:
            if k.startswith(prefix):
                metric, _, cls = k[len(prefix):].partition("/")
                if cls and metric not in exclude and (keep is None or metric in keep):
                    index.add((metric, cls))
    rows = sorted(index)
    if not rows:
        return pd.DataFrame()
    per_run = pd.DataFrame(
        {name: [_number(s.get(f"{prefix}{m}/{c}")) for m, c in rows] for name, s in summaries.items()},
        index=pd.MultiIndex.from_tuples(rows, names=["metric", "class"]),
    )
    return pd.concat([per_run, _stats(per_run)], axis=1)


def pred_pixels_table(summaries: dict[str, dict], tag: str) -> pd.DataFrame:
    """Pixels assigned to every class, with n_valid = runs in which the class is evaluable.

    A class is evaluable in a run when it has a Dice value there (final/<tag>_per_class/dice/...).
    """
    pixels = per_class_table(summaries, tag, metrics_filter=PIXEL_METRICS, exclude=())
    if pixels.empty:
        return pixels
    prefix = f"final/{tag}_per_class/dice/"
    pixels = pixels.drop(columns="n_valid")
    pixels["n_valid"] = [
        sum(1 for s in summaries.values() if not math.isnan(_number(s.get(prefix + cls))))
        for _, cls in pixels.index
    ]
    return pixels


def epochs_table(summaries: dict[str, dict]) -> pd.DataFrame:
    keys = ("final/best_epoch", "final/last_epoch", "final/test_best_epoch", "final/test_last_epoch")
    table = pd.DataFrame({name: {k.split("/", 1)[1]: _number(s.get(k)) for k in keys}
                          for name, s in summaries.items()}).T
    return table.dropna(axis=1, how="all")


def format_mean_std(mean: float, std: float, n: int, digits: int = 4) -> str:
    if n == 0 or math.isnan(mean):
        return "N/A"
    if n < 2 or math.isnan(std):
        return f"{mean:.{digits}f} (n={n})"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def summarize(summaries: dict[str, dict]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for tag in TAGS:
        for kind, fn in (("macro", macro_table), ("per_class", per_class_table),
                         ("pred_pixels", pred_pixels_table)):
            table = fn(summaries, tag)
            if not table.empty:
                tables[f"{tag}_{kind}"] = table
    tables["epochs"] = epochs_table(summaries)
    return tables


def overview_row(group: str, n_runs: int, tables: dict[str, pd.DataFrame],
                 tags: Iterable[str] = ("best", "test_best", "test_last")) -> dict[str, Any]:
    row: dict[str, Any] = {"group": group, "n_runs": n_runs}
    for tag in tags:
        macro = tables.get(f"{tag}_macro")
        if macro is None:
            continue
        for metric in macro.columns:
            row[f"{tag}/{metric}"] = format_mean_std(
                macro.at["mean", metric], macro.at["std", metric], int(macro.at["n_valid", metric]))
    return row


# ---------------------------------------------------------------------------
# W&B
# ---------------------------------------------------------------------------

def _run_record(run) -> dict:
    return {"name": run.name, "id": run.id, "state": run.state, "created_at": run.created_at,
            "config": dict(run.config), "summary": dict(run.summary), "group": run.group}


def fetch_groups(api, path: str, group: str | None, group_regex: str | None) -> dict[str, list[dict]]:
    filters = {"group": group} if group else {"group": {"$regex": group_regex}}
    out: dict[str, list[dict]] = {}
    for run in api.runs(path, filters=filters):
        if run.job_type == "cv_summary" or (run.name or "").endswith("_summary"):
            continue
        out.setdefault(run.group, []).append(_run_record(run))
    return dict(sorted(out.items()))


def log_to_wandb(entity: str, project: str, group: str, label: str,
                 tables: dict[str, pd.DataFrame], runs: dict[int, dict]) -> None:
    import wandb
    run = wandb.init(entity=entity, project=project, group=group, name=f"{group}_summary",
                     job_type="cv_summary", config={"replicates": label,
                                                    "runs": [r["name"] for r in runs.values()]})
    try:
        scalars = {}
        for tag in TAGS:
            macro = tables.get(f"{tag}_macro")
            if macro is None:
                continue
            for metric in macro.columns:
                for stat, suffix in (("mean", "_mean"), ("std", "_std"), ("n_valid", "_n")):
                    value = macro.at[stat, metric]
                    if not pd.isna(value):
                        scalars[f"cv/{tag}/{metric}{suffix}"] = float(value)
        run.summary.update(scalars)
        try:
            run.log({f"tables/{name}": wandb.Table(dataframe=t.reset_index())
                     for name, t in tables.items()})
        except Exception as exc:  # noqa: BLE001 - the CSV files are already saved
            print(f"[warning] could not log the tables to W&B ({exc})", flush=True)
    finally:
        run.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--group", help="W&B group of the fold / seed runs.")
    target.add_argument("--group-regex", help="Regex on the W&B group: summarise every match.")
    parser.add_argument("--entity", default=DEFAULT_ENTITY)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--out", default=None,
                        help="Directory for the CSV tables (one group; default cv_summary/<group>).")
    parser.add_argument("--out-root", default="cv_summary",
                        help="Parent directory: cv_summary/<group>/ for every group, overview.csv.")
    parser.add_argument("--n-runs", type=int, default=None,
                        help="Expected number of folds / seeds (warns if fewer).")
    parser.add_argument("--no-wandb", action="store_true", help="Only print and save CSV, no summary run.")
    args = parser.parse_args(argv)

    import wandb
    api = wandb.Api(timeout=120)
    groups = fetch_groups(api, f"{args.entity}/{args.project}", args.group, args.group_regex)
    if not groups:
        print(f"No runs found for {args.group or args.group_regex!r}.", file=sys.stderr)
        return 1

    overview = []
    for group, records in groups.items():
        runs, label, warnings = select_replicates(records)
        print(f"\n== {group} ==  {len(runs)} {label or 'replicate'} runs: "
              f"{[r['name'] for r in runs.values()]}")
        for w in warnings:
            print(f"[warning] {w}")
        if not runs:
            print(f"[warning] no fold / seed runs found in group '{group}'")
            continue
        if args.n_runs and len(runs) < args.n_runs:
            print(f"[warning] only {len(runs)} of {args.n_runs} runs")

        summaries = {f"{label}{idx}": r["summary"] for idx, r in runs.items()}
        tables = summarize(summaries)
        out = Path(args.out) if (args.out and args.group) else Path(args.out_root) / group
        out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv")
        if "test_best_macro" in tables:
            print(tables["test_best_macro"].loc[["mean", "std", "n_valid"]].round(4).to_string())
        print(f"CSV saved in {out}")
        overview.append(overview_row(group, len(runs), tables))
        if not args.no_wandb:
            log_to_wandb(args.entity, args.project, group, label, tables, runs)

    if len(overview) > 1:
        frame = pd.DataFrame(overview).set_index("group")
        name = "overview.csv" if not args.group_regex else \
            f"overview_{re.sub(r'[^A-Za-z0-9]+', '_', args.group_regex).strip('_')}.csv"
        Path(args.out_root).mkdir(parents=True, exist_ok=True)
        frame.to_csv(Path(args.out_root) / name)
        print(f"\nOverview saved in {Path(args.out_root) / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
