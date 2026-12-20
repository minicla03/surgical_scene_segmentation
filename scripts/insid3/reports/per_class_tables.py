"""Paper IoU per class on the test set: supervised baselines vs INSID3 (per class, CRF) at N = 1, 5, 16.

Reads saved evaluations only. Writes confronto_per_classe.{md,csv} (texts in Italian):
    python scripts/insid3/reports/per_class_tables.py [--out DIR]
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.protocols import Cell  # noqa: E402
from src.insid3.results import Run, StudyDataset, find_baselines, find_runs, study_datasets  # noqa: E402
from src.insid3.tables import SHOWN, class_key, is_number, load_scores, mean_sd  # noqa: E402

METHOD = "insid3_crf"


def frames_with_class(runs: list[Run]) -> dict[str, int]:
    """Test frames that contain each class, over the splits."""
    out: dict[str, int] = {}
    for run in runs:
        if run.tag is None:
            c = run.table("paper_counts", [METHOD])
            c = c[(c.cell == Cell("per_class", 0, 1).key()) & ((c.tp + c.fn) > 0)]
            for i, n in c.groupby("class_id").frame_id.nunique().items():
                key = class_key(run.layout["class_names"][i])
                out[key] = out.get(key, 0) + int(n)
    return out


def per_class_iou(info: StudyDataset, runs: list[Run]) -> tuple[dict[str, str], dict[tuple[str, str], tuple[float, float]]]:
    """Classes {key: INSID3 name} in the order of the runs, and {(class key, model): (mean, SD)}. A unit without the
    class (not in its test frames) does not count."""
    scores = load_scores(runs, [METHOD])
    shown: dict[str, str] = {}
    table = {}
    for n in SHOWN:
        units = scores.values[("per_class", n, METHOD)]
        names = [c for v in units.values() for c in v[0].iou if all(is_number(s.iou[c]) for s in v)]
        shown.update({class_key(c): c for c in names if class_key(c) not in shown})
        for c in dict.fromkeys(names):
            table[(class_key(c), f"INSID3 N={n}")] = mean_sd(
                {u: [s.iou[c] for s in v] for u, v in units.items() if all(is_number(s.iou[c]) for s in v)})
    for model, label in info.baselines.items():
        units = {b.unit: {class_key(c): v for c, v in b.meta["paper_iou"].items()}
                 for b in find_baselines(paths.BASELINES, info.name, model)}
        if len(units) != info.baseline_units["n"]:
            raise SystemExit(f"{info.name}/{model}: {len(units)} evaluations, expected {info.baseline_units['n']}")
        for c in shown:
            table[(c, label)] = mean_sd({u: [iou[c]] for u, iou in units.items() if is_number(iou[c])})
    return shown, table


def mean_over(table: dict, classes, model: str) -> float:
    return st.mean(table[(c, model)][0] for c in classes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.REPORTS)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rows, md = [], ["# IoU per classe sul test: baseline vincitrici e INSID3\n"]
    for info in study_datasets().values():
        runs = find_runs(paths.RUNS, info.name)
        frames = frames_with_class(runs)
        shown, table = per_class_iou(info, runs)
        models = [*info.baselines.values(), *(f"INSID3 N={n}" for n in SHOWN)]
        lines = [(name.replace("_", " ").capitalize() if name.islower() else name, frames[c], [table[(c, m)][0] for m in models])
                 for c, name in shown.items()]
        lines.append(("**mIoU**", "", [mean_over(table, shown, m) for m in models]))
        if info.leave_out:
            rest = [c for c in shown if c != info.leave_out]
            lines.append((f"**mIoU senza {info.leave_out.replace('_', ' ')}**", "", [mean_over(table, rest, m) for m in models]))
        md += [f"## {info.title}\n", "| Classe | Frame | " + " | ".join(models) + " |", "|---|---:|" + "---:|" * len(models)]
        md += [f"| {name} | {n} | " + " | ".join(f"**{x:.3f}**" if x == max(v) else f"{x:.3f}" for x in v) + " |"
               for name, n, v in lines]
        md.append("")
        rows += [{"dataset": info.title, "classe": name, "frame": frames[c], "modello": m,
                  "iou": table[(c, m)][0], "sd": table[(c, m)][1]} for c, name in shown.items() for m in models]
    md.append("IoU per classe come nel paper di INSID3 (conteggi sommati sui frame che contengono la classe), sfondo escluso. "
              "Baseline: media su 4 fold (CholecSeg8k) o 3 seed. INSID3: DINOv3-L con CRF, N immagini per classe, media su 5 "
              "estrazioni (CholecSeg8k: × 4 fold). Grassetto: valore più alto della riga. Deviazioni standard in "
              "confronto_per_classe.csv.")
    (out / "confronto_per_classe.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(out / "confronto_per_classe.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
