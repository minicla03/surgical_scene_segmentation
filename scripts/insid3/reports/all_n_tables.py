"""INSID3 and linear probe for every N, per-class and frame-budget protocols: every encoder of the study (test).

Reads saved evaluations only:  python scripts/insid3/reports/all_n_tables.py [--out DIR]
Writes (texts in Italian, as used in the thesis work)
- tabelle_tutti_n.md: official DINOv3-L, with the metrics over the covered classes as a detail;
- tabelle_encoder.{md,csv}: the same tables for every encoder, plus a summary;
- tabelle_encoder_1_5_16.md: the summary at N = 1, 5, 16.
In the main tables a class without references counts 0.
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.insid3 import paths  # noqa: E402
from src.insid3.encoders import ENCODERS, FAMILIES  # noqa: E402
from src.insid3.results import StudyDataset, find_runs, study_datasets  # noqa: E402
from src.insid3.tables import NS, SHOWN, Scores, html_table, load_scores  # noqa: E402

METHODS = {"insid3_crf": "INSID3", "probe": "Probe lineare"}
PROTOCOLS = {"per_class": "Per classe (N immagini per ogni classe)", "frame_budget": "A budget (N frame in totale)"}
OFFICIAL = "dinov3_l"           # the main campaign, run without a study encoder
FIRST = ("dinov3_l", "dinov3_b", "dinov3_s", "surgenetxl_l", "surgenetxl_b", "surgenetxl_s", "lemonfm_s4", "lemonfm_s3")


def encoder_labels() -> dict[str, str]:
    """Rows of the encoder tables: the published order, then any encoder added to the registry."""
    labels = {name: f"LemonFM stride {spec.stride}" if spec.family == "lemonfm" else spec.label
              for name, spec in ENCODERS.items()}
    labels[OFFICIAL] += " (originale)"
    return {name: labels[name] for name in [*FIRST, *(n for n in labels if n not in FIRST)]}


def scores_of(info: StudyDataset, encoder: str) -> Scores:
    runs = find_runs(paths.RUNS, info.name, encoder=None if encoder == OFFICIAL else encoder, splits=info.splits)
    if {r.split for r in runs} != set(info.splits):
        raise SystemExit(f"{info.name}/{encoder}: evaluated splits {[r.split for r in runs]}, expected {info.splits}")
    scores = load_scores(runs, list(METHODS), leave_out=info.leave_out)
    if len(scores.values) != len(PROTOCOLS) * len(NS) * len(METHODS):
        raise SystemExit(f"{info.name}/{encoder}: incomplete grid {sorted(scores.values)}")
    return scores


def pm(scores: Scores, key, field: str) -> str:
    return "{:.3f} ± {:.3f}".format(*scores.mean_sd(key, field))


def detail_table(info: StudyDataset, scores: Scores, method: str) -> list[str]:
    """mIoU, Dice and empty masks at every N."""
    columns = ["mIoU (senza SI)" if info.leave_out else "mIoU", "Dice"] + ["Maschere vuote"] * (method == "insid3_crf")
    rows = []
    for n in NS:
        cells = []
        for protocol in PROTOCOLS:
            key = (protocol, n, method)
            without = f" ({scores.mean(key, 'miou_without'):.3f})" if info.leave_out else ""
            cells += [pm(scores, key, "miou") + without, pm(scores, key, "dice")]
            if method == "insid3_crf":
                cells.append(f"{100 * scores.empty[(protocol, n)]:.1f}%")
        rows.append((n, cells))
    return html_table("N", [(t, len(columns)) for t in PROTOCOLS.values()], columns * len(PROTOCOLS), rows)


def official_text(study: dict[str, StudyDataset], scores: dict[str, Scores]) -> str:
    labels = {"insid3_crf": "INSID3 (DINOv3-L con CRF)", "probe": "Probe lineare (DINOv3-L)"}
    out = ["# INSID3 e probe lineare per tutti gli N (test)\n",
           "Media ± SD su 5 estrazioni dei riferimenti (CholecSeg8k: × 4 fold). mIoU come nel paper, senza sfondo; "
           "Dice per immagine, sfondo incluso. DSAD: tra parentesi la mIoU media senza small intestine (SI, solo 4 frame di test). Maschere vuote: "
           "classe presente e coperta, ma nessuna patch candidata. Nelle tabelle principali le classi "
           "senza riferimenti (a budget) valgono 0; nel dettaglio finale sono escluse, quindi li' N diversi non sono confrontabili.\n"]
    for m, label in labels.items():
        out.append(f"## {label}\n")
        for d, info in study.items():
            out += [f"### {info.title}\n", *detail_table(info, scores[d], m), "Classi coperte a budget: "
                    + ", ".join(f"N={n}: {scores[d].covered(('frame_budget', n, m))}" for n in NS) + ".\n"]
    out.append("## Dettaglio a budget: metriche sulle sole classi coperte\n")
    for m, label in labels.items():
        for d, info in study.items():
            s = scores[d]
            out += [f"### {info.title} - {label}\n", "| N | Classi coperte | mIoU (coperte) | Dice (coperte) |", "|---|---|---|---|"]
            out += [f"| {n} | {s.covered(k)} | {pm(s, k, 'miou_covered')} | {pm(s, k, 'dice_covered')} |"
                    for n in NS for k in [("frame_budget", n, m)]]
            out.append("")
    return "\n".join(out)


def summary_table(info: StudyDataset, scores: dict[str, Scores], labels: dict[str, str], method: str,
                  ns: tuple[int, ...], titles: list[str]) -> list[str]:
    """mIoU of every encoder; bold = best of the column (after rounding)."""
    columns = [(p, n, method) for p in PROTOCOLS for n in ns]
    best = {k: max(round(s.mean(k, "miou"), 3) for s in scores.values()) for k in columns}
    rows = []
    for encoder, label in labels.items():
        cells = []
        for k in columns:
            v = round(scores[encoder].mean(k, "miou"), 3)
            cells.append((f"<b>{v:.3f}</b>" if v == best[k] else f"{v:.3f}")
                         + (f" ({scores[encoder].mean(k, 'miou_without'):.3f})" if info.leave_out else ""))
        rows.append((label, cells))
    return html_table("Encoder", [(t, len(ns)) for t in titles], [f"N={n}" for _, n, _ in columns], rows)


def encoder_rows(info: StudyDataset, scores: dict[str, Scores], labels: dict[str, str]) -> list[dict]:
    rows = []
    for m in METHODS:
        for encoder in labels:
            s = scores[encoder]
            for p in PROTOCOLS:
                for n in NS:
                    k = (p, n, m)
                    all_scores = [x for v in s.values[k].values() for x in v]
                    (miou, miou_sd), (dice, dice_sd) = s.mean_sd(k, "miou"), s.mean_sd(k, "dice")
                    rows.append({"dataset": info.title, "encoder": encoder, "metodo": m, "protocollo": p, "N": n, "miou": miou,
                                 "miou_sd": miou_sd, "miou_senza_SI": s.mean(k, "miou_without") if info.leave_out else None,
                                 "dice": dice, "dice_sd": dice_sd, "maschere_vuote": s.empty[(p, n)] if m == "insid3_crf" else None,
                                 "classi_coperte": st.mean(x.covered for x in all_scores), "classi": all_scores[0].classes})
    return rows


def encoder_text(study: dict[str, StudyDataset], scores: dict[str, dict[str, Scores]], labels: dict[str, str]) -> str:
    names = {"insid3_crf": "INSID3 con CRF", "probe": "Probe lineare"}
    out = ["# INSID3 e probe lineare: tutti gli encoder, tutti gli N (test)\n",
           "Stesso calcolo e formato di tabelle_tutti_n.md. Media ± SD su 5 estrazioni dei riferimenti (CholecSeg8k: × 4 fold). mIoU come nel "
           "paper, senza sfondo; Dice per immagine, sfondo incluso. DSAD: tra parentesi la mIoU senza small intestine (SI, solo 4 frame di test). "
           "Maschere vuote: classe presente e coperta, ma nessuna patch candidata. A budget le classi senza riferimenti valgono 0. "
           "SurgeNetXL: il preaddestramento contiene 76/80 video di Cholec80 e tutto DSAD, quindi su CholecSeg8k e DSAD i valori sono ottimistici.\n",
           "## Riassunto\n"]
    for d, info in study.items():
        for m, name in names.items():
            out += [f"### {info.title} - {name}, mIoU\n",
                    *summary_table(info, scores[d], labels, m, NS, list(PROTOCOLS.values()))]
    for d, info in study.items():
        for m, name in names.items():
            out.append(f"## {info.title} - {name}\n")
            for encoder, label in labels.items():
                out += [f"### {info.title} - {name} - {label}\n", *detail_table(info, scores[d][encoder], m)]
    return "\n".join(out)


def short_encoder_text(study: dict[str, StudyDataset], scores: dict[str, dict[str, Scores]], labels: dict[str, str]) -> str:
    out = ["# INSID3 con CRF: encoder a confronto, mIoU (test)\n", "Media su 5 estrazioni (CholecSeg8k: × 4 fold). DSAD: tra parentesi la mIoU "
           "senza small intestine. A budget le classi senza riferimenti valgono 0. † ottimistico: il preaddestramento contiene 76/80 video di Cholec80 e tutto DSAD.\n"]
    for d, info in study.items():
        marked = {e: label + (" †" if d in FAMILIES[ENCODERS[e].family].optimistic_on else "") for e, label in labels.items()}
        out += [f"## {info.title}\n", *summary_table(info, scores[d], marked, "insid3_crf", SHOWN, ["Per classe", "A budget"])]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.REPORTS)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    study, labels = study_datasets(), encoder_labels()
    scores = {}
    for d, info in study.items():
        scores[d] = {e: scores_of(info, e) for e in labels}
        print(f"{d}: {len(labels)} encoders", flush=True)
    (out / "tabelle_tutti_n.md").write_text(official_text(study, {d: s[OFFICIAL] for d, s in scores.items()}))
    (out / "tabelle_encoder.md").write_text(encoder_text(study, scores, labels))
    (out / "tabelle_encoder_1_5_16.md").write_text(short_encoder_text(study, scores, labels))
    rows = [r for d, info in study.items() for r in encoder_rows(info, scores[d], labels)]
    pd.DataFrame(rows).to_csv(out / "tabelle_encoder.csv", index=False)


if __name__ == "__main__":
    main()
