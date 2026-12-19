"""Numbers and layout shared by the report scripts (CPU, synthetic evaluations)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.insid3.results import Run, find_baselines, study_datasets
from src.insid3.tables import html_table, load_scores, mean_sd

NAMES = ["Background", "liver", "small_intestine"]


def _evaluated(root, cells, tag=None, draws=2):
    """Two frames: f0 has both classes, f1 only the liver. ``cells``: {(protocol, n): queried classes}."""
    path = root / (tag or "main")
    (path / "eval").mkdir(parents=True)
    results, images, papers, diagnostics = {}, [], [], []
    for (protocol, n), queried in cells.items():
        for d in range(draws):
            key = f"{protocol}/d{d}/n{n}"
            iou = {"liver": 0.5 + 0.1 * d, "small_intestine": 0.25}
            iou = {c: v for c, v in iou.items() if c in queried}
            for method in ("insid3_crf", "insid3_bilinear"):
                for frame, present in (("f0", (0, 1, 2)), ("f1", (0, 1))):
                    for c in present:
                        hit = c == 0 or NAMES[c] in queried
                        images.append((key, method, frame, c, 10 if hit else 0, 0, 0 if hit else 10))
                        if c and hit:
                            papers.append((key, method, frame, c, 5, 5, 5))
            for frame, present in (("f0", (1, 2)), ("f1", (1, 2))):
                for c in present:
                    if NAMES[c] in queried:
                        diagnostics.append((key, frame, c, 0 if c == 2 else 4))
            papers.append((key, "insid3_bilinear", "f1", 2, 0, 3, 0)) if "small_intestine" in queried else None
            dice = np.mean([np.mean([1, *(NAMES[c] in queried for c in cs)]) for cs in ((1, 2), (1,))])
            results[key] = {m: {"paper": {"miou": float(np.mean(list(iou.values()))), "iou": iou},
                                "metrics": {"dice": float(dice) if len(queried) == 2 else 1.0}}
                            for m in ("insid3_crf", "insid3_bilinear")}
    (path / "eval" / "results.json").write_text(json.dumps(results))
    (path / "layout.json").write_text(json.dumps({"class_names": NAMES, "cells": list(results)}))
    counts = ["cell", "method", "frame_id", "class_id", "tp", "fp", "fn"]
    pd.DataFrame(images, columns=counts).to_parquet(path / "eval" / "image_counts.parquet")
    pd.DataFrame(papers, columns=counts).to_parquet(path / "eval" / "paper_counts.parquet")
    pd.DataFrame(diagnostics, columns=["cell", "frame_id", "class_id", "candidates"]).to_parquet(
        path / "eval" / "diagnostics.parquet")
    return Run(path, {"dataset": "dsad", "split": "official", "eval_split": "test", "tag": tag})


def test_classes_without_references_count_zero(tmp_path):
    both = ["liver", "small_intestine"]
    runs = [_evaluated(tmp_path, {("per_class", 1): both, ("frame_budget", 1): ["liver"]}),
            _evaluated(tmp_path, {("per_class", 5): both}, tag="n5")]
    s = load_scores(runs, ["insid3_crf"], leave_out="small_intestine", draws=2)
    key = ("frame_budget", 1, "insid3_crf")
    assert s.mean(key, "miou") == pytest.approx((0.5 + 0.6) / 4)
    assert s.mean(key, "miou_covered") == pytest.approx(0.55)
    assert s.mean(key, "miou_without") == pytest.approx(0.55)
    assert s.sd(key, "miou_covered") == pytest.approx(np.std([0.5, 0.6], ddof=1))
    assert s.mean(key, "dice") == pytest.approx((2 / 3 + 1) / 2) and s.mean(key, "dice_covered") == 1.0
    assert s.covered(key) == "1.0/2" and s.covered(("per_class", 5, "insid3_crf")) == "2.0/2"
    assert list(s.values) == [("per_class", 1, "insid3_crf"), key, ("per_class", 5, "insid3_crf")]
    assert s.values[key] == {"dsad_official_test": s.values[key]["dsad_official_test"]}   # n5 shares the unit


def test_empty_masks_count_only_frames_with_the_class(tmp_path):
    run = _evaluated(tmp_path, {("per_class", 1): ["liver", "small_intestine"]})
    s = load_scores([run], ["insid3_crf"], draws=2)
    assert s.empty[("per_class", 1)] == pytest.approx(1 / 3)     # liver f0, f1 and intestine f0; not intestine f1


def test_a_missing_draw_is_refused(tmp_path):
    run = _evaluated(tmp_path, {("per_class", 1): ["liver", "small_intestine"]})
    with pytest.raises(ValueError, match="draws"):
        load_scores([run], ["insid3_crf"], draws=5)


def test_mean_sd_averages_units_first():
    assert mean_sd({"a": [0.0, 1.0], "b": [1.0]}) == (pytest.approx(0.75), pytest.approx(np.std([0, 1, 1], ddof=1)))


def test_html_table_has_two_header_rows():
    assert html_table("N", [("A", 2), ("B", 1)], ["x", "y", "z"], [("1", ["a", "b", "c"])]) == [
        "<table>", "<thead>",
        '<tr><th rowspan="2">N</th><th colspan="2" align="center">A</th><th colspan="1" align="center">B</th></tr>',
        "<tr><th>x</th><th>y</th><th>z</th></tr>", "</thead>", "<tbody>",
        '<tr><td>1</td><td align="right">a</td><td align="right">b</td><td align="right">c</td></tr>',
        "</tbody>", "</table>\n"]


def test_study_datasets_describe_the_test_campaign():
    d = study_datasets()
    assert list(d) == ["cholec_seg8k", "dsad", "sarrarp50"]
    assert d["cholec_seg8k"].splits == ["fold0", "fold1", "fold2", "fold3"] and d["dsad"].splits == ["official"]
    assert d["dsad"].leave_out == "small_intestine" and d["sarrarp50"].leave_out is None
    assert [len(x.baselines) for x in d.values()] == [3, 3, 3]
    assert list(study_datasets(["dsad"])) == ["dsad"]
    with pytest.raises(KeyError):
        study_datasets(["unknown"])


def test_find_baselines(tmp_path):
    for model, unit in (("U-Net", "seed43"), ("U-Net", "seed42"), ("U-Mamba", "seed42")):
        p = tmp_path / "dsad" / model / unit
        p.mkdir(parents=True)
        (p / "meta.json").write_text(json.dumps({"paper_miou": 0.5}))
    found = find_baselines(tmp_path, "dsad")
    assert [(b.model, b.unit) for b in found] == [("U-Mamba", "seed42"), ("U-Net", "seed42"), ("U-Net", "seed43")]
    assert [b.unit for b in find_baselines(tmp_path, "dsad", "U-Net")] == ["seed42", "seed43"]
    assert found[0].meta["paper_miou"] == 0.5 and found[0].counts.name == "counts.npz"


def test_cell_columns():
    import pandas as pd

    from src.insid3.results import with_cell_columns
    table = with_cell_columns(pd.DataFrame({"cell": ["per_class/d0/n16", "frame_budget/d4/n1", "per_class/d0/n16"], "x": [1, 2, 3]}))
    assert table.protocol.tolist() == ["per_class", "frame_budget", "per_class"]
    assert table.draw.tolist() == [0, 4, 0] and table.n.tolist() == [16, 1, 16] and table.x.tolist() == [1, 2, 3]
    assert with_cell_columns(table.iloc[:0]).empty
