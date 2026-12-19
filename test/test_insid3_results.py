"""Run discovery and reading of evaluations (CPU, synthetic run directories)."""
from __future__ import annotations

import json

import pytest

from src.insid3.results import find_runs, result_records


def _run(root, dataset="dsad", split="official", eval_split="test", encoder=None, tag=None, fp="a" * 16, evaluated=True,
         folder=None, cells=("per_class/d0/n1",)):
    name = folder or "_".join(p for p in (dataset, split, eval_split, encoder, tag) if p)
    path = root / name / fp
    path.mkdir(parents=True)
    config = {"dataset": dataset, "split": split, "eval_split": eval_split, "tag": tag}
    if encoder:
        config["encoder"] = encoder
    (path / "fingerprint.json").write_text(json.dumps({"config": config}))
    (path / "layout.json").write_text(json.dumps({"cells": list(cells)}))
    if evaluated:
        (path / "eval").mkdir()
        (path / "eval" / "results.json").write_text(json.dumps(
            {c: {"insid3_crf": {"value": i}, "probe": {"value": -i}} for i, c in enumerate(cells)}))
    return path


def test_default_selection_is_the_official_encoder_with_its_n5_run(tmp_path):
    main = _run(tmp_path)
    n5 = _run(tmp_path, tag="n5")
    _run(tmp_path, encoder="dinov3_b")
    _run(tmp_path, eval_split="val", tag="pilot")
    _run(tmp_path, dataset="sarrarp50")
    assert [r.path for r in find_runs(tmp_path, "dsad")] == [main, n5]
    assert [r.path for r in find_runs(tmp_path, "dsad", tags=(None,))] == [main]


def test_encoder_selection_ignores_the_folder_name(tmp_path):
    enc = _run(tmp_path, encoder="lemonfm_s4", folder="dsad_official_test_renamed")
    _run(tmp_path)
    runs = find_runs(tmp_path, "dsad", encoder="lemonfm_s4")
    assert [r.path for r in runs] == [enc]
    assert (runs[0].encoder, runs[0].tag, runs[0].unit) == ("lemonfm_s4", None, "dsad_official_test")


def test_runs_without_evaluation_are_skipped_and_two_evaluations_refused(tmp_path):
    ok = _run(tmp_path)
    _run(tmp_path, fp="b" * 16, evaluated=False)
    assert [r.path for r in find_runs(tmp_path, "dsad")] == [ok]
    _run(tmp_path, fp="c" * 16)
    with pytest.raises(RuntimeError, match="2 evaluated run directories"):
        find_runs(tmp_path, "dsad")


def test_runs_are_ordered_by_split_then_main_before_n5(tmp_path):
    for split in ("fold1", "fold0"):
        for tag in ("n5", None):
            _run(tmp_path, dataset="cholec_seg8k", split=split, tag=tag)
    assert [(r.split, r.tag) for r in find_runs(tmp_path, "cholec_seg8k")] == [
        ("fold0", None), ("fold0", "n5"), ("fold1", None), ("fold1", "n5")]
    assert [r.split for r in find_runs(tmp_path, "cholec_seg8k", splits=["fold1"], tags=(None,))] == ["fold1"]


def test_result_records_follow_the_file_order_and_merge_units(tmp_path):
    _run(tmp_path, cells=("per_class/d0/n1", "frame_budget/d1/n16"))
    _run(tmp_path, tag="n5", cells=("per_class/d0/n5",))
    got = [(r.unit, r.cell.key(), r.method, r.data["value"]) for r in result_records(find_runs(tmp_path, "dsad"))]
    assert got == [("dsad_official_test", "per_class/d0/n1", "insid3_crf", 0),
                   ("dsad_official_test", "per_class/d0/n1", "probe", 0),
                   ("dsad_official_test", "frame_budget/d1/n16", "insid3_crf", 1),
                   ("dsad_official_test", "frame_budget/d1/n16", "probe", -1),
                   ("dsad_official_test", "per_class/d0/n5", "insid3_crf", 0),
                   ("dsad_official_test", "per_class/d0/n5", "probe", 0)]
