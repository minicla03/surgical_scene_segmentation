"""Aggregation of fold / seed runs (cv_summary.py), without W&B."""
import math

import pytest

from cv_summary import (format_mean_std, macro_table, per_class_table, pred_pixels_table,
                        replicate_key, select_replicates, summarize)


def _run(name, created, seed=None, fold=None, state="finished", summary=None):
    config = {"data": {"split": {"strategy": "kfold" if fold is not None else "official",
                                 "fold_index": fold or 0}},
              "experiment": {"seed": seed if seed is not None else 42, "seed_runs": seed is not None}}
    return {"name": name, "created_at": created, "state": state, "config": config,
            "summary": summary or {}}


def test_replicate_key():
    assert replicate_key(_run("a", "1", fold=2)["config"]) == ("fold", 2)
    assert replicate_key(_run("a", "1", seed=43)["config"]) == ("seed", 43)
    assert replicate_key(_run("a", "1")["config"]) is None


def test_latest_finished_run_wins_and_unfinished_skipped():
    runs = [_run("old", "2026-01-01", seed=42), _run("new", "2026-01-02", seed=42),
            _run("crashed", "2026-01-03", seed=42, state="crashed"), _run("s43", "2026-01-01", seed=43)]
    chosen, label, warnings = select_replicates(runs)
    assert label == "seed"
    assert {k: r["name"] for k, r in chosen.items()} == {42: "new", 43: "s43"}
    assert any("crashed" in w for w in warnings) and any("replaced" in w for w in warnings)


def test_mixed_folds_and_seeds_rejected():
    with pytest.raises(ValueError):
        select_replicates([_run("f", "1", fold=0), _run("s", "2", seed=42)])


def test_macro_mean_std_ddof1():
    s = {"seed42": {"final/test_best/dice": 0.6}, "seed43": {"final/test_best/dice": 0.8},
         "seed44": {"final/test_best/dice": 0.7}}
    t = macro_table(s, "test_best")
    assert t.at["mean", "dice"] == pytest.approx(0.7)
    assert t.at["std", "dice"] == pytest.approx(0.1)          # ddof=1
    assert t.at["n_valid", "dice"] == 3


def test_missing_class_is_na_not_zero():
    p = "final/test_best_per_class/"
    s = {"r0": {p + "dice/liver": 0.9, p + "dice/spleen": 0.0},
         "r1": {p + "dice/liver": 0.7},                      # spleen not evaluable in r1
         "r2": {p + "dice/liver": 0.8, p + "dice/gone": float("nan")}}
    t = per_class_table(s, "test_best")
    assert t.loc[("dice", "liver"), "mean"] == pytest.approx(0.8)
    assert t.loc[("dice", "spleen"), "mean"] == 0.0            # a real 0 stays 0
    assert t.loc[("dice", "spleen"), "n_valid"] == 1
    assert math.isnan(t.loc[("dice", "spleen"), "std"])
    assert t.loc[("dice", "gone"), "n_valid"] == 0
    assert math.isnan(t.loc[("dice", "gone"), "mean"])


def test_pred_pixels_reported_for_na_class():
    p = "final/test_best_per_class/"
    s = {"r0": {p + "dice/liver": 0.9, p + "pred_pixels/liver": 10, p + "pred_pixels/spleen": 5},
         "r1": {p + "dice/liver": 0.8, p + "pred_pixels/liver": 12, p + "pred_pixels/spleen": 7}}
    t = pred_pixels_table(s, "test_best")
    assert t.loc[("pred_pixels", "spleen"), "mean"] == pytest.approx(6)
    assert t.loc[("pred_pixels", "spleen"), "n_valid"] == 0    # never evaluable
    assert t.loc[("pred_pixels", "liver"), "n_valid"] == 2
    # pixel metrics do not leak into the per-class metric table
    assert "pred_pixels" not in per_class_table(s, "test_best").index.get_level_values(0)


def test_summarize_and_format():
    s = {"r0": {"final/best/dice": 0.5, "final/best_epoch": 3}, "r1": {"final/best/dice": 0.7}}
    tables = summarize(s)
    assert set(tables) == {"best_macro", "epochs"}
    assert format_mean_std(0.6, 0.1414, 2) == "0.6000 ± 0.1414"
    assert format_mean_std(0.6, float("nan"), 1) == "0.6000 (n=1)"
    assert format_mean_std(float("nan"), float("nan"), 0) == "N/A"
