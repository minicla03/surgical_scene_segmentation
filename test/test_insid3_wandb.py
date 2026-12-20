"""Names, ids, groups and tags of the W&B runs, pinned on the runs already logged."""
from __future__ import annotations

import numpy as np
import pytest

from src.insid3.evaluation import CellResult
from src.insid3.wandb_eval import result_tables, run_settings, split_kind, summary_values
from src.insid3.wandb_run import encoder_tags

MAIN = {"config": {"dataset": "dsad", "split": "official", "eval_split": "test", "tag": None}}
STUDY = {"config": {"dataset": "cholec_seg8k", "split": "fold0", "eval_split": "test", "encoder": "surgenetxl_s",
                    "tag": None}, "encoder": {"config": {"optimistic_on": ["cholec_seg8k"]}}}


def test_settings_of_the_main_campaign():
    assert run_settings(MAIN, "0123456789abcdef", "per_class") == {
        "id": "insid3-test-dsad_official_test-per_class-01234567", "name": "insid3-test-dsad_official_test-per_class",
        "job_type": "insid3_test", "group": "insid3-dsad-test",
        "tags": ["insid3_study", "insid3_test", "dsad", "official", "per_class"]}


def test_settings_of_the_encoder_study_and_of_tagged_validation_runs():
    s = run_settings(STUDY, "f" * 16, "frame_budget")
    assert s["group"] == "insid3-cholec_seg8k-test-encoders"
    assert s["tags"] == ["insid3_study", "insid3_test", "cholec_seg8k", "fold0", "frame_budget", "encoder_study",
                         "encoder_surgenetxl_s", "optimistic"]
    val = {"config": {**MAIN["config"], "eval_split": "val", "tag": "l2_1e-2"}}
    s = run_settings(val, "f" * 16, "per_class")
    assert s["id"] == "insid3-val-dsad_official_val_l2_1e-2-per_class-ffffffff" and "l2_1e-2" in s["tags"]
    assert split_kind("val") == "val"


def test_encoder_tags_optimistic_only_where_the_pretraining_saw_the_dataset():
    other = {"config": {**STUDY["config"], "dataset": "sarrarp50"}, "encoder": STUDY["encoder"]}
    assert encoder_tags(MAIN) == []
    assert encoder_tags(other) == ["encoder_study", "encoder_surgenetxl_s"]


def test_tables_average_the_draws():
    def result(draw, dice):
        return CellResult(cell=f"per_class/d{draw}/n4", method="insid3_crf", metrics={"dice": dice}, per_class={},
                          confusion=np.zeros((2, 2)), paper={"miou": None, "correct_empty_rate": 1.0, "iou": {"a": .5}},
                          extra={"classes_queried": 1, "conflict": 2}, queried=[1])
    df, agg = result_tables([result(1, 0.4), result(0, 0.2)])
    assert list(df.draw) == [0, 1] and list(df.method) == ["insid3", "insid3"]
    assert list(df.columns)[:4] == ["method", "n_refs", "draw", "classes_queried"] and "diag_conflict" in df
    values = summary_values(df, agg, ["dice"])
    assert values["insid3/n4/d1/dice"] == 0.4 and values["insid3/n4/mean/dice"] == pytest.approx(0.3)
    assert values["insid3/n4/std/dice"] == pytest.approx(0.02 ** 0.5)
    assert values["coverage/classes_queried_max"] == 1
