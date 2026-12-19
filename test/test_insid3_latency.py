"""Helpers of the INSID3 latency benchmark (CPU). The pipeline itself is checked against
Runner.process_target on the GPU by benchmark_insid3.py before every timing (check_frames)."""
from __future__ import annotations

import numpy as np
import pytest

from src.benchmark.insid3_latency import (STAGES, StageTimer, baseline_split, label, model_key, run_latency,
                                          select_frames, summarize_stages)
from src.insid3.protocols import Cell


def test_select_frames_even_and_deterministic():
    ids = [f"f{i:03d}" for i in range(10)]
    assert select_frames(ids, 3) == [0, 4, 9] or select_frames(ids, 3) == [0, 5, 9]
    assert select_frames(ids, 3) == select_frames(ids, 3)
    assert select_frames(ids, 50) == list(range(10))
    assert select_frames(ids, 10) == list(range(10))


def test_stage_timer_accumulates_in_order():
    t = StageTimer(cuda=False)
    t.start()
    t.mark("pre")
    t.mark("encode")
    t.mark("pre")              # a stage marked twice accumulates
    assert list(t.times) == ["pre", "encode"]
    assert all(v >= 0 for v in t.times.values())


class _FakePipeline:
    """Marks every stage but cluster/refine (as the probe does)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, frame, timer=None):
        self.calls += 1
        if timer is not None:
            timer.start()
            for s in ("pre", "encode", "match", "compose"):
                timer.mark(s)
        return frame, {"num_clusters": 7}


def test_run_latency_counts_and_missing_stages_are_zero():
    pipe = _FakePipeline()
    raw = run_latency(pipe, [np.zeros(2), np.ones(2)], n_warmup=3, n_iters=5, cuda=False)
    assert pipe.calls == 8
    assert len(raw["total"]) == 5 and raw["frame"] == [0, 1, 0, 1, 0]
    assert raw["cluster"] == [0.0] * 5 and raw["refine"] == [0.0] * 5
    for i in range(5):
        assert raw["total"][i] == pytest.approx(sum(raw[s][i] for s in STAGES))
    summary = summarize_stages(raw)
    assert summary["clusters_median"] == 7 and summary["clusters_max"] == 7
    with pytest.raises(ValueError):
        run_latency(pipe, [np.zeros(2)], 0, 0, cuda=False)


def test_baseline_split_forward_is_encoder_post_is_rest():
    raw = {"total": [10.0], "pre": [1.0], "encode": [4.0], "cluster": [2.0], "match": [1.5], "refine": [1.0],
           "compose": [0.5]}
    split = baseline_split(raw)
    assert split["pre"] == [1.0] and split["forward"] == [4.0] and split["post"] == [5.0]
    assert split["pre"][0] + split["forward"][0] + split["post"][0] == raw["total"][0]


def test_labels_and_keys_unique():
    cells = [Cell(p, 0, n) for p in ("per_class", "frame_budget") for n in (1, 4, 16)]
    methods = ("insid3_bilinear", "insid3_crf", "probe")
    keys = {model_key(c, m) for c in cells for m in methods}
    labels = {label(c, m) for c in cells for m in methods}
    assert len(keys) == len(labels) == len(cells) * len(methods)


def test_encoder_rows_do_not_collide_with_official_rows():
    cell = Cell("per_class", 0, 4)
    official = model_key(cell, "insid3_bilinear")
    assert official == "insid3_bilinear_per_class_n4_d0"          # keys of job 251840 unchanged
    assert label(cell, "insid3_bilinear") == "INSID3 DINOv3-L per-class N=4 bilinear"
    study = {model_key(cell, "insid3_bilinear", e) for e in ("dinov3_l", "dinov3_s", "lemonfm_s4")}
    assert official not in study and len(study) == 3
    assert label(cell, "insid3_bilinear", "dinov3_l") != label(cell, "insid3_bilinear")
