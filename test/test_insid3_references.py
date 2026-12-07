"""INSID3 reference draws: the checks of section 5.5 of the design doc, on synthetic frames."""
from __future__ import annotations

import random

import numpy as np
import pytest

from src.insid3.references import Frame, build_manifest, draw_sequence, references_for, stable_seed

CLASSES = ["background", "a", "b", "rare", "never"]
EVALUABLE = ["a", "b", "rare", "never"]
N_LIST = [1, 2, 4, 8, 16]
MIN_AREA = 0.0005


def _frames(n_groups=6, per_group=20, seed=0) -> list[Frame]:
    rng = np.random.default_rng(seed)
    frames = []
    for g in range(n_groups):
        for t in range(per_group):
            a = float(rng.uniform(0, 0.3))
            b = float(rng.choice([0.0, 0.0002, 0.05]))      # absent, below min_area, present
            rare = 0.01 if (g == 0 and t % 5 == 0) else 0.0   # only in group 0
            areas = (1 - a - b - rare, a, b, rare, 0.0)
            frames.append(Frame(index=len(frames), frame_id=f"v{g:02d}/f{t:03d}", group=f"v{g:02d}",
                                video=f"v{g:02d}", time=t, areas=areas))
    return frames


def _manifest(frames, draws=5, seed=42):
    return build_manifest(dataset_name="toy", split_name="fold0", frames=frames, class_names=CLASSES,
                          evaluable=EVALUABLE, n_list=N_LIST, draws=draws, base_seed=seed, min_area=MIN_AREA)


def test_nested_prefixes():
    m = _manifest(_frames())
    for protocol in ("per_class", "frame_budget"):
        for draw in range(5):
            for cls in ("a", "b"):
                sets = [references_for(m, protocol, draw, n, cls) for n in N_LIST]
                for small, large in zip(sets, sets[1:]):
                    assert large[:len(small)] == small


def test_deterministic_and_independent_of_input_order():
    frames = _frames()
    shuffled = frames[:]
    random.Random(1).shuffle(shuffled)
    assert _manifest(frames) == _manifest(shuffled)


def test_more_draws_do_not_change_earlier_draws():
    frames = _frames()
    m3, m5 = _manifest(frames, draws=3), _manifest(frames, draws=5)
    for cls in EVALUABLE:
        assert m5["per_class"][cls]["draws"][:3] == m3["per_class"][cls]["draws"]
    assert m5["frame_budget"]["draws"][:3] == m3["frame_budget"]["draws"]


def test_every_reference_meets_min_area_and_absent_class_is_na():
    m = _manifest(_frames())
    areas = {f.frame_id: f.areas for f in _frames()}
    for cls in EVALUABLE:
        c = CLASSES.index(cls)
        for d in m["per_class"][cls]["draws"]:
            assert all(areas[r["frame_id"]][c] >= MIN_AREA for r in d["references"])
    assert m["per_class"]["never"]["eligible_frames"] == 0
    assert m["per_class"]["never"]["status"].startswith("n/a")
    assert all(d["references"] == [] and d["available_n"] == [] for d in m["per_class"]["never"]["draws"])
    # frame budget: a class is listed for a frame only above min_area
    for d in m["frame_budget"]["draws"]:
        for r in d["references"]:
            for cls, area in r["classes"].items():
                assert area >= MIN_AREA and cls in EVALUABLE


def test_one_frame_per_group_until_groups_run_out():
    frames = _frames(n_groups=6)
    seq = draw_sequence(frames, 16, np.random.default_rng(0))
    groups = [f.group for f, _ in seq]
    assert len(set(groups[:6])) == 6                       # first round: every group once
    assert [rep for _, rep in seq[:6]] == [False] * 6
    assert all(rep for _, rep in seq[6:])                  # later frames are flagged repeats


def test_repeats_are_far_apart_in_time():
    frames = [Frame(i, f"v0/f{i:03d}", "v0", "v0", i, (1.0, 0.0)) for i in range(100)]
    seq = draw_sequence(frames, 3, np.random.default_rng(0))
    times = sorted(f.time for f, _ in seq)
    first = seq[0][0].time
    second = seq[1][0].time
    assert abs(second - first) == max(first, 99 - first)   # the farthest frame from the first one
    assert len(set(times)) == 3


def test_short_pool_gives_short_sequence_without_padding():
    m = _manifest(_frames())
    rare = m["per_class"]["rare"]
    assert rare["eligible_frames"] == 4                    # group 0, t = 0, 5, 10, 15
    for d in rare["draws"]:
        assert len(d["references"]) == 4
        assert d["available_n"] == [1, 2, 4]


def test_no_reference_outside_the_pool():
    frames = _frames()
    pool_ids = {f.frame_id for f in frames}
    m = _manifest(frames)
    for cls in EVALUABLE:
        for d in m["per_class"][cls]["draws"]:
            assert {r["frame_id"] for r in d["references"]} <= pool_ids
    for d in m["frame_budget"]["draws"]:
        assert {r["frame_id"] for r in d["references"]} <= pool_ids


def test_frame_budget_coverage_counts_classes():
    m = _manifest(_frames())
    for d in m["frame_budget"]["draws"]:
        for n, cov in d["coverage"].items():
            refs = d["references"][:int(n)]
            covered = {c for r in refs for c in r["classes"]}
            assert cov["classes_covered"] == len(covered)
            assert set(cov["missing"]) == set(EVALUABLE) - covered
            assert "never" in cov["missing"]


@pytest.mark.parametrize("parts", [(42, "toy", "fold0", "per_class", "a", 0)])
def test_stable_seed_is_fixed(parts):
    assert stable_seed(*parts) == stable_seed(*parts)
    assert stable_seed(*parts) != stable_seed(*parts[:-1], 1)
