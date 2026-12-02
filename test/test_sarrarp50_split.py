"""SAR-RARP50: validation carved out of the training surgeries, official test untouched."""
import json

import cv2
import numpy as np
import pytest
from omegaconf import OmegaConf

from src.datasets.holdout import HoldoutPlan, plan_holdout, plan_matches
from src.datasets.sarrarp50_dataset import SARRARP50Dataset, surgery_of
from src.engine.evaluation import check_split

CLASSES = ["bg", "a", "b", "rare", "single"]


# ---------------------------------------------------------------------------
# plan_holdout
# ---------------------------------------------------------------------------

def _pixels(n_groups=40, seed=0):
    rng = np.random.default_rng(seed)
    px = np.zeros((n_groups, len(CLASSES)), dtype=np.int64)
    px[:, 0] = rng.integers(800_000, 1_200_000, n_groups)
    px[:, 1] = rng.integers(10_000, 60_000, n_groups)
    px[:, 2] = rng.integers(0, 40_000, n_groups)
    rare = rng.choice(n_groups, size=5, replace=False)          # in 5 groups, very uneven
    px[rare, 3] = [50_000, 2_000, 1_000, 500, 100]
    px[7, 4] = 3_000                                            # only in group 7
    ids = [f"video_{i + 1:02d}" for i in range(n_groups)]
    sizes = rng.integers(200, 500, n_groups)
    return px, ids, sizes


def test_partition_size_and_disjointness():
    px, ids, sizes = _pixels()
    plan = plan_holdout(px, ids, CLASSES, val_ratio=0.2, seed=1, group_sizes=sizes, n_restarts=5)
    groups = plan.groups()
    assert len(groups["validation"]) == 8
    assert set(groups["train"]).isdisjoint(groups["validation"])
    assert sorted(groups["train"] + groups["validation"]) == sorted(ids)


@pytest.mark.parametrize("ratio, expected", [(0.1, 4), (0.15, 6), (0.25, 10)])
def test_ratio_is_configurable(ratio, expected):
    px, ids, sizes = _pixels()
    plan = plan_holdout(px, ids, CLASSES, val_ratio=ratio, group_sizes=sizes, n_restarts=3)
    assert len(plan.validation) == expected


def test_single_group_class_is_pinned_to_train_and_rare_class_is_covered():
    px, ids, sizes = _pixels()
    plan = plan_holdout(px, ids, CLASSES, group_sizes=sizes, n_restarts=5)
    groups = plan.groups()
    assert "video_08" in groups["train"]                         # holds the single-group class
    evaluable = dict(zip(CLASSES, plan.evaluable_classes()))
    assert evaluable["rare"] and evaluable["a"] and evaluable["b"]
    assert not evaluable["single"]


def test_balance_beats_random_validation_sets():
    px, ids, sizes = _pixels()
    plan = plan_holdout(px, ids, CLASSES, group_sizes=sizes, n_restarts=10)
    share = px.sum(0) / px.sum()
    balanced = plan.balanced_classes

    def deviation(val):
        s = px[val].sum(0) / px[val].sum()
        return float((((s - share) / share)[balanced] ** 2).mean())

    # random sets drawn from the same candidates (the pinned group cannot go to validation)
    free = [g for g in range(40) if g not in plan.pinned]
    rng = np.random.default_rng(123)
    random_devs = [deviation(rng.choice(free, size=8, replace=False)) for _ in range(200)]
    chosen = deviation(plan.validation)
    assert chosen <= np.percentile(random_devs, 5)


def test_result_does_not_depend_on_input_order():
    px, ids, sizes = _pixels()
    perm = np.random.default_rng(5).permutation(len(ids))
    a = plan_holdout(px, ids, CLASSES, group_sizes=sizes, n_restarts=5, seed=3)
    b = plan_holdout(px[perm], [ids[i] for i in perm], CLASSES, group_sizes=sizes[perm],
                     n_restarts=5, seed=3)
    assert a.groups() == b.groups()


def test_invalid_ratio_raises():
    px, ids, sizes = _pixels()
    with pytest.raises(ValueError):
        plan_holdout(px, ids, CLASSES, val_ratio=0.0)
    with pytest.raises(ValueError):
        plan_holdout(px, ids, CLASSES, val_ratio=1.0)


def test_save_load_round_trip(tmp_path):
    px, ids, sizes = _pixels()
    plan = plan_holdout(px, ids, CLASSES, group_sizes=sizes, n_restarts=3)
    path = plan.save(tmp_path / "plan.json")
    loaded = HoldoutPlan.load(path)
    assert loaded.groups() == plan.groups()
    assert np.isclose(loaded.balance_cost, plan.balance_cost)
    assert plan_matches(loaded, plan.params(), ids) == []
    assert plan_matches(loaded, {**plan.params(), "val_ratio": 0.3}, ids)
    assert plan_matches(loaded, plan.params(), ids[:-1])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

H, W = 8, 12
TRAIN_VIDEOS = ["video_01", "video_02_1", "video_02_2", "video_03", "video_04", "video_05",
                "video_06", "video_07", "video_08", "video_09", "video_10"]
TEST_VIDEOS = ["video_41", "video_42"]


def _write_video(video_dir, n_frames, class_id):
    (video_dir / "segmentation").mkdir(parents=True)
    (video_dir / "frames").mkdir()
    for f in range(n_frames):
        mask = np.zeros((H, W), np.uint8)
        mask[: 1 + class_id % 3, : 2 + class_id] = class_id
        cv2.imwrite(str(video_dir / "segmentation" / f"{f * 60:09d}.png"), mask)
        cv2.imwrite(str(video_dir / "frames" / f"{f * 60:09d}.jpg"), np.zeros((H, W, 3), np.uint8))


def _make_root(tmp_path, val_symlink=True):
    for i, video in enumerate(TRAIN_VIDEOS):
        _write_video(tmp_path / "train" / video, n_frames=2 + i % 3, class_id=1 + i % 4)
    for video in TEST_VIDEOS:
        _write_video(tmp_path / "test" / video, n_frames=2, class_id=2)
    if val_symlink:
        (tmp_path / "val").symlink_to("test")
    return tmp_path


def _validation(tmp_path, **kw):
    return {"ratio": 0.2, "seed": 0, "n_restarts": 3, "split_dir": str(tmp_path / "splits"),
            "workers": 2, **kw}


def test_surgery_of():
    assert surgery_of("video_11_2") == "video_11"
    assert surgery_of("video_07") == "video_07"
    with pytest.raises(ValueError):
        surgery_of("clip_3")


def test_val_symlink_does_not_duplicate_the_test(tmp_path):
    ds = SARRARP50Dataset(root=str(_make_root(tmp_path)))
    test = [s for s in ds.samples if s["split"] == "test"]
    assert {s["video"] for s in test} == set(TEST_VIDEOS)
    assert len(test) == 4
    assert {s["split"] for s in ds.samples} == {"train", "test"}


def test_old_layout_reads_val_as_test(tmp_path):
    root = _make_root(tmp_path, val_symlink=False)
    (root / "test").rename(root / "val")
    with pytest.warns(UserWarning, match="old layout"):
        ds = SARRARP50Dataset(root=str(root))
    assert {s["video"] for s in ds.samples if s["split"] == "test"} == set(TEST_VIDEOS)


def test_create_split_keeps_surgeries_together_and_saves_the_plan(tmp_path):
    root = _make_root(tmp_path)
    ds = SARRARP50Dataset(root=str(root))
    train, val, test = ds.create_split("official", group_by="surgery", validation=_validation(tmp_path))

    surg = lambda subset: {ds.samples[i]["surgery"] for i in subset.indices}  # noqa: E731
    assert len(surg(val)) == 2                                    # round(0.2 * 10 surgeries)
    assert surg(train).isdisjoint(surg(val))
    assert {ds.samples[i]["video"] for i in test.indices} == set(TEST_VIDEOS)
    video_02 = {ds.samples[i]["video"] for i in (train.indices if "video_02" in surg(train) else val.indices)}
    assert {"video_02_1", "video_02_2"} <= video_02
    check_split(ds, train, val, test, group_by="surgery")

    path = tmp_path / "splits" / "holdout_val20_seed0.json"
    saved = json.loads(path.read_text())
    assert sorted(saved["validation"]) == sorted(surg(val))
    assert saved["videos"]["video_02"] == ["video_02_1", "video_02_2"]

    # second run: same plan, loaded from the file (masks not read again)
    ds2 = SARRARP50Dataset(root=str(root))
    ds2.mask_pixel_counts = None
    _, val2, _ = ds2.create_split("official", group_by="surgery", validation=_validation(tmp_path))
    assert val2.indices == val.indices


def test_saved_plan_with_other_parameters_is_rejected(tmp_path):
    root = _make_root(tmp_path)
    ds = SARRARP50Dataset(root=str(root))
    ds.create_split("official", group_by="surgery", validation=_validation(tmp_path))
    path = tmp_path / "splits" / "holdout_val20_seed0.json"
    with pytest.raises(ValueError, match="does not match"):
        ds.create_split("official", group_by="surgery",
                        validation=_validation(tmp_path, n_restarts=7, split_file=str(path)))


def test_split_needs_validation_and_surgery_grouping(tmp_path):
    ds = SARRARP50Dataset(root=str(_make_root(tmp_path)))
    with pytest.raises(ValueError, match="no official validation"):
        ds.create_split("official", group_by="surgery")
    with pytest.raises(ValueError, match="surgery"):
        ds.create_split("official", group_by="video", validation=_validation(tmp_path))
    with pytest.raises(ValueError, match="Unknown"):
        ds.create_split("official", group_by="surgery", validation={"ratoi": 0.2})


def test_yaml_validation_block_is_accepted(tmp_path):
    from pathlib import Path

    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs" / "dataset" / "baseline" / "sarrarp50.yaml")
    split = cfg.data.split
    assert split.strategy == "official" and split.group_by == "surgery"
    block = OmegaConf.to_container(split.validation, resolve=False)
    block["split_dir"] = str(tmp_path / "splits")
    ds = SARRARP50Dataset(root=str(_make_root(tmp_path)))
    _, val, _ = ds.create_split("official", group_by="surgery", validation={**block, "n_restarts": 2})
    assert len(val) > 0


# ---------------------------------------------------------------------------
# val/ folder mirroring the plan (scripts/organize_sarrarp50_folders.py)
# ---------------------------------------------------------------------------

def _organize(root, *extra):
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).parents[1] / "scripts" / "organize_sarrarp50_folders.py"
    plan = root / "splits" / "holdout_val20_seed0.json"
    return subprocess.run([sys.executable, str(script), "--root", str(root), "--plan", str(plan), *extra],
                          capture_output=True, text=True, check=True)


def test_val_folder_mirrors_the_plan_and_gives_the_same_split(tmp_path):
    root = _make_root(tmp_path)
    ds = SARRARP50Dataset(root=str(root))
    train, val, test = ds.create_split("official", group_by="surgery", validation=_validation(tmp_path))
    val_videos = {ds.samples[i]["video"] for i in val.indices}

    _organize(root)
    assert not (root / "val").is_symlink()
    assert {p.name for p in (root / "val").iterdir()} == val_videos
    assert (root / "test").is_dir() and len(list((root / "test").iterdir())) == len(TEST_VIDEOS)

    ds2 = SARRARP50Dataset(root=str(root))
    tr2, va2, te2 = ds2.create_split("official", group_by="surgery", validation=_validation(tmp_path))
    key = lambda d, s: sorted((d.samples[i]["video"], d.samples[i]["frame"]) for i in s.indices)  # noqa: E731
    assert key(ds2, va2) == key(ds, val) and key(ds2, tr2) == key(ds, train) and key(ds2, te2) == key(ds, test)
    assert {ds2.samples[i]["split"] for i in va2.indices} == {"val"}

    _organize(root, "--undo")
    assert not (root / "val").exists()
    assert len(SARRARP50Dataset(root=str(root))._get_split_indices("train")) == len(train) + len(val)


def test_val_folder_not_matching_the_plan_is_rejected(tmp_path):
    root = _make_root(tmp_path)
    ds = SARRARP50Dataset(root=str(root))
    _, val, _ = ds.create_split("official", group_by="surgery", validation=_validation(tmp_path))
    val_surgeries = {ds.samples[i]["surgery"] for i in val.indices}
    other = next(v for v in TRAIN_VIDEOS if surgery_of(v) not in val_surgeries)
    (root / "val").unlink()
    (root / "val").mkdir()
    (root / "train" / other).rename(root / "val" / other)
    with pytest.raises(ValueError, match="Reorganise"):
        SARRARP50Dataset(root=str(root)).create_split(
            "official", group_by="surgery", validation=_validation(tmp_path))
