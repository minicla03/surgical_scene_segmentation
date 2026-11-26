import cv2
import numpy as np
import pytest

from src.datasets.sarrarp50_dataset import SARRARP50Dataset

H, W = 32, 48
ANNOTATED = [0, 3, 5]


def _make_root(tmp_path, with_frames=True):
    video_dir = tmp_path / "train" / "video_01"
    (video_dir / "segmentation").mkdir(parents=True)

    for f in ANNOTATED:
        cv2.imwrite(str(video_dir / "segmentation" / f"{f:09d}.png"), np.zeros((H, W), np.uint8))

    if with_frames:
        frames_dir = video_dir / "frames"
        frames_dir.mkdir()
        for f in ANNOTATED:
            cv2.imwrite(str(frames_dir / f"{f:09d}.jpg"), np.full((H, W, 3), 200, np.uint8))
    return tmp_path


def test_loads_frame_and_mask(tmp_path):
    ds = SARRARP50Dataset(root=str(_make_root(tmp_path)))

    assert len(ds) == len(ANNOTATED)
    sample = ds._load_sample(1)
    assert sample["image"].shape == (H, W, 3)
    assert sample["mask"].shape == (H, W)
    assert sample["frame"] == ANNOTATED[1]
    assert abs(int(sample["image"].mean()) - 200) <= 2


def test_missing_frames_dir_raises_with_hint(tmp_path):
    root = _make_root(tmp_path, with_frames=False)
    with pytest.raises(FileNotFoundError, match="extract_sarrarp50_frames"):
        SARRARP50Dataset(root=str(root))


def test_missing_single_jpg_raises_at_index_time(tmp_path):
    root = _make_root(tmp_path)
    (root / "train" / "video_01" / "frames" / f"{ANNOTATED[1]:09d}.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 frames missing"):
        SARRARP50Dataset(root=str(root))


def test_corrupt_jpg_raises_at_load_time(tmp_path):
    root = _make_root(tmp_path)
    (root / "train" / "video_01" / "frames" / f"{ANNOTATED[0]:09d}.jpg").write_bytes(b"not a jpeg")
    ds = SARRARP50Dataset(root=str(root))
    with pytest.raises(RuntimeError, match="Unable to read frame"):
        ds._load_sample(0)
