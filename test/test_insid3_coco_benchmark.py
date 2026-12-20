"""COCO-20i benchmark episodes (src/insid3/coco_benchmark.py) against the official DatasetCOCO.load_frame."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.insid3 import coco_benchmark as B
from src.insid3.calibration import COCO_ROOT
from src.insid3.model_factory import import_official

pytestmark = pytest.mark.skipif(not (COCO_ROOT / "splits" / "val" / "fold0.pkl").exists(),
                                reason="COCO-20i splits not available")


class _FakeImage:
    """Stands in for PIL.Image in the official module: records names instead of reading files."""

    class _Img:
        def __init__(self, path):
            self.path = path

        def convert(self, _mode):
            return self.path

    @classmethod
    def open(cls, path):
        return cls._Img(path)


@pytest.mark.parametrize("fold", [0, 3])
def test_episodes_equal_the_official_load_frame(fold, monkeypatch):
    import_official()
    from datasets import coco  # noqa: PLC0415
    monkeypatch.setattr(coco, "Image", _FakeImage)
    monkeypatch.setattr(coco.DatasetCOCO, "read_mask", lambda self, name: torch.zeros(2, 2))
    ds = coco.DatasetCOCO(datapath=str(COCO_ROOT.parent), fold=fold, shot=1)
    assert ds.class_ids == B.fold_class_ids(fold)
    np.random.seed(0)
    official = []
    for _ in range(60):
        tgt, _, refs, _, cls = ds.load_frame()
        official.append((int(cls), tgt, refs[0]))
    ours = [(e["class_id"], str(COCO_ROOT / e["target"]), str(COCO_ROOT / e["reference"]))
            for e in B.official_episodes(fold, seed=0, n=60)]
    assert ours == official


def test_fold_classes_partition_the_80_classes():
    allc = [c for f in range(4) for c in B.fold_class_ids(f)]
    assert sorted(allc) == list(range(80))
