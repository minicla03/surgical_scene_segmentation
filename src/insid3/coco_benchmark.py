"""COCO-20i benchmark evaluation of INSID3 per encoder: the protocol of the paper's Tab. 8 (design doc 10.2).

The official evaluation (``INSID3/inference_segmentation.py --dataset coco --fold f``) runs one fold at a
time: ``np.random.seed(seed)`` (default 0) at start, ``DatasetCOCO(split='val', fold=f, shot=1)`` read by a
``DataLoader`` with ``num_workers=0`` and ``shuffle=False``, 1000 episodes, ``AverageMeter`` over the
fold's 20 classes. The paper's COCO-20i number is the mean over the four folds.

``official_episodes`` draws the same episodes: the same ``np.random`` calls of ``DatasetCOCO.load_frame``
in the same order. Nothing else draws from ``np.random`` in the official loop (the model, the clustering
and the loader do not), so the sequence depends only on the seed; ``test_insid3_coco_benchmark`` checks
the names against ``load_frame`` itself.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from src.insid3.calibration import COCO_ROOT, N_CLASSES

N_FOLDS = 4
EPISODES_PER_FOLD = 1000


def fold_class_ids(fold: int) -> list[int]:
    """``DatasetCOCO.build_class_ids``: classes fold, fold + 4, ..., fold + 76."""
    return [fold + N_FOLDS * v for v in range(N_CLASSES // N_FOLDS)]


def val_classwise(fold: int, root: Path = COCO_ROOT) -> dict:
    # Official COCO-20i split file (HSNet / Matcher), a pickle by format, read with pickle by the
    # official loader as well (``DatasetCOCO.build_img_metadata_classwise``).
    with open(root / "splits" / "val" / f"fold{fold}.pkl", "rb") as fh:
        return pickle.load(fh)


def official_episodes(fold: int, seed: int = 0, n: int = EPISODES_PER_FOLD, shot: int = 1,
                      root: Path = COCO_ROOT) -> list[dict]:
    """The episodes of the official evaluation of one fold, in order."""
    classwise = val_classwise(fold, root)
    class_ids = fold_class_ids(fold)
    np.random.seed(seed)
    episodes = []
    for i in range(n):
        class_sample = np.random.choice(class_ids, 1, replace=False)[0]
        tgt_name = np.random.choice(classwise[class_sample], 1, replace=False)[0]
        ref_names = []
        while True:
            ref_name = np.random.choice(classwise[class_sample], 1, replace=False)[0]
            if tgt_name != ref_name:
                ref_names.append(ref_name)
            if len(ref_names) == shot:
                break
        episodes.append({"id": i, "fold": fold, "class_id": int(class_sample), "target": str(tgt_name),
                         "reference": str(ref_names[0]) if shot == 1 else [str(r) for r in ref_names]})
    return episodes
