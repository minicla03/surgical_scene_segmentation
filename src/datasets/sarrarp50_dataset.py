from __future__ import annotations

import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from torch.utils.data import Subset

from src.datasets.base_dataset import BaseSegmentationDataset

# video_11_1 and video_11_2 are two parts of the same surgery (video_11).
_SURGERY_RE = re.compile(r"^(video_\d+)(?:_\d+)?$")


def surgery_of(video: str) -> str:
    """Surgery id of a video folder: 'video_11_2' -> 'video_11', 'video_07' -> 'video_07'."""
    match = _SURGERY_RE.match(video)
    if match is None:
        raise ValueError(f"Unexpected SAR-RARP50 video folder name: {video!r}")
    return match.group(1)


class SARRARP50Dataset(BaseSegmentationDataset):
    """
    SAR-RARP50 semantic segmentation dataset.

    Expected directory structure:

        root/
        ├── train/                          (official train: video_01 ... video_40)
        │   ├── video_01/
        │   │   ├── frames/                 (JPEG, one per mask, same stem)
        │   │   │   ├── 000000060.jpg
        │   │   │   └── ...
        │   │   └── segmentation/
        │   │       ├── 000000060.png
        │   │       └── ...
        │   ├── ...
        │
        ├── val/                            (optional: validation surgeries moved out of train/)
        │   └── ...
        │
        ├── test/                           (official test: video_41 ... video_50)
        │   └── ...
        │
        └── splits/                         (validation plans, see create_split)
            └── holdout_val20_seed42.json

    SAR-RARP50 has no official validation set. ``create_split`` keeps the official test as the
    test set and carves the validation out of the official training surgeries
    (src.datasets.holdout). ``video_XX_1`` and ``video_XX_2`` are the same surgery: every sample
    carries a ``surgery`` key and the surgeries, not the folders, are the split unit.

    The official training set is ``train/`` + ``val/``: the plan is always computed on all 40
    training surgeries. ``val/`` is only a mirror of the plan on disk
    (scripts/organize_sarrarp50_folders.py); when it holds videos, they must be exactly the
    validation surgeries of the plan, otherwise ``create_split`` fails.

    Old layouts: ``val/`` is read as the test set when ``test/`` does not exist; a ``val/`` that
    is a link to ``test/`` is ignored, so no video is indexed twice.

    The frames/ folders are produced once from the videos by
    scripts/extract_sarrarp50_frames.py (reading frames by seeking in the .avi
    is far too slow for training).
    """

    CLASS_NAMES = [
        "Background", "Tool clasper", "Tool wrist", "Tool shaft",
        "Suturing needle", "Thread", "Suction tool", "Needle Holder",
        "Clamps", "Catheter",
    ]

    VALID_SPLITS = {"train", "val", "test"}

    # folder -> official SAR-RARP50 split (val/ holds official training surgeries)
    OFFICIAL_SPLIT = {"train": "train", "val": "train", "test": "test"}

    def __init__(
        self,
        root: str,
        split: Optional[str] = None,
        preload_metadata: bool = True,
    ):
        super().__init__(root=root)

        self.root = Path(root)
        self.split = split
        self.samples: List[Dict] = []

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

        if split is None:
            self.split_root = None
            if preload_metadata:
                self._build_all_index()
            return

        if split not in self.VALID_SPLITS:
            raise ValueError(
                f"Unsupported split '{split}'. Expected one of: {sorted(self.VALID_SPLITS)}."
            )

        self.split_root = self._split_dir(split)
        if preload_metadata:
            self._build_index(split)

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------
    def _val_is_own_folder(self) -> bool:
        """``val/`` exists, ``test/`` exists too and ``val/`` is not a link to it."""
        val, test = self.root / "val", self.root / "test"
        return val.is_dir() and test.is_dir() and val.resolve() != test.resolve()

    def _split_dir(self, split: str) -> Path:
        """Folder of a split (``test`` falls back to the old ``val/`` folder)."""
        path = self.root / split
        if split == "val" and not (
            self._val_is_own_folder() and any(x.name.startswith("video_") for x in path.iterdir())
        ):
            raise FileNotFoundError(f"No validation folder distinct from test/ in {self.root}")
        if split == "test" and not path.exists() and (self.root / "val").is_dir():
            warnings.warn(
                f"{self.root}/test not found: reading {self.root}/val as the official test set "
                "(old layout).",
                stacklevel=3,
            )
            path = self.root / "val"
        if not path.exists():
            raise FileNotFoundError(f"SAR-RARP50 split not found: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"SAR-RARP50 split path is not a directory: {path}")
        return path

    def _build_all_index(self) -> None:
        """Index train/, val/ (when it is its own folder) and test/."""
        for split in ("train", "val", "test"):
            try:
                self._split_dir(split)
            except FileNotFoundError:
                continue
            self._build_index(split)

        if not self.samples:
            raise RuntimeError(f"No segmentation samples found in {self.root}")

    def _build_index(self, split: str) -> None:
        """Build an index containing every annotated frame in a split."""
        split_root = self._split_dir(split)

        video_dirs = sorted(
            path for path in split_root.iterdir()
            if path.is_dir() and path.name.startswith("video_")
        )

        if not video_dirs:
            raise RuntimeError(f"No video directories found in {split_root}")

        for video_dir in video_dirs:
            segmentation_dir = video_dir / "segmentation"
            frames_dir = video_dir / "frames"

            if not frames_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing frames directory: {frames_dir}. "
                    f"Run scripts/extract_sarrarp50_frames.py first."
                )

            if not segmentation_dir.exists():
                raise FileNotFoundError(f"Missing segmentation directory: {segmentation_dir}")

            if not segmentation_dir.is_dir():
                raise NotADirectoryError(f"Segmentation path is not a directory: {segmentation_dir}")

            mask_paths = sorted(segmentation_dir.glob("*.png"))

            # One listdir per video instead of one stat per frame (slow on network filesystems).
            available_frames = {path.stem for path in frames_dir.glob("*.jpg")}
            missing = [p.stem for p in mask_paths if p.stem not in available_frames]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} frames missing in {frames_dir} (e.g. {missing[0]}.jpg). "
                    f"Run scripts/extract_sarrarp50_frames.py to complete the extraction."
                )

            surgery = surgery_of(video_dir.name)
            for mask_path in mask_paths:
                try:
                    frame_id = int(mask_path.stem)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid mask filename: {mask_path.name}. "
                        f"Expected format '<frame_id>.png'."
                    ) from exc

                self.samples.append({
                    "split": split,
                    "official_split": self.OFFICIAL_SPLIT[split],
                    "video": video_dir.name,
                    "surgery": surgery,
                    "frame_path": frames_dir / f"{mask_path.stem}.jpg",
                    "mask_path": mask_path,
                    "frame": frame_id,
                })

    def __len__(self) -> int:
        """Return the number of annotated frames."""
        return len(self.samples)

    def _load_sample(self, index: int) -> Dict:
        """Load one RGB frame and its segmentation mask."""
        sample_info = self.samples[index]

        frame_path = sample_info["frame_path"]
        mask_path = sample_info["mask_path"]
        frame_id = sample_info["frame"]

        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Unable to read frame: {frame_path}")

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise RuntimeError(f"Unable to read mask: {mask_path}")

        if image.shape[:2] != mask.shape[:2]:
            raise RuntimeError(
                f"Image/mask size mismatch for {sample_info['video']} frame {frame_id}: "
                f"image={image.shape}, mask={mask.shape}"
            )

        # The mask is uint8 (>= 0), so only the maximum needs checking; np.unique would sort the
        # whole 1080p mask at every sample.
        if mask.max() >= self.num_classes:
            invalid_values = [
                int(value) for value in np.unique(mask)
                if int(value) >= self.num_classes
            ]
            raise ValueError(
                f"Invalid class IDs found in mask {mask_path}: {invalid_values}. "
                f"Expected values in [0, {self.num_classes - 1}]."
            )

        return {
            "image": image,
            "mask": mask,
            "video": sample_info["video"],
            "surgery": sample_info["surgery"],
            "frame": frame_id,
        }

    # ------------------------------------------------------------------
    # Pixel counts (masks only, no JPEG decoding)
    # ------------------------------------------------------------------
    def mask_pixel_counts(self, indices: List[int], workers: int = 8) -> np.ndarray:
        """(len(indices), C) pixels of every class in the masks of ``indices``."""
        class_count = self.num_classes

        def count(index: int) -> np.ndarray:
            path = self.samples[index]["mask_path"]
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"Unable to read mask: {path}")
            counts = np.bincount(mask.ravel(), minlength=256)
            if counts[class_count:].any():
                raise ValueError(f"Invalid class IDs found in mask {path}.")
            return counts[:class_count].astype(np.int64)

        if workers <= 1:
            return np.stack([count(i) for i in indices])
        # cv2 releases the GIL while decoding: threads are enough.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return np.stack(list(pool.map(count, indices, chunksize=64)))

    # ------------------------------------------------------------------
    # Split
    # ------------------------------------------------------------------
    def _get_split_indices(self, split: str) -> List[int]:
        """Return indices of the samples read from one folder (train / val / test)."""
        return [idx for idx, sample in enumerate(self.samples) if sample["split"] == split]

    def _official_indices(self, split: str) -> List[int]:
        """Indices of an official split: 'train' = train/ + val/, 'test' = test/."""
        return [i for i, sample in enumerate(self.samples) if sample["official_split"] == split]

    def holdout_plan(
        self,
        val_ratio: float = 0.2,
        seed: int = 42,
        n_restarts: int = 50,
        balance_min_pixel_pct: float = 0.0,
        size_weight: float = 0.5,
        split_dir: str | Path | None = None,
        split_file: str | Path | None = None,
        workers: int = 8,
        recompute: bool = False,
    ):
        """Validation plan over the training surgeries, loaded from / saved to a JSON file.

        The file (default ``<root>/splits/holdout_val<ratio%>_seed<seed>.json``) is created the
        first time, from the pixel counts of the training masks, and reused afterwards: every run
        with the same parameters gets exactly the same validation surgeries. A file whose
        parameters or surgeries do not match the request is an error (never silently reused).
        """
        from src.datasets.holdout import HoldoutPlan, plan_holdout, plan_matches

        params = {
            "val_ratio": float(val_ratio),
            "seed": int(seed),
            "n_restarts": int(n_restarts),
            "balance_min_pixel_pct": float(balance_min_pixel_pct),
            "size_weight": float(size_weight),
        }
        path = self.holdout_path(val_ratio, seed, split_dir, split_file)

        train_indices = self._official_indices("train")
        if not train_indices:
            raise RuntimeError("No training samples: the validation is carved out of train/.")
        surgeries: Dict[str, List[int]] = {}
        for index in train_indices:
            surgeries.setdefault(self.samples[index]["surgery"], []).append(index)

        if path.exists() and not recompute:
            plan = HoldoutPlan.load(path)
            problems = plan_matches(plan, params, list(surgeries))
            sizes = dict(zip(plan.group_ids, plan.group_sizes.tolist()))
            problems += [
                f"{s}: saved {sizes[s]} frames, dataset {len(idx)}"
                for s, idx in surgeries.items()
                if s in sizes and sizes[s] != len(idx)
            ]
            if problems:
                raise ValueError(
                    f"The saved validation plan {path} does not match the request:\n  "
                    + "\n  ".join(problems)
                    + "\nUse another split_file, or regenerate it with "
                    "scripts/make_sarrarp50_split.py --recompute."
                )
            print(f"[SAR-RARP50] Validation plan loaded from {path}", flush=True)
            return plan, path

        print(
            f"[SAR-RARP50] Computing the validation plan from {len(train_indices)} training masks "
            f"(saved to {path})...",
            flush=True,
        )
        ordered = [i for idx in surgeries.values() for i in idx]
        counts = self.mask_pixel_counts(ordered, workers=workers)
        by_index = dict(zip(ordered, counts))
        group_ids = list(surgeries)
        pixels = np.stack([np.sum([by_index[i] for i in surgeries[s]], axis=0) for s in group_ids])

        plan = plan_holdout(
            group_pixels=pixels,
            group_ids=group_ids,
            class_names=self.CLASS_NAMES,
            group_sizes=[len(surgeries[s]) for s in group_ids],
            **params,
        )
        videos: Dict[str, set] = {}
        for index in train_indices:
            videos.setdefault(self.samples[index]["surgery"], set()).add(self.samples[index]["video"])
        plan.extra = {
            "dataset": "SAR-RARP50",
            "group_by": "surgery",
            "test": "official test set (test/, video_41 ... video_50), untouched",
            "videos": {s: sorted(v) for s, v in sorted(videos.items())},
        }
        plan.save(path)
        print(f"[SAR-RARP50] Validation plan saved to {path}", flush=True)
        return plan, path

    def holdout_path(
        self,
        val_ratio: float,
        seed: int,
        split_dir: str | Path | None = None,
        split_file: str | Path | None = None,
    ) -> Path:
        if split_file:
            return Path(split_file)
        directory = Path(split_dir) if split_dir else self.root / "splits"
        ratio = f"{100 * float(val_ratio):g}".replace(".", "p")
        return directory / f"holdout_val{ratio}_seed{int(seed)}.json"

    def create_split(
        self,
        strategy: str,
        group_by: str = "surgery",
        validation: Optional[Dict[str, Any]] = None,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        stratified: bool = False,
    ) -> tuple[Subset, Subset, Subset]:
        """
        Official train / test split, validation carved out of the training surgeries.

        ``validation`` holds the parameters of :meth:`holdout_plan` (``ratio``, ``seed``,
        ``n_restarts``, ``balance_min_pixel_pct``, ``size_weight``, ``split_dir``,
        ``split_file``, ``workers``). The ``*_ratio``, ``seed`` and ``stratified`` arguments
        belong to the percentage strategy of other datasets and are ignored.
        """
        if strategy != "official":
            raise ValueError("SAR-RARP50 provides an official split. Use strategy='official'.")

        if group_by != "surgery":
            raise ValueError(
                "SAR-RARP50 must be split by surgery (group_by='surgery'): video_XX_1 and "
                "video_XX_2 are the same surgery."
            )

        if validation is None:
            raise ValueError(
                "SAR-RARP50 has no official validation set: set data.split.validation "
                "(e.g. {ratio: 0.2, seed: 42}) to carve it out of the training surgeries."
            )

        options = dict(validation)
        unknown = set(options) - {
            "ratio", "seed", "n_restarts", "balance_min_pixel_pct", "size_weight",
            "split_dir", "split_file", "workers",
        }
        if unknown:
            raise ValueError(f"Unknown data.split.validation keys: {sorted(unknown)}")

        plan, path = self.holdout_plan(
            val_ratio=float(options.get("ratio", 0.2)),
            seed=int(options.get("seed", 42)),
            n_restarts=int(options.get("n_restarts", 50)),
            balance_min_pixel_pct=float(options.get("balance_min_pixel_pct", 0.0)),
            size_weight=float(options.get("size_weight", 0.5)),
            split_dir=options.get("split_dir"),
            split_file=options.get("split_file"),
            workers=int(options.get("workers", 8)),
        )
        self.holdout = plan
        self.holdout_file = path

        val_surgeries = set(plan.groups()["validation"])
        folder_val = {self.samples[i]["surgery"] for i in self._get_split_indices("val")}
        if folder_val and folder_val != val_surgeries:
            raise ValueError(
                f"{self.root}/val holds {sorted(folder_val)}, but the plan {path} validates "
                f"{sorted(val_surgeries)}. Reorganise the folders with "
                f"scripts/organize_sarrarp50_folders.py --plan {path}."
            )
        train_indices, val_indices = [], []
        for index in self._official_indices("train"):
            target = val_indices if self.samples[index]["surgery"] in val_surgeries else train_indices
            target.append(index)
        test_indices = self._official_indices("test")
        if not test_indices:
            raise RuntimeError(f"No test samples found in {self.root}/test.")

        self.log_split(
            train_groups=self._get_groups(train_indices),
            val_groups=self._get_groups(val_indices),
            test_groups=self._get_groups(test_indices),
            group_key="surgery",
        )
        self._print_holdout(plan)

        return Subset(self, train_indices), Subset(self, val_indices), Subset(self, test_indices)

    @staticmethod
    def _print_holdout(plan) -> None:
        summary = plan.summary()
        table = plan.distribution_table()
        print(
            f"\nValidation: {summary['groups_validation']} surgeries, "
            f"{summary['frames_validation']} frames ({summary['frames_validation_pct']:.1f}%), "
            f"pixel-share deviation mean {summary['mean_abs_rel_dev_pct']:.1f}% / "
            f"max {summary['max_abs_rel_dev_pct']:.1f}%"
        )
        print(f"{'Class':18s}{'all %':>9s}{'val %':>9s}{'rel dev':>9s}{'val surg':>10s}")
        for _, row in table.iterrows():
            print(
                f"{row['class'][:18]:18s}{row['pixel_pct_all']:9.3f}{row['pixel_pct_validation']:9.3f}"
                f"{row['validation_rel_dev_pct']:8.1f}%{row['groups_validation']:10d}"
            )
        print("=" * 60)

    def _get_groups(self, indices: List[int]) -> List[str]:
        """Return unique surgery IDs for a set of samples."""
        return sorted({self.samples[index]["surgery"] for index in indices})
