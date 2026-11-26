from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from torch.utils.data import Subset

from src.datasets.base_dataset import BaseSegmentationDataset


class SARRARP50Dataset(BaseSegmentationDataset):
    """
    SAR-RARP50 semantic segmentation dataset.

    Expected directory structure:

        root/
        ├── train/
        │   ├── video_01/
        │   │   ├── frames/                 (JPEG, one per mask, same stem)
        │   │   │   ├── 000000060.jpg
        │   │   │   └── ...
        │   │   └── segmentation/
        │   │       ├── 000000060.png
        │   │       └── ...
        │   ├── ...
        │
        ├── val/
        │   └── ...
        │
        └── test/
            └── ...

    The frames/ folders are produced once from the videos by
    scripts/extract_sarrarp50_frames.py (reading frames by seeking in the .avi
    is far too slow for training).

    The dataset is instantiated without a split. The official
    train/validation/test datasets are created through create_split().
    """

    CLASS_NAMES = [
        "Background", "Tool clasper", "Tool wrist", "Tool shaft",
        "Suturing needle", "Thread", "Suction tool", "Needle Holder",
        "Clamps", "Catheter",
    ]

    VALID_SPLITS = {"train", "val", "test"}

    SPLIT_NAMES = {
        "train": "train",
        "validation": "val",
        "test": "test",
    }

    def __init__(
        self,
        root: str,
        split: Optional[str] = None,
        transform=None,
        preload_metadata: bool = True,
    ):
        super().__init__(root=root, transform=transform)

        self.root = Path(root)
        self.split = split

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

        if split is None:
            self.split_root = None
            self.samples: List[Dict] = []
            if preload_metadata:
                self._build_all_index()
            return

        if split not in self.VALID_SPLITS:
            raise ValueError(
                f"Unsupported split '{split}'. Expected one of: {sorted(self.VALID_SPLITS)}."
            )

        self.split_root = self.root / split

        if not self.split_root.exists():
            raise FileNotFoundError(f"SAR-RARP50 split not found: {self.split_root}")

        if not self.split_root.is_dir():
            raise NotADirectoryError(f"SAR-RARP50 split path is not a directory: {self.split_root}")

        self.samples: List[Dict] = []

        if preload_metadata:
            self._build_index(split)

    def _build_all_index(self) -> None:
        """Build an index containing all official dataset splits."""
        self.samples = []

        for split in self.VALID_SPLITS:
            split_root = self.root / split
            if not split_root.exists():
                continue
            self._build_index(split)

        if not self.samples:
            raise RuntimeError(f"No segmentation samples found in {self.root}")

    def _build_index(self, split: str) -> None:
        """Build an index containing every annotated frame in a split."""
        split_root = self.root / split

        if not split_root.exists():
            raise FileNotFoundError(f"SAR-RARP50 split not found: {split_root}")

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
                    "video": video_dir.name,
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
            "frame": frame_id,
        }

    def _get_split_indices(self, split: str) -> List[int]:
        """Return indices belonging to a specific official split."""
        return [idx for idx, sample in enumerate(self.samples) if sample["split"] == split]

    def create_split(
        self,
        strategy: str,
        group_by: str = "video",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        stratified: bool = False,
    ) -> tuple[Subset, Subset, Subset | None]:
        """
        Create the official SAR-RARP50 split.

        SAR-RARP50 already provides the split at video level,
        so ratio, seed and stratification parameters are ignored.
        """
        if strategy != "official":
            raise ValueError("SAR-RARP50 provides an official split. Use strategy='official'.")

        if group_by != "video":
            raise ValueError("SAR-RARP50 supports splitting only by video.")

        train_indices = self._get_split_indices("train")
        val_indices = self._get_split_indices("val")
        test_indices = self._get_split_indices("test")

        train_videos = self._get_videos(train_indices)
        val_videos = self._get_videos(val_indices)
        test_videos = self._get_videos(test_indices)

        self.log_split(
            train_groups=train_videos,
            val_groups=val_videos,
            test_groups=test_videos,
            group_key="video",
        )

        train_dataset = Subset(self, train_indices)
        val_dataset = Subset(self, val_indices)
        test_dataset = Subset(self, test_indices) if test_indices else None

        return train_dataset, val_dataset, test_dataset

    def _get_videos(self, indices: List[int]) -> List[str]:
        """Return unique video IDs for a set of samples."""
        return sorted({self.samples[index]["video"] for index in indices})