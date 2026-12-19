"""What the benchmark says about a dataset and one of its splits.

Everything comes from the configuration of the supervised benchmark (``configs/config.yaml`` with the dataset's
baseline), so INSID3 sees the same partition, classes, excluded classes and metric grid as the other models.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig

from src.datasets.split_config import create_split_kwargs
from src.datasets.transformation.factory import TransformFactory
from src.datasets.validation import _load_raw_sample, get_class_names
from src.insid3.bookkeeping import jsonable, sha256_file
from src.insid3.paths import REPO_ROOT
from src.insid3.references import frame_identity


def benchmark_cfg(dataset: str | None = None) -> DictConfig:
    """Composed benchmark configuration of a dataset (None: the default one, e.g. for the W&B project)."""
    overrides = [f"dataset=baseline/{dataset}", f"training=baseline/{dataset}"] if dataset else []
    with initialize_config_dir(version_base=None, config_dir=str(REPO_ROOT / "configs")):
        return compose(config_name="config", overrides=overrides)


def split_fold(split: str) -> int | None:
    """``official`` -> None, ``fold<k>`` -> k."""
    return None if split == "official" else int(str(split).removeprefix("fold"))


def load_manifest(directory: Path, dataset: str, split: str, *, split_kwargs: dict | None = None,
                  sha256: str | None = None) -> tuple[Path, dict]:
    """Reference draws of a split. ``split_kwargs``: the arguments they must have been drawn with;
    ``sha256``: the file a run has used."""
    path = Path(directory) / f"{dataset}_{split}.json"
    if sha256 is not None and sha256_file(path) != sha256:
        raise RuntimeError(f"{path} is not the manifest this run used")
    manifest = json.loads(path.read_text())
    if split_kwargs is not None and jsonable(manifest["split_kwargs"]) != jsonable(split_kwargs):
        raise RuntimeError(f"{path} was drawn with other split arguments")
    return path, manifest


@dataclass
class BenchmarkContext:
    """A dataset of the benchmark and, after ``with_split``, one of its partitions."""

    name: str
    cfg: DictConfig
    dataset: Any
    class_names: list[str]
    excluded: set[int]
    split: str | None = None
    split_kwargs: dict | None = None
    subsets: dict[str, list[int] | None] = field(default_factory=dict, repr=False)   # train / val / test -> indices

    @classmethod
    def load(cls, name: str, split: str | None = None) -> "BenchmarkContext":
        cfg = benchmark_cfg(name)
        dataset = instantiate(cfg.data.dataset)
        class_names = get_class_names(dataset)
        excluded = {class_names.index(n) for n in (cfg.data.get("excluded_classes") or [])}
        context = cls(name=name, cfg=cfg, dataset=dataset, class_names=class_names, excluded=excluded)
        return context if split is None else context.with_split(split)

    @property
    def split_names(self) -> list[str]:
        split = self.cfg.data.split
        return [f"fold{k}" for k in range(int(split.get("n_folds", 4)))] if split.strategy == "kfold" else ["official"]

    def with_split(self, split: str) -> "BenchmarkContext":
        """The same dataset with a partition, built exactly as the benchmark builds it."""
        kwargs = create_split_kwargs(self.cfg.data.split, int(self.cfg.experiment.seed), fold_index=split_fold(split))
        parts = zip(("train", "val", "test"), self.dataset.create_split(**kwargs))
        subsets = {k: None if s is None else [int(i) for i in s.indices] for k, s in parts}
        return dataclasses.replace(self, split=split, split_kwargs=kwargs, subsets=subsets)

    # ------------------------------------------------------------ classes
    @property
    def class_ids(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.class_names)}

    @property
    def background(self) -> int:
        found = [i for i, n in enumerate(self.class_names) if "background" in n.lower()]
        if len(found) != 1:
            raise ValueError(f"expected one background class, got {found}")
        return found[0]

    @property
    def evaluable(self) -> list[str]:
        """Classes that can be queried: not excluded, not background."""
        return [n for i, n in enumerate(self.class_names) if i not in self.excluded and "background" not in n.lower()]

    @property
    def metric_size(self) -> tuple[int, int] | None:
        """Metric grid of the benchmark; None = native resolution."""
        tf = TransformFactory(self.cfg)
        if tf.valid_region() is not None:
            raise NotImplementedError("padded preprocessing: crop to the valid region first")
        return None if tf.native_resolution() else tuple(int(v) for v in self.cfg.preprocessing.image.size)

    # ------------------------------------------------------------ frames
    def evaluated_indices(self, eval_split: str) -> list[int]:
        """Sorted dataset indices of the ``test`` or ``val`` set of the split."""
        indices = {k: self.subsets[k] for k in ("test", "val")}[eval_split]
        if indices is None:
            raise ValueError(f"{self.name}/{self.split} has no {eval_split} set")
        return sorted(indices)

    def identity(self, index: int) -> tuple[str, str, str, int]:
        """(frame id, group, video, time)."""
        return frame_identity(self.name, self.dataset.samples[index])

    def frame_id(self, index: int) -> str:
        return self.identity(index)[0]

    def group(self, frame_id: str) -> str:
        """Video (CholecSeg8k) or surgery of a frame."""
        return self.identity(self.index_of[frame_id])[1]

    @cached_property
    def index_of(self) -> dict[str, int]:
        """{frame id: dataset index}."""
        out = {self.frame_id(i): i for i in range(len(self.dataset.samples))}
        if len(out) != len(self.dataset.samples):
            raise ValueError("frame ids are not unique")
        return out

    def by_frame_id(self, indices: Iterable[int]) -> list[int]:
        return sorted(indices, key=self.frame_id)

    def sample(self, frame: int | str) -> dict:
        """``image`` (RGB) and ``mask`` at native resolution, by dataset index or frame id."""
        return _load_raw_sample(self.dataset, self.index_of[frame] if isinstance(frame, str) else frame)
