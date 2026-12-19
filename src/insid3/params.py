"""INSID3 hyperparameters and configuration files (``configs/insid3/``).

``experiment.yaml`` holds the paper defaults; an encoder of the study has a preset
``encoder/<name>.yaml`` written by ``scripts/insid3/make_encoder_configs.py`` from its COCO-20i
calibration. ``encoder=<name>`` on the command line replaces the whole ``insid3`` block with the preset.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from omegaconf import DictConfig, OmegaConf

from src.insid3 import paths  # noqa: F401  (registers the ``insid3_path`` resolver used by the configs)
from src.insid3.paths import REPO_ROOT

CONFIG_DIR = REPO_ROOT / "configs" / "insid3"
ENCODER_CONFIG_DIR = CONFIG_DIR / "encoder"
ENCODER_KEYS = ("image_size", "svd_components", "s_frac", "tau", "merge_threshold", "crf_size")
# Paper values (Tab. 6): s = 500 of the 1024 columns of the DINOv3-L basis, the same fraction elsewhere
PAPER_CELL = {"tau": 0.6, "s_frac": 500 / 1024, "alpha": 0.2}


@dataclass(frozen=True)
class Insid3Params:
    """Parameters of the official ``INSID3`` object; defaults = the paper's."""

    image_size: int = 1024
    svd_components: int = 500        # debiasing rank; 0 = no debiasing, as the official ``U[:, :0]``
    tau: float = 0.6
    merge_threshold: float = 0.2     # alpha
    crf_size: int = 640
    model_size: str = "large"        # official DINOv3 size, only without a study encoder

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "Insid3Params":
        return cls(image_size=int(cfg["image_size"]), svd_components=int(cfg["svd_components"]), tau=float(cfg["tau"]),
                   merge_threshold=float(cfg["merge_threshold"]), crf_size=int(cfg["crf_size"]),
                   model_size=str(cfg.get("model_size", "large")))


def basis_columns(channels: int, stride: int, image_size: int) -> int:
    """Columns of the full positional basis: min(channels, patches) of the constant image. It is the channel
    count for every ViT/16 and LemonFM stage 3 at 1024; LemonFM stage 4 has 1536 channels but 1024 patches."""
    return min(channels, (image_size // stride) ** 2)


def rank_of_fraction(s_frac: float, columns: int) -> int:
    """Debiasing rank of a fraction of the basis columns."""
    return int(round(s_frac * columns))


def load_config(name: str, cli: Sequence[str] = ()) -> DictConfig:
    """``configs/insid3/<name>.yaml`` with the ``key=value`` command-line overrides."""
    return OmegaConf.merge(OmegaConf.load(CONFIG_DIR / f"{name}.yaml"), OmegaConf.from_cli(list(cli)))


def load_encoder_config(name: str) -> DictConfig:
    path = ENCODER_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path}: no config for encoder {name} (scripts/insid3/make_encoder_configs.py)")
    cfg = OmegaConf.load(path)
    if cfg.name != name:
        raise ValueError(f"{path} is the config of {cfg.name}, not {name}")
    return cfg


def load_experiment_config(cli: Sequence[str] = ()) -> tuple[DictConfig, DictConfig | None]:
    """Experiment configuration and, in the encoder study (``encoder=<name>``), the encoder's preset.
    Without an encoder: official DINOv3-L with the ``insid3`` block of the file."""
    cfg = load_config("experiment", cli)
    encoder_cfg = None
    if cfg.get("encoder"):
        encoder_cfg = load_encoder_config(str(cfg.encoder))
        cfg.insid3 = OmegaConf.create({k: encoder_cfg[k] for k in ENCODER_KEYS})
    return cfg, encoder_cfg
