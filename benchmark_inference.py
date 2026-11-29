"""Inference latency / FPS of every (dataset, model) pair on ONE GPU, batch 1, same resolution,
pre- and post-processing included. Median and 95th percentile.

    python benchmark_inference.py                              # configs/benchmark/latency.yaml
    python benchmark_inference.py n_iters=200 datasets=[dsad]  # OmegaConf dot-list overrides

Independent of the Trainer: the models, the datasets and the normalization are built
from the same Hydra configs used for training (configs/config.yaml + groups).
Outputs in <output_dir>/latency_<timestamp>/: results.csv, results.md, results.json (with the
environment and the raw per-frame latencies).
"""
from __future__ import annotations

import csv
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.benchmark.latency import InferenceBenchmark, InferencePipeline
from src.benchmark.wandb_logger import BenchmarkWandbLogger
from src.models.pretrained_normalization import resolve_pretrained_normalization
from src.utils.checkpoint import load_checkpoint_file

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
BENCH_CONFIG = CONFIG_DIR / "benchmark" / "latency.yaml"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# =========================================================
# CONFIG
# =========================================================

def compose_experiment(dataset: str, model_spec: DictConfig, bench: DictConfig) -> DictConfig:
    overrides = [
        f"dataset=baseline/{dataset}",
        f"training=baseline/{dataset}",
        f"model={model_spec.config}",
        *list(model_spec.get("overrides") or []),
    ]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    cfg.preprocessing.image.size = list(bench.resolution)
    return cfg


# =========================================================
# FRAMES / MODEL
# =========================================================

def load_frames(cfg: DictConfig, n_frames: int) -> list[np.ndarray]:
    """n_frames evenly spaced RGB uint8 frames of the dataset, decoded once (not timed)."""
    dataset = instantiate(cfg.data.dataset)
    idx = np.unique(np.linspace(0, len(dataset) - 1, num=min(n_frames, len(dataset))).astype(int))
    frames = []
    for i in idx:
        image = np.asarray(dataset[int(i)]["image"])
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected an RGB [H, W, 3] frame, got {image.shape}.")
        frames.append(np.ascontiguousarray(image, dtype=np.uint8))
    return frames


def find_checkpoint(cfg: DictConfig, bench: DictConfig) -> Path | None:
    root = Path(str(cfg.paths.checkpoint))
    if not root.is_dir():
        return None
    candidates = sorted(root.rglob("weights_best_*.pt"))
    prefer = bench.checkpoint.get("prefer")
    if prefer:
        candidates = [c for c in candidates if str(prefer) in str(c)]
    return candidates[0] if candidates else None


def build_model(cfg: DictConfig, bench: DictConfig, device: torch.device):
    ckpt_path = find_checkpoint(cfg, bench)
    if ckpt_path is None and bench.checkpoint.require:
        raise FileNotFoundError(f"No weights_best_*.pt under {cfg.paths.checkpoint}")

    arch = cfg.model.architecture
    if ckpt_path is not None and "pretrained" in arch:
        # The trained weights replace everything: build the architecture only (no download of
        # the ADE20k weights). The input normalization still follows model.pretrained.
        arch.pretrained = False

    torch.manual_seed(int(bench.seed))
    model = instantiate(arch)
    if ckpt_path is not None:
        checkpoint = load_checkpoint_file(ckpt_path)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        weights = str(ckpt_path)
    else:
        weights = "init (no trained checkpoint found)"
    return model.to(device).eval(), weights


def build_pipeline(cfg: DictConfig, bench: DictConfig, model, device) -> InferencePipeline:
    pre_cfg = cfg.preprocessing
    norm = resolve_pretrained_normalization(cfg.model.get("pretrained") or {})
    padding = pre_cfg.get("padding") or {}
    return InferencePipeline(
        model=model,
        device=device,
        resolution=tuple(bench.resolution),
        scale_to_unit=bool(pre_cfg.image.get("normalize", False)),
        mean=norm[0] if norm else None,
        std=norm[1] if norm else None,
        pad_divisor=int(padding.get("divisor", 16)) if padding.get("enabled", False) else None,
        precision=str(bench.precision),
        restore_native_size=bool(bench.restore_native_size),
        interpolation=str(pre_cfg.image.get("interpolation", "bilinear")),
    )


# =========================================================
# ENVIRONMENT
# =========================================================

def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def environment(device: torch.device) -> dict:
    env = {
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "torch_num_threads": torch.get_num_threads(),
        "packages": {p: _version(p) for p in ("monai", "transformers", "mamba-ssm", "causal-conv1d", "nnunetv2")},
    }
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(device)))
        try:
            env["nvidia_smi"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm",
                 "--format=csv,noheader", f"--id={torch.cuda.current_device()}"],
                capture_output=True, text=True, timeout=30,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            env["nvidia_smi"] = None
    return env


# =========================================================
# OUTPUT
# =========================================================

COLUMNS = [
    "dataset", "model", "num_classes", "params_M", "native_size", "input_size",
    "median_ms", "p95_ms", "fps_median", "fps_p95", "mean_ms", "std_ms", "min_ms", "max_ms",
    "pre_median_ms", "forward_median_ms", "post_median_ms", "peak_memory_mb", "n",
    "env", "host", "gpu", "weights",
]


def load_previous(out_dir: Path) -> dict:
    """Results already written in run_dir by another process of the same job (other env)."""
    path = out_dir / "results.json"
    if not path.is_file():
        return {"results": [], "raw_ms": {}, "environments": {}}
    with open(path) as f:
        data = json.load(f)
    return {k: data.get(k, default) for k, default in
            (("results", []), ("raw_ms", {}), ("environments", {}))}


def merge_rows(previous: list[dict], new: list[dict], bench: DictConfig) -> list[dict]:
    """New rows replace previous rows of the same (dataset, model key); config order."""
    by_key = {(r["dataset"], r["model_key"]): r for r in previous}
    by_key.update({(r["dataset"], r["model_key"]): r for r in new})
    order = {(d, m.key): i for i, (d, m) in
             enumerate((d, m) for d in bench.datasets for m in bench.models)}
    return sorted(by_key.values(), key=lambda r: order.get((r["dataset"], r["model_key"]), 1e9))


def write_outputs(out_dir: Path, rows: list[dict], raw: dict, envs: dict, bench: DictConfig) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "| Dataset | Model | Latency median (ms) | Latency p95 (ms) | FPS (median) | FPS (p95) | Params (M) | Env | GPU / host |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['dataset']} | {r['model']} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['fps_median']:.1f} | {r['fps_p95']:.1f} | {r['params_M']:.2f} | "
            f"{r['env']} | {r['gpu']} / {r['host']} |"
        )
    (out_dir / "results.md").write_text("\n".join(md) + "\n")

    with open(out_dir / "results.json", "w") as f:
        json.dump(
            {"benchmark": OmegaConf.to_container(bench, resolve=True), "environments": envs,
             "results": rows, "raw_ms": raw},
            f, indent=2,
        )


# =========================================================
# MAIN
# =========================================================

def main(argv: list[str]) -> None:
    bench = OmegaConf.merge(OmegaConf.load(BENCH_CONFIG), OmegaConf.from_dotlist(argv))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available: the benchmark must run on the GPU.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = bool(bench.cudnn_benchmark)

    env = environment(device)
    log(f"GPU: {env.get('gpu')} | host: {env['host']} | torch {env['torch']} | CUDA {env['cuda']}")
    log(f"Benchmark: {OmegaConf.to_container(bench, resolve=True)}")

    if bench.get("run_dir"):
        out_dir = Path(str(bench.run_dir))
        out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    else:
        out_dir = ROOT / str(bench.output_dir) / f"latency_{datetime.now():%Y%m%d_%H%M%S}"
    env_tag = str(bench.get("env_tag") or "default")
    only = set(bench.models_only) if bench.get("models_only") else None
    specs = [m for m in bench.models if only is None or m.key in only]
    if only is not None and len(specs) != len(only):
        raise ValueError(f"Unknown model keys in models_only: {sorted(only - {m.key for m in bench.models})}")

    previous = load_previous(out_dir)
    envs = {**previous["environments"], env_tag: env}
    raw = dict(previous["raw_ms"])
    rows = []

    wandb_logger = build_wandb_logger(bench, out_dir, env_tag, env)
    exit_code = 1
    try:
        run_benchmarks(bench, specs, device, env, env_tag, out_dir, previous, envs, raw, rows, wandb_logger)
        exit_code = 0
    finally:
        if (out_dir / "results.json").is_file():
            wandb_logger.log_files(out_dir)
        wandb_logger.finish(exit_code)

    log(f"Results: {out_dir}")
    print((out_dir / "results.md").read_text(), flush=True)


def build_wandb_logger(bench: DictConfig, out_dir: Path, env_tag: str, env: dict) -> BenchmarkWandbLogger:
    wb_bench = bench.get("wandb") or {}
    wb_cfg = OmegaConf.load(CONFIG_DIR / "config.yaml").logging.wandb
    mode = wb_bench.get("mode") or wb_cfg.get("mode", "online")
    if not wb_bench.get("enabled", True):
        mode = "disabled"
    return BenchmarkWandbLogger(
        run_id=str(wb_bench.get("run_id") or out_dir.name),
        bench=OmegaConf.to_container(bench, resolve=True),
        env_tag=env_tag,
        environment=env,
        project=str(wb_bench.get("project") or wb_cfg.project),
        entity=wb_cfg.get("entity"),
        mode=str(mode),
    )


def run_benchmarks(bench, specs, device, env, env_tag, out_dir, previous, envs, raw, rows, wandb_logger) -> None:
    for dataset in bench.datasets:
        frames = None
        for spec in specs:
            if dataset not in (spec.get("datasets") or bench.datasets):
                continue
            cfg = compose_experiment(dataset, spec, bench)
            if frames is None:
                log(f"[{dataset}] loading {bench.n_frames} frames...")
                t = time.time()
                frames = load_frames(cfg, int(bench.n_frames))
                log(f"[{dataset}] {len(frames)} frames, native size {frames[0].shape[:2]} ({time.time() - t:.1f}s)")

            model, weights = build_model(cfg, bench, device)
            pipeline = build_pipeline(cfg, bench, model, device)
            log(f"[{dataset}] {cfg.model.name}: weights={weights}")

            result = InferenceBenchmark(pipeline, int(bench.n_warmup), int(bench.n_iters)).run(frames)
            summary = result.summary()
            row = {
                "dataset": dataset,
                "model_key": str(spec.key),
                "model": str(cfg.model.name),
                "env": env_tag,
                "host": env["host"],
                "gpu": env.get("gpu"),
                "num_classes": int(cfg.data.num_classes),
                "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                "native_size": "x".join(map(str, frames[0].shape[:2])),
                "input_size": "x".join(map(str, bench.resolution)),
                "weights": weights,
                **summary,
            }
            rows.append(row)
            raw[f"{dataset}/{spec.key}"] = {
                "total": result.total_ms, "pre": result.pre_ms,
                "forward": result.forward_ms, "post": result.post_ms,
            }
            log(
                f"[{dataset}] {cfg.model.name}: median {summary['median_ms']:.2f} ms | "
                f"p95 {summary['p95_ms']:.2f} ms | {summary['fps_median']:.1f} FPS | "
                f"pre/fwd/post {summary['pre_median_ms']:.2f}/{summary['forward_median_ms']:.2f}/"
                f"{summary['post_median_ms']:.2f} ms | peak {summary['peak_memory_mb']:.0f} MB"
            )

            del model, pipeline
            torch.cuda.empty_cache()
            # partial results survive a crash; W&B updated after every row
            all_rows = merge_rows(previous["results"], rows, bench)
            write_outputs(out_dir, all_rows, raw, envs, bench)
            wandb_logger.log_result(row, raw[f"{dataset}/{spec.key}"], all_rows)


if __name__ == "__main__":
    main(sys.argv[1:])
