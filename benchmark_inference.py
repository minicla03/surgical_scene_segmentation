"""Inference latency / FPS of every model on ONE GPU, batch 1, same resolution, pre- and
post-processing included. Median and 95th percentile.

    python benchmark_inference.py                                   # configs/benchmark/latency.yaml
    python benchmark_inference.py n_iters=200 native_size=[1024,1280]  # OmegaConf dot-list overrides

Independent of the datasets: synthetic frames of size ``native_size``, ``num_classes`` output
classes, no trained checkpoint (the latency does not depend on pixel values or weights).
The models and their input normalization are built from the same Hydra configs used for training.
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

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
BENCH_CONFIG = CONFIG_DIR / "benchmark" / "latency.yaml"
# Hydra needs a dataset group to compose configs/config.yaml. Only its image preprocessing flags
# are used (the same in every baseline dataset); num_classes and the sizes come from latency.yaml.
CONFIG_TEMPLATE = "cholec_seg8k"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# =========================================================
# CONFIG
# =========================================================

def compose_experiment(model_spec: DictConfig, bench: DictConfig) -> DictConfig:
    overrides = [
        f"dataset=baseline/{CONFIG_TEMPLATE}",
        f"training=baseline/{CONFIG_TEMPLATE}",
        f"model={model_spec.config}",
        *list(model_spec.get("overrides") or []),
    ]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    cfg.preprocessing.image.size = list(bench.resolution)
    cfg.data.num_classes = int(bench.num_classes)
    return cfg


# =========================================================
# FRAMES / MODEL
# =========================================================

def make_frames(bench: DictConfig) -> list[np.ndarray]:
    """n_frames random RGB uint8 frames of size native_size (not timed)."""
    rng = np.random.default_rng(int(bench.seed))
    shape = (*[int(v) for v in bench.native_size], 3)
    return [rng.integers(0, 256, size=shape, dtype=np.uint8) for _ in range(int(bench.n_frames))]


def build_model(cfg: DictConfig, bench: DictConfig, device: torch.device) -> torch.nn.Module:
    arch = cfg.model.architecture
    if "pretrained" in arch:
        # Architecture only: no pretrained weights to load. The input normalization still
        # follows model.pretrained.
        arch.pretrained = False
    torch.manual_seed(int(bench.seed))
    return instantiate(arch).to(device).eval()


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
    "model", "num_classes", "params_M", "native_size", "input_size",
    "median_ms", "p95_ms", "fps_median", "fps_p95", "mean_ms", "std_ms", "min_ms", "max_ms",
    "pre_median_ms", "forward_median_ms", "post_median_ms", "peak_memory_mb", "n",
    "env", "host", "gpu",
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
    """New rows replace previous rows of the same model key; config order."""
    by_key = {r["model_key"]: r for r in previous}
    by_key.update({r["model_key"]: r for r in new})
    order = {m.key: i for i, m in enumerate(bench.models)}
    return sorted(by_key.values(), key=lambda r: order.get(r["model_key"], 1e9))


def write_outputs(out_dir: Path, rows: list[dict], raw: dict, envs: dict, bench: DictConfig) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "| Model | Latency median (ms) | Latency p95 (ms) | FPS (median) | FPS (p95) | Params (M) | Env | GPU / host |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['model']} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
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
    frames = make_frames(bench)
    log(f"{len(frames)} synthetic frames, native size {frames[0].shape[:2]}, {bench.num_classes} classes")
    for spec in specs:
        cfg = compose_experiment(spec, bench)
        model = build_model(cfg, bench, device)
        pipeline = build_pipeline(cfg, bench, model, device)

        result = InferenceBenchmark(pipeline, int(bench.n_warmup), int(bench.n_iters)).run(frames)
        summary = result.summary()
        row = {
            "model_key": str(spec.key),
            "model": str(spec.label),
            "env": env_tag,
            "host": env["host"],
            "gpu": env.get("gpu"),
            "num_classes": int(cfg.data.num_classes),
            "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "native_size": "x".join(map(str, frames[0].shape[:2])),
            "input_size": "x".join(map(str, bench.resolution)),
            **summary,
        }
        rows.append(row)
        raw[str(spec.key)] = {
            "total": result.total_ms, "pre": result.pre_ms,
            "forward": result.forward_ms, "post": result.post_ms,
        }
        log(
            f"{spec.label}: median {summary['median_ms']:.2f} ms | "
            f"p95 {summary['p95_ms']:.2f} ms | {summary['fps_median']:.1f} FPS | "
            f"pre/fwd/post {summary['pre_median_ms']:.2f}/{summary['forward_median_ms']:.2f}/"
            f"{summary['post_median_ms']:.2f} ms | peak {summary['peak_memory_mb']:.0f} MB"
        )

        del model, pipeline
        torch.cuda.empty_cache()
        # partial results survive a crash; W&B updated after every row
        all_rows = merge_rows(previous["results"], rows, bench)
        write_outputs(out_dir, all_rows, raw, envs, bench)
        wandb_logger.log_result(row, raw[str(spec.key)], all_rows)


if __name__ == "__main__":
    main(sys.argv[1:])
