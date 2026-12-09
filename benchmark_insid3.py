"""Inference latency / FPS of INSID3 (DINOv3-L) and of the linear-probe control, batch 1, on one GPU.

    python benchmark_insid3.py                              # configs/benchmark/latency_insid3.yaml
    python benchmark_insid3.py n_iters=50 n_list=[4]        # OmegaConf dot-list overrides

Runs in the insid3 environment. Pipeline, stages and timing: src/benchmark/insid3_latency.py.
Writes into the same run_dir files as benchmark_inference.py (results.csv / .md / .json, rows
merged), plus results_insid3.{csv,md} with the per-stage split and the setup costs.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from benchmark_inference import CONFIG_DIR, build_wandb_logger, environment, load_previous, log, write_outputs  # noqa: E402
from insid3_experiment import benchmark_cfg  # noqa: E402
from src.benchmark.insid3_latency import (STAGES, Insid3CellPipeline, baseline_split, check_against_runner,  # noqa: E402
                                          label, model_key, run_latency, select_frames, summarize_stages)
from src.benchmark.latency import summarize_latencies  # noqa: E402
from src.datasets.split_config import create_split_kwargs  # noqa: E402
from src.datasets.validation import _load_raw_sample, get_class_names  # noqa: E402
from src.insid3 import fast as fast_mod  # noqa: E402
from src.insid3.references import frame_identity  # noqa: E402
from src.insid3.runner import Runner, build_cells, git_commit  # noqa: E402

BENCH_CONFIG = CONFIG_DIR / "benchmark" / "latency_insid3.yaml"
INSID3_COLUMNS = ["model", "encoder", "protocol", "n", "draw", "method", "queried_classes", "references",
                  "median_ms", "p95_ms", "fps_median", "fps_p95",
                  *[f"{s}_median_ms" for s in STAGES], "clusters_median", "clusters_max", "peak_memory_mb", "n_iters"]


def main(argv: list[str]) -> None:
    bench = OmegaConf.merge(OmegaConf.load(BENCH_CONFIG), OmegaConf.from_dotlist(argv))
    exp = OmegaConf.load(ROOT / str(bench.experiment_config))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available: the benchmark must run on the GPU.")
    device = torch.device("cuda")
    torch.manual_seed(int(bench.seed))

    env = environment(device)
    env["packages"]["scikit-learn"] = _version("scikit-learn")
    env["insid3_commit"] = git_commit(fast_mod.INSID3_ROOT)
    env["repo_commit"] = git_commit(ROOT)
    log(f"GPU: {env.get('gpu')} | host: {env['host']} | torch {env['torch']} | threads {env['torch_num_threads']}")
    log(f"Benchmark: {OmegaConf.to_container(bench, resolve=True)}")

    out_dir = Path(str(bench.run_dir)) if bench.get("run_dir") else ROOT / str(bench.output_dir) / f"latency_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    env_tag = str(bench.env_tag)

    # ---------------------------------------------------------------- data, split, manifest
    bcfg = benchmark_cfg(str(bench.dataset))
    dataset = instantiate(bcfg.data.dataset)
    class_names = get_class_names(dataset)
    excluded = {class_names.index(n) for n in (bcfg.data.get("excluded_classes") or [])}
    background = [i for i, n in enumerate(class_names) if "background" in n.lower()]
    if len(background) != 1:
        raise ValueError(f"expected one background class, got {background}")
    fold = None if bench.split == "official" else int(str(bench.split).removeprefix("fold"))
    split_kwargs = create_split_kwargs(bcfg.data.split, int(bcfg.experiment.seed), fold_index=fold)
    _, val, test = dataset.create_split(**split_kwargs)
    evaluated = {"test": test, "val": val}[str(bench.eval_split)]
    manifest_path = Path(str(bench.manifest_dir)) / f"{bench.dataset}_{bench.split}.json"
    manifest = json.loads(manifest_path.read_text())
    if json.loads(json.dumps(manifest["split_kwargs"], default=str)) != json.loads(json.dumps(split_kwargs, default=str)):
        raise RuntimeError(f"{manifest_path} was drawn with other split arguments")

    all_targets = sorted(int(i) for i in evaluated.indices)
    ids = {i: frame_identity(str(bench.dataset), dataset.samples[i])[0] for i in all_targets}
    all_targets.sort(key=lambda i: ids[i])
    targets = [all_targets[p] for p in select_frames([ids[i] for i in all_targets], int(bench.n_frames))]

    draw = int(bench.draw)
    cells = [c for c in build_cells(manifest, list(bench.protocols), draw + 1, list(bench.n_list)) if c.draw == draw]
    probe_on = bool(bench.probe.enabled)
    if probe_on:
        probe_cells = [c for c in build_cells(manifest, list(bench.protocols), draw + 1, [int(bench.probe.n)])
                       if c.draw == draw]
        cells += [c for c in probe_cells if c not in cells]
    else:
        probe_cells = []

    # ---------------------------------------------------------------- frames (once for every encoder)
    frames = [np.ascontiguousarray(np.asarray(_load_raw_sample(dataset, i)["image"]), dtype=np.uint8) for i in targets]
    log(f"{len(frames)} {bench.eval_split} frames of {bench.dataset}/{bench.split}, native size {frames[0].shape[:2]}")

    i3 = exp.insid3
    previous = load_previous(out_dir)
    prev_json = _read_json(out_dir / "results.json")
    envs = {**previous["environments"], env_tag: env}
    raw_all = dict(previous["raw_ms"])
    new_rows: list[dict] = []
    setups: dict[str, dict] = {}
    wandb_logger = build_wandb_logger(_wandb_bench(bench, i3), out_dir, env_tag, env)
    common = dict(dataset=dataset, manifest=manifest, cells=cells, probe_cells=probe_cells, targets=targets,
                  frames=frames, class_names=class_names, excluded=excluded, background=background[0],
                  out_dir=out_dir, exp=exp, env=env, env_tag=env_tag)
    # null = the official build (DINOv3-L, paper hyperparameters), as in the main campaign
    encoders = list(bench.encoders) if bench.get("encoders") else [None]
    exit_code = 1
    try:
        for enc_name in encoders:
            model, hparams = build_model(enc_name, bench, i3)
            setup = {**hparams}
            for row, split, raw_entry in bench_encoder(model, enc_name, bench, setup, **common):
                new_rows.append(row)
                raw_all[row["model_key"]] = raw_entry
                all_rows = _merge(previous["results"], new_rows)
                setups[enc_name or "official"] = setup
                _write(out_dir, all_rows, raw_all, envs, prev_json, bench, setups)
                wandb_logger.log_result(row, split, all_rows)
            setups[enc_name or "official"] = setup
            if wandb_logger.enabled:   # setup costs (reference encoding, probe fits, runner check)
                prefix = "insid3_setup" + (f"/{enc_name}" if enc_name else "")
                for key, value in setup.items():
                    wandb_logger.run.summary[f"{prefix}/{key}"] = value
            del model
            torch.cuda.empty_cache()
        exit_code = 0
    finally:
        if (out_dir / "results.json").is_file():
            wandb_logger.log_files(out_dir)
        wandb_logger.finish(exit_code)
    log(f"Results: {out_dir}")
    print((out_dir / "results_insid3.md").read_text(), flush=True)


def build_model(enc_name, bench, i3):
    """Official INSID3 object: the official build (enc_name None) or one of the study's encoders
    (src/insid3/encoders.py) wrapped as the official code expects (``DenseHub``), as in the calibration.
    Returns the model and the hyperparameters used."""
    if enc_name is None:
        model = fast_mod.build_official_model(model_size=i3.model_size, image_size=int(i3.image_size),
                                              svd_components=int(i3.svd_components), tau=float(i3.tau),
                                              merge_threshold=float(i3.merge_threshold), mask_refiner="crf",
                                              crf_size=int(i3.crf_size))
        return model, {"encoder": "official dinov3_l", "tau": float(i3.tau), "alpha": float(i3.merge_threshold),
                       "svd_components": int(i3.svd_components)}
    from src.insid3 import encoders as E  # noqa: PLC0415
    fast_mod._import_official()                                 # puts INSID3 on sys.path
    from models.insid3 import INSID3  # noqa: PLC0415
    hp = bench.encoder_hparams
    enc = E.build_encoder(str(enc_name))
    size = int(i3.image_size)
    grid = size // enc.spec.stride
    max_rank = min(enc.spec.channels, grid * grid)           # columns of the positional basis (calibration.Grid)
    rank = int(round(float(hp.s_frac) * max_rank))
    model = INSID3(encoder=E.DenseHub(enc), image_size=size, svd_components=rank, tau=float(hp.tau),
                   merge_threshold=float(hp.alpha), mask_refiner="crf", crf_size=int(i3.crf_size),
                   resize_to_orig_size=True, device="cuda")
    for p in model.parameters():
        p.requires_grad = False
    return model.to("cuda").eval(), {"encoder": str(enc_name), "tau": float(hp.tau), "alpha": float(hp.alpha),
                                     "svd_components": rank, "basis_columns": max_rank, "feature_grid": grid,
                                     "channels": enc.spec.channels}


def bench_encoder(model, enc_name, bench, setup, *, dataset, manifest, cells, probe_cells, targets, frames,
                  class_names, excluded, background, out_dir, exp, env, env_tag):
    """Setup (references, probes), check against the runner, then one timed row per pipeline (generator)."""
    i3 = exp.insid3
    fast = fast_mod.FastINSID3(model)
    params_m = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    tag = enc_name or "official"
    runner = Runner(fast=fast, dataset=dataset, dataset_name=str(bench.dataset), manifest=manifest, cells=cells,
                    targets=targets, class_names=class_names, excluded=excluded, background=background,
                    metric_size=None, run_dir=out_dir / "insid3_setup" / tag, fingerprint={"benchmark": "latency"},
                    probe_cfg=OmegaConf.to_container(exp.probe, resolve=True), log=lambda m: log(m))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    runner.encode_references(batch_size=int(bench.encode_batch))
    torch.cuda.synchronize()
    t_encode = time.perf_counter() - t0
    n_refs = len(runner.ref_pos)
    setup.update({"reference_frames": n_refs, "reference_encode_s": t_encode,
                  "reference_encode_ms_per_frame": 1000 * t_encode / max(n_refs, 1)})
    k = int(bench.check_frames)
    if probe_cells or k > 0:   # the runner check (process_target) needs the probes of every cell
        (runner.run_dir / "probes").mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        runner.fit_probes()
        setup["probe_fit_s_all_cells"] = time.perf_counter() - t0
        setup["probe_fits"] = len(runner.probes)
    log(f"[{tag}] setup: {setup}")

    pipelines = {}
    for c in cells:
        if c.n in list(bench.n_list):
            for r in bench.refiners:
                pipelines[(c, f"insid3_{r}")] = Insid3CellPipeline(runner, c, f"insid3_{r}")
    for c in probe_cells:
        pipelines[(c, "probe")] = Insid3CellPipeline(runner, c, "probe")

    if k > 0:   # equivalence with the accuracy code
        identical = check_against_runner(runner, pipelines, targets[:k], frames[:k])
        worst = min(identical.values())
        log(f"[{tag}] check vs Runner.process_target on {k} frames: min identical pixels {worst:.6f}")
        setup["check_frames"] = k
        setup["check_min_identical"] = worst
        bad = {key: v for key, v in identical.items() if v < float(bench.check_min_identical)}
        if bad:
            raise AssertionError(f"pipelines differ from the runner: {bad}")

    for (cell, method), pipe in pipelines.items():
        key = model_key(cell, method, enc_name)
        raw = run_latency(pipe, frames, int(bench.n_warmup), int(bench.n_iters))
        row = {
            "model_key": key, "model": label(cell, method, enc_name), "env": env_tag, "host": env["host"],
            "gpu": env.get("gpu"), "num_classes": len(class_names), "params_M": params_m,
            "native_size": "x".join(map(str, frames[0].shape[:2])),
            "input_size": f"{int(i3.image_size)}x{int(i3.image_size)}", "encoder": tag,
            "protocol": cell.protocol, "n": cell.n, "draw": cell.draw, "method": method,
            "queried_classes": len(pipe.queries), "references": pipe.num_references, "n_iters": int(bench.n_iters),
            **summarize_latencies(raw["total"]), **summarize_stages(raw),
            "peak_memory_mb": raw["peak_memory_mb"],
        }
        split = baseline_split(raw)
        row["pre_median_ms"] = float(np.median(split["pre"]))
        row["forward_median_ms"] = float(np.median(split["forward"]))
        row["post_median_ms"] = float(np.median(split["post"]))
        log(f"{row['model']}: median {row['median_ms']:.1f} ms | p95 {row['p95_ms']:.1f} ms | "
            f"{row['fps_median']:.2f} FPS | " + " / ".join(f"{s} {row[f'{s}_median_ms']:.1f}" for s in STAGES)
            + f" ms | peak {row['peak_memory_mb']:.0f} MB")
        yield row, split, {**split, "stages": {s: raw[s] for s in STAGES},
                           "num_clusters": raw["num_clusters"], "frame": raw["frame"]}
    del runner, pipelines, fast


def _version(pkg: str):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def _wandb_bench(bench, i3):
    """Config logged to W&B; resolution/precision keys are read for the run tags."""
    cfg = OmegaConf.to_container(bench, resolve=True)
    cfg["resolution"] = [int(i3.image_size), int(i3.image_size)]
    return OmegaConf.create(cfg)


def _merge(previous: list[dict], new: list[dict]) -> list[dict]:
    """Previous rows (other phases of the job) in their order, then the new ones; same key replaced."""
    new_keys = {r["model_key"] for r in new}
    return [r for r in previous if r["model_key"] not in new_keys] + list(new)


def _write(out_dir: Path, rows, raw, envs, prev_json: dict, bench, setups: dict) -> None:
    # common table: the baseline writer; its "benchmark" entry keeps the baseline config if present
    base_bench = OmegaConf.create(prev_json["benchmark"]) if prev_json.get("benchmark") else OmegaConf.create({})
    write_outputs(out_dir, rows, raw, envs, base_bench)
    data = json.loads((out_dir / "results.json").read_text())
    data["benchmark_insid3"] = {**OmegaConf.to_container(bench, resolve=True), "setup": setups}
    (out_dir / "results.json").write_text(json.dumps(data, indent=2))

    mine = [r for r in rows if r.get("env") == str(bench.env_tag)]
    with open(out_dir / "results_insid3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INSID3_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(mine)
    md = ["| Model | Classes | Refs | Median (ms) | p95 (ms) | FPS (median) | "
          + " | ".join(f"{s} (ms)" for s in STAGES) + " | Clusters (median) | Peak GPU (MB) |",
          "|---|---:|---:|---:|---:|---:|" + "---:|" * len(STAGES) + "---:|---:|"]
    for r in mine:
        md.append(f"| {r['model']} | {r['queried_classes']} | {r['references']} | {r['median_ms']:.1f} | "
                  f"{r['p95_ms']:.1f} | {r['fps_median']:.2f} | "
                  + " | ".join(f"{r[f'{s}_median_ms']:.1f}" for s in STAGES)
                  + f" | {r.get('clusters_median', float('nan')):.0f} | {r['peak_memory_mb']:.0f} |")
    md += [""]
    for name, setup in setups.items():
        md.append(f"Setup {name} (not per frame): " + ", ".join(
            f"{k} = {v:.3f}" if isinstance(v, float) else f"{k} = {v}" for k, v in setup.items()))
    (out_dir / "results_insid3.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
