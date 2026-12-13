"""Entry point of the INSID3 experiments (design doc sections 8-9; runner: src/insid3/runner.py).

One invocation = one (dataset, split, evaluated set). Rerunning the same command resumes it.
Exit codes: 0 all targets done, 3 (EXIT_INCOMPLETE) stopped before the end (walltime signal).

    python insid3_experiment.py dataset=dsad split=official eval_split=test
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.datasets.split_config import create_split_kwargs  # noqa: E402
from src.datasets.transformation.factory import TransformFactory  # noqa: E402
from src.datasets.validation import get_class_names  # noqa: E402
from src.insid3 import fast as fast_mod  # noqa: E402
from src.insid3.runner import (RUNNER_VERSION, Runner, StopFlag, build_cells, code_hash,  # noqa: E402
                               fingerprint_id, git_commit, sha256_file)

NOT_IN_FINGERPRINT = ("stop_after", "out_root", "manifest_dir", "encode_batch", "wandb")


def benchmark_cfg(dataset: str):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        return compose(config_name="config", overrides=[f"dataset=baseline/{dataset}", f"training=baseline/{dataset}"])


def main() -> int:
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs" / "insid3" / "experiment.yaml"),
                          OmegaConf.from_cli(sys.argv[1:]))
    # encoder study (design doc 11): encoder=<name> replaces the insid3 block with the encoder's config.
    # Without it nothing changes (official DINOv3-L, paper defaults) and the fingerprint is the same as before.
    enc_cfg = None
    if cfg.get("encoder"):
        from src.insid3.encoder_model import load_encoder_config  # noqa: PLC0415
        enc_cfg = load_encoder_config(str(cfg.encoder))
        cfg.insid3 = OmegaConf.create({k: enc_cfg[k] for k in ("image_size", "svd_components", "s_frac", "tau",
                                                               "merge_threshold", "crf_size")})
    torch.manual_seed(int(cfg.seed))
    bcfg = benchmark_cfg(cfg.dataset)
    dataset = instantiate(bcfg.data.dataset)
    class_names = get_class_names(dataset)
    excluded = {class_names.index(n) for n in (bcfg.data.get("excluded_classes") or [])}
    backgrounds = [i for i, n in enumerate(class_names) if "background" in n.lower()]
    if len(backgrounds) != 1:
        raise ValueError(f"expected one background class, got {backgrounds}")

    # split, exactly as the benchmark builds it
    fold = None if cfg.split == "official" else int(str(cfg.split).removeprefix("fold"))
    split_kwargs = create_split_kwargs(bcfg.data.split, int(bcfg.experiment.seed), fold_index=fold)
    train, val, test = dataset.create_split(**split_kwargs)
    evaluated = {"test": test, "val": val}[cfg.eval_split]
    if evaluated is None:
        raise ValueError(f"{cfg.dataset}/{cfg.split} has no {cfg.eval_split} set")
    targets = sorted(int(i) for i in evaluated.indices)

    manifest_path = Path(cfg.manifest_dir) / f"{cfg.dataset}_{cfg.split}.json"
    manifest = json.loads(manifest_path.read_text())
    if json.loads(json.dumps(manifest["split_kwargs"], default=str)) != json.loads(json.dumps(split_kwargs, default=str)):
        raise RuntimeError(f"{manifest_path} was drawn with other split arguments")

    # metric grid of the benchmark
    tf = TransformFactory(bcfg)
    if tf.valid_region() is not None:
        raise NotImplementedError("padded preprocessing: crop to the valid region first")
    metric_size = None if tf.native_resolution() else tuple(int(v) for v in bcfg.preprocessing.image.size)

    cells = build_cells(manifest, list(cfg.protocols), int(cfg.draws), list(cfg.n_list))
    insid3_root = fast_mod.INSID3_ROOT
    fp_cfg = {k: v for k, v in OmegaConf.to_container(cfg, resolve=True).items() if k not in NOT_IN_FINGERPRINT}
    fingerprint = {
        "runner_version": RUNNER_VERSION, "config": fp_cfg, "manifest_sha256": sha256_file(manifest_path),
        "insid3_commit": git_commit(insid3_root), "code": code_hash(insid3_root),
        "split_kwargs": json.loads(json.dumps(split_kwargs, default=str)),
        "metric_size": metric_size, "excluded_classes": sorted(excluded),
        "torch": torch.__version__,
        # the official INSID3 output changes with the GPU model (bf16/TF32 kernels; check_fast_equivalence on A40
        # vs L40S, 2026-12-07): a run never mixes GPU models, a resume on another model gets a new directory
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    if enc_cfg is not None:
        from src.insid3 import encoders as E  # noqa: PLC0415
        from src.insid3.encoder_model import CODE_FILES as ENC_CODE  # noqa: PLC0415
        spec = E.ENCODERS[str(cfg.encoder)]
        fingerprint["encoder"] = {"spec": spec.describe(), "weights_bytes": spec.weights.stat().st_size,
                                  "config": OmegaConf.to_container(enc_cfg, resolve=True),
                                  "code": {f: sha256_file(ROOT / f) for f in ENC_CODE}}
    fp = fingerprint_id(fingerprint)
    name = (f"{cfg.dataset}_{cfg.split}_{cfg.eval_split}" + (f"_{cfg.encoder}" if cfg.get("encoder") else "")
            + (f"_{cfg.tag}" if cfg.tag else ""))
    run_dir = Path(cfg.out_root) / name / fp
    print(f"[insid3] run dir {run_dir}", flush=True)
    print(f"[insid3] repo commit {git_commit(ROOT)}, INSID3 commit {fingerprint['insid3_commit']}", flush=True)

    if cfg.limit_targets is not None:
        from src.insid3.references import frame_identity  # noqa: PLC0415
        targets = sorted(targets, key=lambda i: frame_identity(cfg.dataset, dataset.samples[i])[0])
        targets = targets[:int(cfg.limit_targets)]

    i3 = cfg.insid3
    if enc_cfg is None:
        model = fast_mod.build_official_model(model_size=i3.model_size, image_size=int(i3.image_size),
                                              svd_components=int(i3.svd_components), tau=float(i3.tau),
                                              merge_threshold=float(i3.merge_threshold), mask_refiner="crf",
                                              crf_size=int(i3.crf_size))
    else:
        from src.insid3.encoder_model import build_encoder_model  # noqa: PLC0415
        model = build_encoder_model(str(cfg.encoder), image_size=int(i3.image_size),
                                    svd_components=int(i3.svd_components), tau=float(i3.tau),
                                    merge_threshold=float(i3.merge_threshold), crf_size=int(i3.crf_size))
        print(f"[insid3] encoder {cfg.encoder}: tau {i3.tau}, alpha {i3.merge_threshold}, "
              f"s {i3.svd_components} ({i3.s_frac:.3f} of the basis)", flush=True)
    fast = fast_mod.FastINSID3(model)
    logger = start_wandb(cfg, bcfg, name, fp, run_dir, fingerprint, len(targets))
    runner = Runner(fast=fast, dataset=dataset, dataset_name=cfg.dataset, manifest=manifest, cells=cells,
                    targets=targets, class_names=class_names, excluded=excluded, background=backgrounds[0],
                    metric_size=metric_size, run_dir=run_dir, fingerprint=fingerprint,
                    probe_cfg=OmegaConf.to_container(cfg.probe, resolve=True),
                    log=lambda m: print(m, flush=True), on_target=progress_callback(logger))
    stop = StopFlag(stop_after=cfg.stop_after)
    runner.prepare_run_dir()
    t0 = time.perf_counter()
    runner.encode_references(batch_size=int(cfg.encode_batch))
    t_encode = time.perf_counter() - t0
    print(f"[insid3] references encoded in {t_encode:.0f}s, "
          f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    t0 = time.perf_counter()
    runner.fit_probes()
    t_probes = time.perf_counter() - t0
    if logger is not None:
        probes = json.loads((run_dir / "probes_summary.json").read_text())
        logger.log({"setup/reference_frames": len(runner.ref_pos), "setup/encode_s": t_encode,
                    "setup/probe_fit_s": t_probes, "setup/probe_fits": probes["fits"],
                    "setup/probes_not_converged": len(probes["not_converged"]),
                    "setup/probe_max_iterations": probes["iterations_max"]}, commit=True)
    code = runner.run(stop)
    print(f"[insid3] exit {code}", flush=True)
    if logger is not None:
        import wandb  # noqa: PLC0415
        wandb.run.summary.update({"exit_code": code, "status": {0: "done", 3: "incomplete", 4: "no_progress"}.get(code),
                                  "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30})
        logger.finish()
    return code


def encoder_tags(encoder, dataset: str) -> list[str]:
    """W&B tags of the encoder study: the encoder, and ``optimistic`` where its pretraining saw the dataset."""
    if not encoder:
        return []
    from src.insid3.encoder_model import load_encoder_config  # noqa: PLC0415
    optimistic = dataset in list(load_encoder_config(str(encoder)).optimistic_on)
    return ["encoder_study", f"encoder_{encoder}"] + (["optimistic"] if optimistic else [])


def start_wandb(cfg, bcfg, name, fp, run_dir, fingerprint, n_targets):
    """Monitoring run of this runner job. Deterministic id: a resumed job continues the same run."""
    if not cfg.wandb.enabled:
        return None
    from src.utils.wandb_logging import WandbLogger  # noqa: PLC0415
    wcfg = bcfg.logging.wandb
    run_id = re.sub(r"[^A-Za-z0-9_-]", "-", f"insid3-run-{name}-{fp}")
    logger = WandbLogger(
        enabled=True, project=wcfg.project, entity=wcfg.entity, name=f"insid3-run-{name}", mode=cfg.wandb.mode,
        run_id=run_id, resume="allow", job_type="insid3_inference", group=f"insid3-{cfg.dataset}",
        tags=["insid3", "insid3_inference", cfg.dataset, str(cfg.split), str(cfg.eval_split)]
        + encoder_tags(cfg.get("encoder"), cfg.dataset),
        config={"dataset": cfg.dataset, "fold": cfg.split, "eval_split": cfg.eval_split, "run_dir": str(run_dir),
                "fingerprint_id": fp, "targets": n_targets, "fingerprint": fingerprint})
    if not logger.is_active:
        return None
    import wandb  # noqa: PLC0415
    wandb.define_metric("progress/targets_done")
    for key in ("progress/*", "time/*"):
        wandb.define_metric(key, step_metric="progress/targets_done")
    return logger


def progress_callback(logger):
    if logger is None:
        return None

    def on_target(done: int, total: int, seconds: float) -> None:
        logger.log({"progress/targets_done": done, "progress/fraction": done / total,
                    "time/target_s": seconds}, commit=True)
    return on_target


if __name__ == "__main__":
    sys.exit(main())
