"""Entry point of the INSID3 experiments (design doc sections 8-9; runner: src/insid3/runner.py).

One invocation = one (dataset, split, evaluated set). Rerunning the same command resumes it.
Exit codes: 0 all targets done, 3 (EXIT_INCOMPLETE) stopped before the end (walltime signal).

    python insid3_experiment.py dataset=dsad split=official eval_split=test
"""
from __future__ import annotations

import json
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

NOT_IN_FINGERPRINT = ("stop_after", "out_root", "manifest_dir", "encode_batch")


def benchmark_cfg(dataset: str):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        return compose(config_name="config", overrides=[f"dataset=baseline/{dataset}", f"training=baseline/{dataset}"])


def main() -> int:
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs" / "insid3" / "experiment.yaml"),
                          OmegaConf.from_cli(sys.argv[1:]))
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
    }
    fp = fingerprint_id(fingerprint)
    name = f"{cfg.dataset}_{cfg.split}_{cfg.eval_split}" + (f"_{cfg.tag}" if cfg.tag else "")
    run_dir = Path(cfg.out_root) / name / fp
    print(f"[insid3] run dir {run_dir}", flush=True)
    print(f"[insid3] repo commit {git_commit(ROOT)}, INSID3 commit {fingerprint['insid3_commit']}", flush=True)

    if cfg.limit_targets is not None:
        from src.insid3.references import frame_identity  # noqa: PLC0415
        targets = sorted(targets, key=lambda i: frame_identity(cfg.dataset, dataset.samples[i])[0])
        targets = targets[:int(cfg.limit_targets)]

    i3 = cfg.insid3
    model = fast_mod.build_official_model(model_size=i3.model_size, image_size=int(i3.image_size),
                                          svd_components=int(i3.svd_components), tau=float(i3.tau),
                                          merge_threshold=float(i3.merge_threshold), mask_refiner="crf",
                                          crf_size=int(i3.crf_size))
    fast = fast_mod.FastINSID3(model)
    runner = Runner(fast=fast, dataset=dataset, dataset_name=cfg.dataset, manifest=manifest, cells=cells,
                    targets=targets, class_names=class_names, excluded=excluded, background=backgrounds[0],
                    metric_size=metric_size, run_dir=run_dir, fingerprint=fingerprint,
                    probe_cfg=OmegaConf.to_container(cfg.probe, resolve=True),
                    log=lambda m: print(m, flush=True))
    stop = StopFlag(stop_after=cfg.stop_after)
    runner.prepare_run_dir()
    t0 = time.perf_counter()
    runner.encode_references(batch_size=int(cfg.encode_batch))
    print(f"[insid3] references encoded in {time.perf_counter() - t0:.0f}s, "
          f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    runner.fit_probes()
    code = runner.run(stop)
    print(f"[insid3] exit {code}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
