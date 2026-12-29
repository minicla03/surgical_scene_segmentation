"""FoRIS on the test frames of one video, with the references of the INSID3 runs (docs/foris/design.md).

    python foris_experiment.py split=fold0 group=video18

Rerunning the same command resumes it. Exit codes as insid3_experiment.py (0 done, 3 stopped, 4 no progress).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from src.foris import model as foris_model
from src.foris.fast import FastFoRIS
from src.foris.manifests import cells_of
from src.foris.runner import ForisRunner
from src.insid3 import paths
from src.insid3.bookkeeping import StopFlag, git_commit, jsonable, sha256_file
from src.insid3.context import BenchmarkContext, load_manifest
from src.insid3.run_identity import RunDirectory, environment

CODE = ("src/foris/model.py", "src/foris/fast.py", "src/foris/runner.py", "src/foris/manifests.py",
        "src/insid3/compose.py", "src/insid3/masks.py", "src/insid3/protocols.py", "src/insid3/runner.py")
NOT_IN_FINGERPRINT = ("stop_after", "out_root", "manifest_dir", "encode_batch")


def load_config(cli: list[str]):
    """``configs/foris/experiment.yaml`` with the ``key=value`` overrides."""
    cfg = OmegaConf.merge(OmegaConf.load(paths.REPO_ROOT / "configs/foris/experiment.yaml"), OmegaConf.from_cli(cli))
    for a in cli:                                  # the DSAD surgeries are called 02, 07...: YAML reads them as numbers
        if a.startswith("group="):
            cfg.group = a.split("=", 1)[1]
    return cfg


def fingerprint(cfg: dict, context: BenchmarkContext, manifest_path: Path) -> dict:
    return {"method": "foris", "config": {k: v for k, v in cfg.items() if k not in NOT_IN_FINGERPRINT},
            "manifest_sha256": sha256_file(manifest_path), "foris_commit": git_commit(paths.FORIS_ROOT),
            "code": {**{f: sha256_file(paths.REPO_ROOT / f) for f in CODE},
                     **{f"FoRIS/{f}": sha256_file(paths.FORIS_ROOT / f) for f in foris_model.CODE_FILES}},
            "split_kwargs": jsonable(context.split_kwargs), "metric_size": context.metric_size,
            "excluded_classes": sorted(context.excluded), **environment()}


def main() -> int:
    cfg = load_config(sys.argv[1:])
    resolved = OmegaConf.to_container(cfg, resolve=True)
    torch.manual_seed(int(cfg.seed))
    context = BenchmarkContext.load(cfg.dataset, cfg.split)
    manifest_path, manifest = load_manifest(Path(cfg.manifest_dir) / cfg.group, cfg.dataset, cfg.split,
                                            split_kwargs=context.split_kwargs)
    if manifest["target_group"] != cfg.group:
        raise ValueError(f"{manifest_path} is for {manifest['target_group']}")
    targets = [i for i in context.by_frame_id(context.evaluated_indices(cfg.eval_split))
               if context.group(context.frame_id(i)) == cfg.group]
    if not targets:
        raise ValueError(f"{cfg.group} is not in the {cfg.eval_split} set of {cfg.split}")
    targets = targets[:cfg.limit_targets]
    name = "_".join(str(p) for p in (cfg.dataset, cfg.split, cfg.eval_split, cfg.group, cfg.tag) if p)
    run = RunDirectory.under(Path(cfg.out_root), name, fingerprint(resolved, context, manifest_path))
    print(f"[foris] run dir {run.path}, {len(targets)} targets", flush=True)
    if run.done:
        print("[foris] already done", flush=True)
        return 0
    fast = FastFoRIS(foris_model.build_model())
    runner = ForisRunner(fast=fast, context=context, manifest=manifest, cells=cells_of(manifest), targets=targets,
                         run=run, probe_cfg={}, log=lambda m: print(m, flush=True))
    stop = StopFlag(stop_after=cfg.stop_after)
    runner.prepare_run_dir()
    t0 = time.perf_counter()
    runner.encode_references(batch_size=int(cfg.encode_batch))
    print(f"[foris] references encoded in {time.perf_counter() - t0:.0f}s", flush=True)
    code = runner.run(stop)
    print(f"[foris] exit {code}, clusterings {dict(fast.memo.count)}, largest rounding {fast.memo.largest_rounding:.1e}, "
          f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
