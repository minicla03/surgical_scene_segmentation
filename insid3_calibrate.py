"""Calibration of the INSID3 hyperparameters for one encoder on COCO-20i (design doc 10.2).

One invocation = one encoder; rerunning the same command resumes it (chunks already written are
skipped). Exit codes as the runner: 0 done, 3 stopped (SIGUSR1) after progress, 4 stopped without.

    python insid3_calibrate.py encoder=dinov3_l
    python insid3_calibrate.py encoder=dinov3_l limit=40 check_official=20 tag=pilot   # pilot
    python insid3_calibrate.py encoder=dinov3_l select_only=true                          # selection
    python insid3_calibrate.py encoder=dinov3_l grid=v1                                   # first grid (2026-12-08)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.insid3 import calibration as C  # noqa: E402
from src.insid3 import encoders as E  # noqa: E402
from src.insid3.fast import INSID3_ROOT, FastINSID3  # noqa: E402
from src.insid3.runner import (EXIT_INCOMPLETE, EXIT_NO_PROGRESS, StopFlag, atomic_save_npz,  # noqa: E402
                               atomic_write_text, code_hash, fingerprint_id, git_commit)

CALIBRATION_VERSION = 1
DEFAULTS = {
    "encoder": "dinov3_l",
    "out_root": "/work/tesi_cmininno/insid3/calibration",
    "k": 3, "per_fold": 1000, "seed": 0,          # episodes (shared by every encoder)
    "image_size": 1024,
    "chunk": 50,                                  # episodes per output file
    "limit": None,                                # first K episodes only (pilot)
    "check_official": 0,                          # compare the paper cell with predict_mask on the first K
    "stop_after": None,                           # chunks, tests only
    "tag": "",
    "select_only": False,
    "grid": "ext",                                # C.GRIDS; the grid itself is in the fingerprint
}
NOT_IN_FINGERPRINT = ("out_root", "chunk", "stop_after", "check_official", "select_only", "grid")
CODE_FILES = ("src/insid3/calibration.py", "src/insid3/encoders.py", "src/insid3/fast.py")


def episodes_file(cfg) -> Path:
    path = Path(cfg.out_root) / f"episodes_k{cfg.k}_n{cfg.per_fold}_seed{cfg.seed}.json"
    eps = C.sample_episodes(C.trn_classwise(), k=int(cfg.k), per_fold=int(cfg.per_fold), seed=int(cfg.seed))
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(eps)):
            raise RuntimeError(f"{path} differs from the episodes drawn now")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(eps))
    return path


def load_image_and_mask(name: str, class_id: int):
    img = Image.open(C.COCO_ROOT / name).convert("RGB")
    return img, C.read_class_mask(name, class_id)


def check_official(fast, full_basis, grid, episodes, n: int) -> dict:
    """Paper cell of the grid against the official ``predict_mask`` (same tau, s, alpha)."""
    model = fast.model
    ti, si, ai = C.paper_cell(grid)
    rank = grid.ranks(full_basis.shape[1])[si]
    same, diffs = 0, []
    for ep in episodes[:n]:
        ref_img, ref_mask = load_image_and_mask(ep["reference"], ep["class_id"])
        tgt_img, tgt_mask = load_image_and_mask(ep["target"], ep["class_id"])
        res = C.run_episode(fast, full_basis, grid, ref_img, ref_mask, tgt_img, tgt_mask)
        model.tau, model.merge_threshold = grid.taus[ti], grid.alphas[ai]
        model.positional_basis = full_basis[:, :rank].contiguous()
        ref, _ = fast.load_image(ref_img)
        tgt, _ = fast.load_image(tgt_img)
        pred = model.predict_mask(ref, fast.load_mask(torch.from_numpy(ref_mask)), tgt)
        gt = torch.nn.functional.interpolate(torch.from_numpy(tgt_mask)[None, None].float().to(model.device),
                                             size=pred.shape, mode="nearest")[0, 0] > 0.5
        i = int((pred & gt).sum())
        u = int(pred.sum()) + int(gt.sum()) - i
        ok = (i, u) == (int(res.inter[ti, si, ai]), int(res.union[ti, si, ai]))
        same += ok
        if not ok:
            diffs.append({"episode": ep["id"], "official": [i, u],
                          "grid": [int(res.inter[ti, si, ai]), int(res.union[ti, si, ai])]})
    return {"episodes": n, "identical": same, "differences": diffs}


def gather(run_dir: Path, n_episodes: int, chunk: int):
    inter, union = [], []
    for start in range(0, n_episodes, chunk):
        with np.load(run_dir / "chunks" / f"chunk_{start:05d}.npz") as d:
            inter.append(d["inter"])
            union.append(d["union"])
    return np.concatenate(inter), np.concatenate(union)


def main() -> int:
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULTS), OmegaConf.from_cli(sys.argv[1:]))
    spec = E.ENCODERS[cfg.encoder]
    grid = C.GRIDS[cfg.grid]
    ep_path = episodes_file(cfg)
    eps_all = json.loads(ep_path.read_text())
    episodes = eps_all["episodes"][: cfg.limit] if cfg.limit else eps_all["episodes"]

    fp_cfg = {k: v for k, v in OmegaConf.to_container(cfg, resolve=True).items() if k not in NOT_IN_FINGERPRINT}
    fingerprint = {
        "calibration_version": CALIBRATION_VERSION, "config": fp_cfg, "grid": grid.describe(),
        "encoder": spec.describe(), "positional_basis": E.basis_mode(spec), "weights_bytes": spec.weights.stat().st_size,
        "episodes_file": ep_path.name, "code": code_hash_files(), "insid3_code": code_hash(INSID3_ROOT),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    fp = fingerprint_id(fingerprint)
    name = cfg.encoder + (f"_{cfg.tag}" if cfg.tag else "")
    run_dir = Path(cfg.out_root) / name / fp
    (run_dir / "chunks").mkdir(parents=True, exist_ok=True)
    fp_path = run_dir / "fingerprint.json"
    if fp_path.exists() and json.loads(fp_path.read_text()) != json.loads(json.dumps(fingerprint, default=str)):
        raise RuntimeError(f"{fp_path} holds another configuration")
    atomic_write_text(fp_path, json.dumps(fingerprint, indent=1, default=str))
    print(f"[calib] {cfg.encoder}: run dir {run_dir}", flush=True)
    print(f"[calib] repo commit {git_commit(ROOT)}; {len(episodes)} episodes; grid {grid.shape()}", flush=True)

    chunk = int(cfg.chunk)
    starts = list(range(0, len(episodes), chunk))
    if not cfg.select_only:
        model = C.build_model(cfg.encoder, image_size=int(cfg.image_size))
        full_basis = model.positional_basis.clone()
        patches = (int(cfg.image_size) // spec.stride) ** 2
        if full_basis.shape != (spec.channels, min(spec.channels, patches)):
            raise RuntimeError(f"positional basis {tuple(full_basis.shape)}: expected all its columns")
        fast = FastINSID3(model)
        if int(cfg.check_official):
            res = check_official(fast, full_basis, grid, episodes, int(cfg.check_official))
            atomic_write_text(run_dir / "check_official.json", json.dumps(res, indent=1))
            print(f"[calib] official check: {res['identical']}/{res['episodes']} identical", flush=True)
        stop = StopFlag(stop_after=cfg.stop_after)
        done_now = 0
        for start in starts:
            path = run_dir / "chunks" / f"chunk_{start:05d}.npz"
            if path.exists():
                continue
            if stop.should_stop(done_now):
                print(f"[calib] stopping after {done_now} chunks", flush=True)
                return EXIT_INCOMPLETE if done_now else EXIT_NO_PROGRESS
            t0 = time.perf_counter()
            rows = []
            for ep in episodes[start:start + chunk]:
                ref_img, ref_mask = load_image_and_mask(ep["reference"], ep["class_id"])
                tgt_img, tgt_mask = load_image_and_mask(ep["target"], ep["class_id"])
                rows.append(C.run_episode(fast, full_basis, grid, ref_img, ref_mask, tgt_img, tgt_mask))
            atomic_save_npz(path, inter=np.stack([r.inter for r in rows]), union=np.stack([r.union for r in rows]),
                            num_clusters=np.stack([r.num_clusters for r in rows]),
                            candidates=np.stack([r.candidates for r in rows]),
                            forward_fallback=np.stack([r.forward_fallback for r in rows]),
                            episode_ids=np.array([ep["id"] for ep in episodes[start:start + chunk]]),
                            fingerprint_id=np.array(fp))
            done_now += 1
            dt = time.perf_counter() - t0
            print(f"[calib] chunk {start}: {len(rows)} episodes in {dt:.0f}s ({dt / len(rows):.1f}s each)", flush=True)

    missing = [s for s in starts if not (run_dir / "chunks" / f"chunk_{s:05d}.npz").exists()]
    if missing:
        print(f"[calib] {len(missing)} chunks missing: no selection", flush=True)
        return EXIT_INCOMPLETE
    inter, union = gather(run_dir, len(episodes), chunk)
    class_ids = np.array([ep["class_id"] for ep in episodes])
    sel = C.select(inter, union, class_ids, eps_all["folds"], grid)
    ti, si, ai = C.paper_cell(grid)
    sel["paper_defaults"] = {"tau": 0.6, "s_frac": 500 / 1024, "alpha": 0.2,
                             "miou": sel["miou_grid"][ti][si][ai]}
    sel["ranks"] = list(grid.ranks(min(spec.channels, (int(cfg.image_size) // spec.stride) ** 2)))
    sel["grid"] = grid.describe()
    C.save_json(run_dir / "selection.json", sel)
    atomic_write_text(run_dir / "DONE", json.dumps({"episodes": len(episodes), "fingerprint_id": fp}))
    b = sel["best"]
    print(f"[calib] best tau={b['tau']} s={b['s_frac']:.3f}C alpha={b['alpha']} mIoU={b['miou']:.2f} "
          f"(paper defaults {sel['paper_defaults']['miou']:.2f}); CV estimate {sel['cv_miou']:.2f}", flush=True)
    return 0


def code_hash_files() -> dict[str, str]:
    from src.insid3.runner import sha256_file  # noqa: PLC0415
    return {f: sha256_file(ROOT / f) for f in CODE_FILES}


if __name__ == "__main__":
    sys.exit(main())
