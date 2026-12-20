"""File and process bookkeeping shared by the resumable INSID3 jobs (runner, calibration, COCO-20i evaluation)."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

EXIT_INCOMPLETE = 3      # stopped before the end, after completing at least one new unit of work
EXIT_NO_PROGRESS = 4     # stopped before completing any new unit: do not resubmit blindly


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit(path: Path) -> str:
    """HEAD commit of a repository or worktree, read from the .git files.

    The compute nodes have no ``git`` binary, so ``git rev-parse`` is only a fallback.
    """
    try:
        git = Path(path) / ".git"
        if git.is_file():                                   # worktree: "gitdir: <dir>"
            git = Path(git.read_text().split("gitdir:", 1)[1].strip())
        common = git
        if (git / "commondir").exists():                    # worktree refs live in the main .git
            common = (git / (git / "commondir").read_text().strip()).resolve()
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head                                     # detached HEAD
        ref = head.split(":", 1)[1].strip()
        for base in (git, common):
            if (base / ref).exists():
                return (base / ref).read_text().strip()
        packed = common / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0]
    except Exception:  # noqa: BLE001
        pass
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def jsonable(obj: Any) -> Any:
    """``obj`` as it comes back from a JSON file (tuples -> lists, other types -> str)."""
    return json.loads(json.dumps(obj, default=str))


def fingerprint_id(fingerprint: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _temporary(path: Path) -> Path:
    return path.with_name(path.name + f".tmp{os.getpid()}")


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    tmp = _temporary(path)
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_save_torch(path: Path, obj: Any) -> None:
    import torch  # noqa: PLC0415
    tmp = _temporary(path)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = _temporary(path)
    tmp.write_text(text)
    os.replace(tmp, path)


class StopFlag:
    """Set by SIGUSR1 (Slurm ``--signal``), or after ``stop_after`` units of work (tests)."""

    def __init__(self, stop_after: int | None = None) -> None:
        self.requested = False
        self.stop_after = stop_after
        signal.signal(signal.SIGUSR1, self._handler)

    def _handler(self, signum, frame) -> None:  # noqa: ARG002
        print("[runner] SIGUSR1: stopping after the current target", flush=True)
        self.requested = True

    def should_stop(self, done_this_run: int) -> bool:
        return self.requested or (self.stop_after is not None and done_this_run >= self.stop_after)
