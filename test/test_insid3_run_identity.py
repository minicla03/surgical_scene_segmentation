"""Run names, fingerprints, run directories: one owner, same identifiers as before the refactor."""
from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from src.insid3 import paths
from src.insid3.bookkeeping import atomic_save_npz, fingerprint_id, git_commit
from src.insid3.run_identity import REPO_ROOT, RunDirectory, run_name, sanitize_id


def test_atomic_save_leaves_no_temporary_file(tmp_path):
    p = tmp_path / "x.npz"
    atomic_save_npz(p, a=np.arange(3))
    assert np.load(p)["a"].tolist() == [0, 1, 2] and not list(tmp_path.glob("*.tmp*"))


def test_fingerprint_id_value_of_the_old_code():
    # computed with src/insid3/runner.py at 32925ec
    assert fingerprint_id({"b": [1, 2.5, None], "a": {"x": "y"}}) == "de1d1916aa08c248"


@pytest.mark.skipif(shutil.which("git") is None, reason="no git on the compute nodes")
def test_git_commit_reads_a_worktree():
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    assert git_commit(REPO_ROOT) == head


def test_run_name():
    cfg = {"dataset": "dsad", "split": "official", "eval_split": "test"}
    assert run_name(cfg) == "dsad_official_test"
    assert run_name({**cfg, "encoder": "dinov3_b", "tag": "x"}) == "dsad_official_test_dinov3_b_x"
    assert run_name({**cfg, "encoder": None, "tag": ""}) == "dsad_official_test"


@pytest.mark.skipif(not paths.RUNS.exists(), reason="campaign runs not on this machine")
def test_run_name_reproduces_every_existing_directory():
    files = sorted(paths.RUNS.glob("*/*/fingerprint.json"))
    assert files
    for f in files:
        assert run_name(json.loads(f.read_text())["config"]) == f.parents[1].name


def test_sanitize_id():
    assert sanitize_id("insid3-test-dsad_official_test_l2_1e-3-per_class/d0+n5.x") == \
        "insid3-test-dsad_official_test_l2_1e-3-per_class-d0-n5-x"


def test_run_directory_refuses_another_configuration(tmp_path):
    RunDirectory(tmp_path / "r", {"a": 1}).prepare("targets")
    RunDirectory(tmp_path / "r", {"a": 1}).prepare("targets")          # same configuration: resumes
    assert (tmp_path / "r" / "targets").is_dir()
    with pytest.raises(RuntimeError, match="another configuration"):
        RunDirectory(tmp_path / "r", {"a": 2}).prepare("targets")


def test_run_directory_refuses_files_of_another_run(tmp_path):
    run = RunDirectory(tmp_path, {"a": 1})
    run.prepare()
    atomic_save_npz(tmp_path / "mine.npz", fingerprint_id=np.array(run.fp_id))
    atomic_save_npz(tmp_path / "other.npz", fingerprint_id=np.array("other"))
    assert run.has(tmp_path / "mine.npz") and not run.has(tmp_path / "missing.npz")
    with pytest.raises(RuntimeError, match="another configuration"):
        run.has(tmp_path / "other.npz")


def test_done_marker(tmp_path):
    run = RunDirectory(tmp_path, {"a": 1})
    run.prepare()
    assert not run.done
    run.mark_done(targets=3)
    assert run.done and json.loads((tmp_path / "DONE").read_text()) == {"targets": 3, "fingerprint_id": run.fp_id}
