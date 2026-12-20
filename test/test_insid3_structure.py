"""Guards of the INSID3 code structure: every decision has one owner (docs/insid3/README.md)."""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINTS = [ROOT / f for f in ("insid3_experiment.py", "insid3_calibrate.py", "insid3_coco_eval.py", "benchmark_insid3.py")]
LIBRARY = sorted((ROOT / "src" / "insid3").glob("*.py")) + [ROOT / "src" / "benchmark" / "insid3_latency.py"]
SCRIPTS = sorted((ROOT / "scripts" / "insid3").rglob("*.py"))
SHELL = sorted((ROOT / "scripts" / "insid3").rglob("*.sh"))
PYTHON = LIBRARY + SCRIPTS + ENTRY_POINTS
MACHINE = re.compile(r"/work/tesi_cmininno|/homes/cmininno")


def _id(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _calls(path: Path) -> set[str]:
    """Names of the functions called in a file."""
    nodes = [n.func for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Call)]
    return {n.id if isinstance(n, ast.Name) else n.attr for n in nodes if isinstance(n, (ast.Name, ast.Attribute))}


def _strings(path: Path) -> list[str]:
    """String constants, docstrings excluded."""
    tree = ast.parse(path.read_text())
    bodies = [n.body for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))]
    docs = {id(b[0].value) for b in bodies if b and isinstance(b[0], ast.Expr)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


@pytest.mark.parametrize("call, owner", [
    ("initialize_config_dir", "context.py"), ("create_split", "context.py"), ("_load_raw_sample", "context.py"),
    ("build_insid3", "model_factory.py"), ("INSID3", "model_factory.py"), ("build_encoder", "model_factory.py"),
    ("agglomerative_clustering", "model_factory.py")])
def test_only_the_owner_calls(call, owner):
    others = [_id(p) for p in PYTHON if call in _calls(p) and p.name != owner]
    checks = ["scripts/insid3/checks/check_encoders.py", "scripts/insid3/checks/check_positional_basis.py"]
    allowed = checks if call == "build_encoder" else []          # they check the encoders alone, without INSID3
    assert [p for p in others if p not in allowed] == []


@pytest.mark.parametrize("path", PYTHON, ids=_id)
def test_no_machine_path_outside_paths(path):
    if path.name != "paths.py":
        assert [s for s in _strings(path) if MACHINE.search(s)] == []


@pytest.mark.parametrize("path", SHELL, ids=_id)
def test_job_scripts_take_everything_from_env(path):
    text = path.read_text()
    if path.name == "env.sh":
        return
    assert "slurm/env.sh" in text or path.parent.name == "slurm" and "/env.sh" in text
    code = [line for line in text.splitlines() if not line.startswith("#")]
    assert [line for line in code if MACHINE.search(line)] == []
    assert [line for line in text.splitlines() if line.startswith("#SBATCH") and "$" in line.split(" #")[0]] == []   # not expanded by Slurm
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0


@pytest.mark.parametrize("path", PYTHON, ids=_id)
def test_cells_are_parsed_only_by_the_protocols(path):
    if path.name != "protocols.py":
        assert not re.search(r"cell\.(str\.)?(split|extract|startswith)\(|\(\?P<draw>|[\"']\w+/d\{?\w+\}?/n\{?\w+\}?[\"']",
                             path.read_text())


@pytest.mark.parametrize("path", PYTHON, ids=_id)
def test_nobody_imports_an_entry_point(path):
    names = {p.stem for p in ENTRY_POINTS}
    tree = ast.walk(ast.parse(path.read_text()))
    imported = {a.name for n in tree if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.ImportFrom)}
    assert not names & imported


def test_shell_and_python_agree_on_the_work_directory():
    text = (ROOT / "scripts/insid3/slurm/env.sh").read_text()
    from_shell = re.search(r"INSID3_WORK:-([^}]+)}", text).group(1)
    assert f'"INSID3_WORK", "{from_shell}"' in (ROOT / "src/insid3/paths.py").read_text()


def test_a_new_dataset_is_one_entry_of_the_configuration(tmp_path, monkeypatch):
    """Reports take datasets only from configs/insid3/datasets.yaml."""
    from src.insid3 import params, results
    text = (params.CONFIG_DIR / "datasets.yaml").read_text()
    (tmp_path / "datasets.yaml").write_text(text + "new_set:\n  title: New\n  splits: [official]\n  baselines: {}\n"
                                            "  baseline_units: {n: 1, name: seeds}\n")
    monkeypatch.setattr(params, "CONFIG_DIR", tmp_path)
    assert results.study_datasets()["new_set"].title == "New"
    for path in SCRIPTS:
        if path.parent.name == "reports":
            assert "cholec_seg8k" not in "".join(_strings(path)), path


def test_a_new_encoder_is_one_family_and_one_spec(monkeypatch):
    """Registry -> model with the official basis and the CRF parameters, and a row in the encoder tables."""
    import importlib.util

    from src.insid3 import encoders as E
    spec = importlib.util.spec_from_file_location("all_n_tables", ROOT / "scripts/insid3/reports/all_n_tables.py")
    tables = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tables)
    before = list(tables.encoder_labels())
    new = E.EncoderSpec("toy_s", "toy", "s", 16, 8, Path("none"), "Toy-S")
    monkeypatch.setitem(E.ENCODERS, "toy_s", new)
    assert list(tables.encoder_labels()) == before + ["toy_s"] and tables.encoder_labels()["toy_s"] == "Toy-S"
