import subprocess
import sys

import pytest

from harness.config import load_settings
from harness.scaffold import harness_checkout, init_project, package_name
from harness.testing import FakeServer, isolated, reply
from harness.toolkit import build_registry
from harness.workflow import run_workflow


def test_package_name():
    from pathlib import Path

    assert package_name(Path("weekly-finance")) == "weekly_finance"
    assert package_name(Path("2026 Taxes")) == "project_2026_taxes"


def test_init_creates_a_working_project(tmp_path):
    project = tmp_path / "demo-scaffold"
    written = init_project(project)
    rels = {p.relative_to(project).as_posix() for p in written}
    assert {"harness.yaml", "requirements.txt", "src/demo_scaffold/workflows.py"} <= rels

    # extends the harness's base config: roles come from there
    assert harness_checkout() is not None
    settings = load_settings(project / "harness.yaml")
    assert {"main", "batch", "fast"} <= set(settings.roles)
    assert settings.workflows == {"hello": "demo_scaffold.workflows:hello"}
    assert "-e " in (project / "requirements.txt").read_text()

    # the project's toolkit and workflow load and run offline
    assert "word_count" in build_registry(settings).names()
    server = FakeServer([reply('{"greeting": "Hi!", "fun_fact": "Bees dance."}')])
    result = run_workflow(
        isolated(settings, tmp_path / "run"), "hello", dry_run=True, transport=server.transport
    )
    assert result.output == "Hi!\n\nFun fact: Bees dance."


def test_generated_project_tests_pass(tmp_path):
    project = tmp_path / "gen-tests"
    init_project(project)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=project, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_init_refuses_non_empty_folder(tmp_path):
    (tmp_path / "existing").mkdir()
    (tmp_path / "existing" / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        init_project(tmp_path / "existing")
