"""The shipped harness.yaml and agent specs must load and reference real things."""

from pathlib import Path

from harness.config import load_settings
from harness.spec import load_agents
from harness.toolkit import build_registry

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_config_and_agents_are_consistent():
    settings = load_settings(ROOT / "harness.yaml")
    assert {"main", "batch", "fast"} <= set(settings.roles)
    registry = build_registry()
    agents = load_agents(settings.agents_dir)
    assert agents, "no agents found"
    for spec in agents.values():
        settings.role(spec.model)
        registry.select(spec.tools)
        assert (settings.prompts_dir / spec.prompt).is_file(), spec.prompt


def test_extends_inherits_roles_and_project_entries_win(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "harness.yaml").write_text(
        "endpoints: {e: {base_url: 'http://base/v1'}}\n"
        "roles: {main: {endpoint: e, model: big}, fast: {endpoint: e, model: small}}\n"
        "paths: {trace_db: base-only.db}\n"
        "workflows: {base_flow: 'x:y'}\n"
    )
    project = tmp_path / "proj"
    project.mkdir()
    (project / "harness.yaml").write_text(
        "extends: ../base/harness.yaml\nroles: {fast: {endpoint: e, model: tiny}}\n"
    )
    settings = load_settings(project / "harness.yaml")
    assert settings.role("main").model == "big"
    assert settings.role("fast").model == "tiny"
    assert settings.trace_db == (project / "data" / "traces.db").resolve()  # paths not inherited
    assert settings.workflows == {}  # nor plugins


def test_dotenv_loads_without_overriding(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_TEST_KEEP", "from-env")
    monkeypatch.delenv("HARNESS_TEST_NEW", raising=False)
    (tmp_path / ".env").write_text(
        "# comment\nHARNESS_TEST_NEW='new value'\nHARNESS_TEST_KEEP=from-file\n"
    )
    (tmp_path / "h.yaml").write_text(
        "endpoints: {e: {base_url: 'http://x/v1'}}\nroles: {main: {endpoint: e, model: m}}\n"
    )
    load_settings(tmp_path / "h.yaml")
    import os

    assert os.environ["HARNESS_TEST_NEW"] == "new value"
    assert os.environ["HARNESS_TEST_KEEP"] == "from-env"
    monkeypatch.delenv("HARNESS_TEST_NEW")


def test_relative_paths_resolve_against_config_file(tmp_path):
    cfg = tmp_path / "h.yaml"
    cfg.write_text(
        "endpoints: {e: {base_url: 'http://x/v1/'}}\n"
        "roles: {main: {endpoint: e, model: m}}\n"
        "paths: {trace_db: db/t.db}\n"
    )
    settings = load_settings(cfg)
    assert settings.trace_db == (tmp_path / "db" / "t.db").resolve()
    assert settings.role("main").endpoint.base_url == "http://x/v1"
