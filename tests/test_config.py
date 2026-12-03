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
