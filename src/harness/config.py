"""Load harness.yaml: endpoints, model roles, paths and limits.

Agents ask for a *role* (main, fast, batch...), never a model name. A role maps to an
endpoint (any OpenAI-compatible server) plus the model name that server knows. Swapping
models or moving a role to a cloud API is a config edit, not a code change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = "harness.yaml"


class ConfigError(ValueError):
    """harness.yaml is missing or invalid."""


@dataclass(frozen=True)
class Endpoint:
    name: str
    base_url: str
    api_key_env: str | None = None
    timeout: float = 600.0  # generous: llama-swap may be loading a model on first request

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None


@dataclass(frozen=True)
class ModelRole:
    role: str
    endpoint: Endpoint
    model: str
    context: int = 8192
    supports_tools: bool = True
    supports_json_schema: bool = True
    params: dict[str, Any] = field(default_factory=dict)  # default sampling params


@dataclass(frozen=True)
class Settings:
    root: Path
    roles: dict[str, ModelRole]
    agents_dir: Path
    prompts_dir: Path
    workspace_dir: Path
    trace_db: Path
    tool_output_chars: int = 8000

    def role(self, name: str) -> ModelRole:
        try:
            return self.roles[name]
        except KeyError:
            known = ", ".join(self.roles)
            raise ConfigError(f"unknown model role {name!r}; defined roles: {known}") from None


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from `path`, $HARNESS_CONFIG, or ./harness.yaml (in that order)."""
    path = Path(path or os.environ.get("HARNESS_CONFIG") or DEFAULT_CONFIG)
    if not path.is_file():
        raise ConfigError(f"config not found: {path.resolve()}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    root = path.resolve().parent

    endpoints: dict[str, Endpoint] = {}
    for name, ep in (data.get("endpoints") or {}).items():
        if not isinstance(ep, dict) or "base_url" not in ep:
            raise ConfigError(f"endpoint {name!r} needs a base_url")
        endpoints[name] = Endpoint(
            name=name,
            base_url=str(ep["base_url"]).rstrip("/"),
            api_key_env=ep.get("api_key_env"),
            timeout=float(ep.get("timeout", 600)),
        )

    roles: dict[str, ModelRole] = {}
    for name, r in (data.get("roles") or {}).items():
        if not isinstance(r, dict) or "model" not in r:
            raise ConfigError(f"role {name!r} needs a model")
        ep_name = r.get("endpoint")
        if ep_name not in endpoints:
            raise ConfigError(f"role {name!r} uses unknown endpoint {ep_name!r}")
        roles[name] = ModelRole(
            role=name,
            endpoint=endpoints[ep_name],
            model=str(r["model"]),
            context=int(r.get("context", 8192)),
            supports_tools=bool(r.get("supports_tools", True)),
            supports_json_schema=bool(r.get("supports_json_schema", True)),
            params=dict(r.get("params") or {}),
        )
    if not roles:
        raise ConfigError("no roles defined in config")

    paths = data.get("paths") or {}
    limits = data.get("limits") or {}

    def resolve(key: str, default: str) -> Path:
        return (root / paths.get(key, default)).resolve()

    return Settings(
        root=root,
        roles=roles,
        agents_dir=resolve("agents", "agents"),
        prompts_dir=resolve("prompts", "prompts"),
        workspace_dir=resolve("workspace", "workspace"),
        trace_db=resolve("trace_db", "data/traces.db"),
        tool_output_chars=int(limits.get("tool_output_chars", 8000)),
    )
