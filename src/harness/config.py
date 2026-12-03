"""Load harness.yaml: endpoints, model roles, plugins, paths and limits.

Agents and workflows ask for a *role* (main, fast, batch...), never a model name. A
role maps to an endpoint (any OpenAI-compatible server) plus the model name that
server knows. Swapping models or moving a role to a cloud API is a config edit.

A project's harness.yaml can `extends:` a base config (normally the harness repo's
own harness.yaml) to inherit endpoints, roles, notify and limits, so the machine's
model setup is defined once. Paths, plugins and python_path are always per project.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = "harness.yaml"
INHERITED_KEYS = ("endpoints", "roles", "notify", "limits")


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
class TelegramConfig:
    bot_token_env: str = "TELEGRAM_BOT_TOKEN"
    chat_id_env: str = "TELEGRAM_CHAT_ID"

    def credentials(self) -> tuple[str, str] | None:
        token = os.environ.get(self.bot_token_env)
        chat_id = os.environ.get(self.chat_id_env)
        return (token, chat_id) if token and chat_id else None


@dataclass(frozen=True)
class Settings:
    root: Path
    roles: dict[str, ModelRole]
    agents_dir: Path
    prompts_dir: Path
    workspace_dir: Path
    trace_db: Path
    cache_dir: Path
    outbox_dir: Path
    tool_output_chars: int = 8000
    name: str = ""
    toolkits: list[str] = field(default_factory=list)  # modules exposing `tools = Registry()`
    workflows: dict[str, str] = field(default_factory=dict)  # name -> "module:function"
    python_paths: list[Path] = field(default_factory=list)  # added to sys.path for plugins
    telegram: TelegramConfig = field(default_factory=TelegramConfig)

    def role(self, name: str) -> ModelRole:
        try:
            return self.roles[name]
        except KeyError:
            known = ", ".join(self.roles)
            raise ConfigError(f"unknown model role {name!r}; defined roles: {known}") from None


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from `path`, $HARNESS_CONFIG, or ./harness.yaml (in that order).

    Also loads the project's .env (next to the config) into the environment, without
    overriding variables that are already set.
    """
    path = Path(path or os.environ.get("HARNESS_CONFIG") or DEFAULT_CONFIG)
    data = _read_with_extends(path, seen=set())
    root = path.resolve().parent
    load_dotenv(root / ".env")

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

    workflows = {str(k): str(v) for k, v in (data.get("workflows") or {}).items()}
    for name, target in workflows.items():
        if ":" not in target:
            raise ConfigError(f"workflow {name!r} must look like 'package.module:function'")

    paths = data.get("paths") or {}
    limits = data.get("limits") or {}
    telegram = ((data.get("notify") or {}).get("telegram")) or {}

    def resolve(key: str, default: str) -> Path:
        return (root / paths.get(key, default)).resolve()

    return Settings(
        root=root,
        roles=roles,
        agents_dir=resolve("agents", "agents"),
        prompts_dir=resolve("prompts", "prompts"),
        workspace_dir=resolve("workspace", "workspace"),
        trace_db=resolve("trace_db", "data/traces.db"),
        cache_dir=resolve("cache", "data/cache"),
        outbox_dir=resolve("outbox", "data/outbox"),
        tool_output_chars=int(limits.get("tool_output_chars", 8000)),
        name=str(data.get("name") or root.name),
        toolkits=[str(t) for t in (data.get("toolkits") or [])],
        workflows=workflows,
        python_paths=[(root / p).resolve() for p in (data.get("python_path") or ["src"])],
        telegram=TelegramConfig(**telegram),
    )


def _read_with_extends(path: Path, seen: set[Path]) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config not found: {path.resolve()}")
    resolved = path.resolve()
    if resolved in seen:
        raise ConfigError(f"circular extends at {resolved}")
    seen.add(resolved)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base_ref = data.pop("extends", None)
    if not base_ref:
        return data
    base = _read_with_extends(resolved.parent / base_ref, seen)
    merged = {k: v for k, v in base.items() if k in INHERITED_KEYS}
    for key, value in data.items():
        if key in INHERITED_KEYS and isinstance(value, dict):
            merged[key] = {**(merged.get(key) or {}), **value}  # project entries win
        else:
            merged[key] = value
    return merged


def load_dotenv(path: Path) -> list[str]:
    """Minimal .env loader: KEY=VALUE lines; existing environment variables win."""
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key.isidentifier():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
