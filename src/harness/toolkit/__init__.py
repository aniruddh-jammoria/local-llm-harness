"""Tool collections. Each module exposes a Registry named `tools`.

Built-in tools live here; a project adds its own by listing modules under
`toolkits:` in its harness.yaml. MCP servers will plug in as another source.
"""

from __future__ import annotations

from ..config import ConfigError, Settings
from ..plugins import import_module
from ..tools import Registry
from . import builtin


def build_registry(settings: Settings | None = None) -> Registry:
    """Built-in tools plus every toolkit the project's config lists."""
    registry = Registry()
    registry.extend(builtin.tools)
    for module_name in settings.toolkits if settings else []:
        tools = getattr(import_module(module_name, settings), "tools", None)
        if not isinstance(tools, Registry):
            raise ConfigError(f"toolkit {module_name!r} must define `tools = Registry()`")
        registry.extend(tools)
    return registry
