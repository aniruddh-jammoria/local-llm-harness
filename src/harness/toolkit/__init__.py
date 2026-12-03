"""Tool collections. Each module exposes a Registry named `tools`.

Add a domain (finance.py, newsletter.py...) by writing a module with its own
`tools = Registry()` and extending build_registry() below. MCP servers will plug in
here as another source of tools.
"""

from __future__ import annotations

from ..tools import Registry
from . import builtin


def build_registry() -> Registry:
    registry = Registry()
    registry.extend(builtin.tools)
    return registry
