"""Load project code named in harness.yaml: toolkits and workflows.

toolkits:  [finance.tools]              # module with `tools = Registry()`
workflows: {weekly: finance.weekly:run} # function taking a WorkflowContext
python_path: [src]                      # where those modules live (default: src)
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any

from .config import ConfigError, Settings


def add_import_paths(settings: Settings) -> None:
    for path in reversed(settings.python_paths):
        entry = str(path)
        if path.is_dir() and entry not in sys.path:
            sys.path.insert(0, entry)


def import_module(name: str, settings: Settings) -> ModuleType:
    add_import_paths(settings)
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name and name.startswith(e.name):  # the plugin itself is missing
            searched = ", ".join(str(p) for p in settings.python_paths)
            raise ConfigError(f"cannot import {name!r} (searched python_path: {searched})") from e
        raise  # a dependency of the plugin is missing: show the real error


def resolve_workflow(settings: Settings, name: str) -> Callable[[Any], Any]:
    if name not in settings.workflows:
        known = ", ".join(settings.workflows) or "(none)"
        raise ConfigError(f"unknown workflow {name!r}; available: {known}")
    module_name, _, attr = settings.workflows[name].partition(":")
    fn = getattr(import_module(module_name, settings), attr, None)
    if not callable(fn):
        raise ConfigError(f"workflow {name!r}: {module_name}.{attr} is not a function")
    return fn
