"""Tool registry: plain Python functions become model-callable tools.

The JSON schema comes from type hints, descriptions from the docstring (Google-style
"Args:" section). A parameter named `ctx` receives the ToolContext and is hidden from
the model. Every tool has a permission tier that the agent's approval policy checks.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, get_type_hints

from pydantic import BaseModel, Field, create_model


class Tier(StrEnum):
    READ = "read"  # no side effects: always safe to run
    WRITE = "write"  # changes local state (files, databases)
    EXTERNAL = "external"  # leaves the machine: send, post, pay, email


class ToolError(Exception):
    """Raise from a tool to return a clean error message to the model."""


@dataclass
class ToolContext:
    workspace: Path
    run_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def resolve(self, path: str) -> Path:
        """Resolve `path` inside the workspace; refuse anything that escapes it."""
        root = self.workspace.resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise ToolError(f"path {path!r} is outside the workspace")
        return target


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    tier: Tier
    args_model: type[BaseModel]
    wants_ctx: bool = False

    @property
    def parameters(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        _strip_titles(schema)
        return schema

    def schema(self) -> dict[str, Any]:
        """OpenAI tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def invoke(self, arguments: dict[str, Any], ctx: ToolContext) -> str:
        """Validate arguments, call the function, return a string for the model.

        Raises pydantic.ValidationError for bad arguments; the agent reports it back.
        """
        validated = self.args_model.model_validate(arguments)
        kwargs = {name: getattr(validated, name) for name in type(validated).model_fields}
        if self.wants_ctx:
            kwargs["ctx"] = ctx
        result = self.fn(**kwargs)
        if isinstance(result, str):
            return result
        return json.dumps(result, default=str, ensure_ascii=False)


def make_tool(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    tier: Tier = Tier.READ,
    description: str | None = None,
) -> Tool:
    summary, param_docs = _parse_docstring(inspect.getdoc(fn) or "")
    hints = get_type_hints(fn)
    fields: dict[str, Any] = {}
    wants_ctx = False
    for pname, param in inspect.signature(fn).parameters.items():
        if pname == "ctx":
            wants_ctx = True
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise TypeError(f"tool {fn.__name__}: *args/**kwargs are not supported")
        if pname not in hints:
            raise TypeError(f"tool {fn.__name__}: parameter {pname!r} needs a type hint")
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[pname] = (hints[pname], Field(default, description=param_docs.get(pname)))
    args_model = create_model(f"{fn.__name__}_args", **fields)
    return Tool(
        name=name or fn.__name__,
        description=description or summary or fn.__name__,
        fn=fn,
        tier=tier,
        args_model=args_model,
        wants_ctx=wants_ctx,
    )


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name {tool.name!r}")
        self._tools[tool.name] = tool
        return tool

    def extend(self, other: Registry) -> None:
        for tool in other:
            self.add(tool)

    def tool(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        tier: Tier = Tier.READ,
    ) -> Any:
        """Decorator: `@reg.tool` or `@reg.tool(tier=Tier.WRITE)`. Returns fn unchanged."""

        def register(f: Callable[..., Any]) -> Callable[..., Any]:
            self.add(make_tool(f, name=name, tier=tier))
            return f

        return register(fn) if fn is not None else register

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def select(self, names: Iterable[str]) -> list[Tool]:
        missing = [n for n in names if n not in self._tools]
        if missing:
            raise KeyError(f"unknown tools {missing}; available: {', '.join(self._tools)}")
        return [self._tools[n] for n in names]

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {param: description})."""
    summary_lines: list[str] = []
    params: dict[str, str] = {}
    section = "summary"
    current: str | None = None
    arg_indent: int | None = None  # indent of "name: description" lines in Args
    for line in doc.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if stripped in ("Args:", "Arguments:", "Parameters:"):
            section, current, arg_indent = "args", None, None
            continue
        if indent == 0 and stripped.endswith(":") and stripped[:-1].isidentifier():
            section = "other"  # Returns:, Raises:, Example: ...
            continue
        if section == "summary":
            summary_lines.append(stripped)
        elif section == "args" and stripped:
            if arg_indent is None:
                arg_indent = indent
            head, sep, rest = stripped.partition(":")
            name = head.split(" ")[0]  # allows "name (int): ..."
            if indent == arg_indent and sep and name.isidentifier():
                current = name
                params[name] = rest.strip()
            elif current:  # continuation line
                params[current] = f"{params[current]} {stripped}"
    summary = " ".join(" ".join(summary_lines).split())
    return summary, params


def _strip_titles(node: Any, in_properties: bool = False) -> None:
    """Drop pydantic's auto-generated "title" keys: noise in a small model's context."""
    if isinstance(node, dict):
        if not in_properties:
            node.pop("title", None)
        for key, value in node.items():
            _strip_titles(value, in_properties=key in ("properties", "$defs") and not in_properties)
    elif isinstance(node, list):
        for item in node:
            _strip_titles(item)
