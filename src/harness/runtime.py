"""Wire settings, specs, tools, model client and tracer into runnable objects."""

from __future__ import annotations

import httpx

from .agent import Agent, Approver
from .config import ConfigError, Settings
from .llm import LLMClient
from .spec import AgentSpec, load_agents
from .toolkit import build_registry
from .tools import ToolContext
from .trace import Tracer


def client(
    settings: Settings,
    role: str,
    *,
    tracer: Tracer | None = None,
    transport: httpx.BaseTransport | None = None,
) -> LLMClient:
    """A traced client for a role: the entry point for workflows."""
    return LLMClient(
        settings.role(role),
        tracer=tracer or Tracer(settings.trace_db),
        transport=transport,
    )


def get_spec(settings: Settings, name: str) -> AgentSpec:
    specs = load_agents(settings.agents_dir)
    if name not in specs:
        raise ConfigError(f"unknown agent {name!r}; available: {', '.join(specs) or '(none)'}")
    return specs[name]


def build_agent(
    settings: Settings,
    name: str,
    *,
    approver: Approver | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Agent:
    spec = get_spec(settings, name)
    tracer = Tracer(settings.trace_db)
    return Agent(
        spec,
        spec.system_prompt(settings.prompts_dir),
        client(settings, spec.model, tracer=tracer, transport=transport),
        build_registry(settings).select(spec.tools),
        tracer,
        ToolContext(workspace=settings.workspace_dir / spec.name),
        approver=approver,
        tool_output_chars=settings.tool_output_chars,
    )
