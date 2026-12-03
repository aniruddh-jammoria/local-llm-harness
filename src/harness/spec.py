"""Agent specs: one YAML file per agent in agents/.

name: assistant
description: General local assistant
model: main               # a role from harness.yaml
prompt: assistant.md      # file in prompts/
tools: [current_time, calculate]
max_steps: 10
approval: {read: allow, write: ask, external: ask}
params: {temperature: 0.3}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .tools import Tier

Policy = Literal["allow", "ask", "deny"]


class ApprovalPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    read: Policy = "allow"
    write: Policy = "ask"
    external: Policy = "ask"

    def for_tier(self, tier: Tier) -> Policy:
        return getattr(self, tier.value)


class AgentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    model: str = "main"
    prompt: str
    tools: list[str] = Field(default_factory=list)
    max_steps: int = Field(10, ge=1, le=100)
    approval: ApprovalPolicy = Field(default_factory=ApprovalPolicy)
    params: dict[str, Any] = Field(default_factory=dict)

    def system_prompt(self, prompts_dir: Path) -> str:
        return (prompts_dir / self.prompt).read_text(encoding="utf-8")


def load_spec(path: Path) -> AgentSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("name", path.stem)
    return AgentSpec.model_validate(data)


def load_agents(directory: Path) -> dict[str, AgentSpec]:
    specs: dict[str, AgentSpec] = {}
    for path in sorted(directory.glob("*.y*ml")):
        spec = load_spec(path)
        if spec.name in specs:
            raise ValueError(f"duplicate agent name {spec.name!r} in {path}")
        specs[spec.name] = spec
    return specs
