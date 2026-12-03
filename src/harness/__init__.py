"""local-llm-harness: a model-agnostic agent harness for local LLM inference."""

from .agent import Agent, AgentResult
from .config import ModelRole, Settings, load_settings
from .llm import Completion, LLMClient, LLMError
from .tools import Registry, Tier, Tool, ToolContext, ToolError
from .trace import Tracer

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "Completion",
    "LLMClient",
    "LLMError",
    "ModelRole",
    "Registry",
    "Settings",
    "Tier",
    "Tool",
    "ToolContext",
    "ToolError",
    "Tracer",
    "load_settings",
]
