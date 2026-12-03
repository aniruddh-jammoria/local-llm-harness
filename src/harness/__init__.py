"""local-llm-harness: a model-agnostic agent harness for local LLM inference.

The names exported here are the public API that projects build on; keep them stable.
"""

from .agent import Agent, AgentResult
from .config import ModelRole, Settings, load_settings
from .llm import Completion, LLMClient, LLMError
from .notify import Notifier, NotifyError
from .tools import Registry, Tier, Tool, ToolContext, ToolError
from .trace import Tracer
from .workflow import BatchAborted, BatchResult, WorkflowContext, WorkflowResult, run_workflow

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "BatchAborted",
    "BatchResult",
    "Completion",
    "LLMClient",
    "LLMError",
    "ModelRole",
    "Notifier",
    "NotifyError",
    "Registry",
    "Settings",
    "Tier",
    "Tool",
    "ToolContext",
    "ToolError",
    "Tracer",
    "WorkflowContext",
    "WorkflowResult",
    "load_settings",
    "run_workflow",
]
