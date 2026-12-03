"""The agent loop: model -> tool calls -> results -> repeat, within a step budget.

Use an Agent when the next step depends on what the last one found. For fixed
pipelines (fetch -> summarize -> render), write a workflow: plain Python calling
LLMClient.chat/structured inside `tracer.run(...)`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from .llm import LLMClient, ToolCall
from .spec import AgentSpec
from .tools import Tool, ToolContext, ToolError
from .trace import Tracer

# Asked when a tool in the "ask" tier is about to run. Return True to allow.
Approver = Callable[[Tool, dict[str, Any]], bool]

FINAL_NUDGE = (
    "You have reached the step limit. Do not call any more tools. "
    "Give your best final answer now from what you already have."
)


@dataclass
class AgentResult:
    output: str
    run_id: str
    steps: int
    stopped: str  # "final" | "max_steps"
    messages: list[dict[str, Any]] = field(default_factory=list, repr=False)


class Agent:
    def __init__(
        self,
        spec: AgentSpec,
        system_prompt: str,
        llm: LLMClient,
        tools: list[Tool],
        tracer: Tracer,
        ctx: ToolContext,
        *,
        approver: Approver | None = None,
        tool_output_chars: int = 8000,
    ) -> None:
        self.spec = spec
        self.system_prompt = system_prompt
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.tracer = tracer
        self.ctx = ctx
        self.approver = approver
        self.tool_output_chars = tool_output_chars

    def run(self, task: str) -> AgentResult:
        with self.tracer.run(self.spec.name, task) as run:
            self.ctx.run_id = run.id
            self.ctx.workspace.mkdir(parents=True, exist_ok=True)
            result = self._loop(task, run.id)
            run.output = result.output
            if result.stopped != "final":
                run.status = result.stopped
            return result

    def _loop(self, task: str, run_id: str) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        schemas = [t.schema() for t in self.tools.values()] or None

        for step in range(1, self.spec.max_steps + 1):
            completion = self.llm.chat(messages, tools=schemas, **self.spec.params)
            messages.append(completion.as_message())
            if not completion.tool_calls:
                return AgentResult(completion.content or "", run_id, step, "final", messages)
            for call in completion.tool_calls:
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": self._execute(call)}
                )

        # Out of steps: one last call with tools disabled to force an answer.
        messages.append({"role": "user", "content": FINAL_NUDGE})
        completion = self.llm.chat(
            messages,
            tools=schemas,
            tool_choice="none" if schemas else None,
            **self.spec.params,
        )
        messages.append(completion.as_message())
        return AgentResult(
            completion.content or "", run_id, self.spec.max_steps, "max_steps", messages
        )

    def _execute(self, call: ToolCall) -> str:
        start = time.perf_counter()
        tool = self.tools.get(call.name)
        approved: bool | None = None
        is_error = True

        if tool is None:
            result = f"ERROR: unknown tool {call.name!r}. Available: {', '.join(self.tools)}"
        elif call.parse_error:
            result = (
                f"ERROR: arguments were not valid JSON ({call.parse_error}). "
                "Call the tool again with a JSON object."
            )
        else:
            approved = self._approve(tool, call.arguments)
            if not approved:
                result = (
                    f"DENIED: the user did not approve {tool.name} ({tool.tier.value} action). "
                    "Do not retry it. Continue without it, or explain what you need and why."
                )
            else:
                try:
                    result = tool.invoke(call.arguments, self.ctx)
                    is_error = False
                except ValidationError as e:
                    problems = "; ".join(
                        f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
                        for err in e.errors()
                    )
                    result = f"ERROR: invalid arguments for {tool.name}: {problems}"
                except ToolError as e:
                    result = f"ERROR: {e}"
                except Exception as e:  # report to the model; it can often recover
                    result = f"ERROR: {type(e).__name__}: {e}"

        result = self._truncate(result)
        self.tracer.log_tool(
            name=call.name,
            tier=tool.tier.value if tool else None,
            arguments=call.raw_arguments,
            result=result,
            approved=approved,
            latency_ms=(time.perf_counter() - start) * 1000,
            is_error=is_error,
        )
        return result

    def _approve(self, tool: Tool, arguments: dict[str, Any]) -> bool:
        policy = self.spec.approval.for_tier(tool.tier)
        if policy == "allow":
            return True
        if policy == "deny" or self.approver is None:
            return False
        return bool(self.approver(tool, arguments))

    def _truncate(self, text: str) -> str:
        limit = self.tool_output_chars
        if len(text) <= limit:
            return text
        return f"{text[:limit]}\n...[truncated {len(text) - limit} chars]"


def describe_call(tool: Tool, arguments: dict[str, Any]) -> str:
    """Human-readable summary of a pending tool call, for approval prompts."""
    return f"{tool.name} ({tool.tier.value})\n{json.dumps(arguments, indent=2, ensure_ascii=False)}"
