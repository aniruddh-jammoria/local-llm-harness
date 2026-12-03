"""OpenAI-compatible chat client: the only place the harness talks to a model.

Works with llama-server / llama-swap, vLLM, Ollama, LM Studio, OpenRouter or any other
server that implements POST /chat/completions. Every call is traced when a Tracer is set.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import ModelRole
from .trace import Tracer

T = TypeVar("T", bound=BaseModel)

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMError(RuntimeError):
    """The endpoint failed, or returned something unusable."""


@dataclass
class ToolCall:
    id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any] = field(default_factory=dict)
    parse_error: str | None = None  # set when the model emitted invalid JSON arguments


@dataclass
class Completion:
    content: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    usage: dict[str, Any]
    latency_ms: float
    reasoning: str | None = None  # reasoning_content from thinking models; never sent back
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append to the conversation."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.raw_arguments},
                }
                for c in self.tool_calls
            ]
        return msg


def _parse_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
    calls = []
    for rc in raw_calls or []:
        fn = rc.get("function") or {}
        raw = fn.get("arguments")
        if isinstance(raw, dict):  # some servers send an object instead of a JSON string
            raw = json.dumps(raw)
        raw = raw or "{}"
        call = ToolCall(
            id=rc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
            name=fn.get("name", ""),
            raw_arguments=raw,
        )
        try:
            parsed = json.loads(raw) if raw.strip() else {}
            if not isinstance(parsed, dict):
                raise ValueError("arguments must be a JSON object")
            call.arguments = parsed
        except ValueError as e:  # JSONDecodeError is a ValueError
            call.parse_error = str(e)
        calls.append(call)
    return calls


def clean_json_text(text: str) -> str:
    """Strip <think> blocks and markdown fences that models wrap around JSON."""
    text = _THINK.sub("", text)
    m = _FENCE.match(text)
    return m.group(1) if m else text.strip()


class LLMClient:
    def __init__(
        self,
        role: ModelRole,
        *,
        tracer: Tracer | None = None,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        self.role = role
        self.tracer = tracer
        self.max_retries = max_retries
        self.backoff = backoff
        headers = {}
        if key := role.endpoint.api_key():
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.Client(
            base_url=role.endpoint.base_url,
            headers=headers,
            timeout=httpx.Timeout(role.endpoint.timeout, connect=10.0),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- requests ---------------------------------------------------------------------

    def list_models(self) -> list[str]:
        r = self._http.get("/models")
        r.raise_for_status()
        return [m.get("id", "?") for m in r.json().get("data", [])]

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        **params: Any,
    ) -> Completion:
        """One chat completion. `params` (temperature, max_tokens...) override role defaults."""
        body: dict[str, Any] = {"model": self.role.model, "messages": messages}
        body.update(self.role.params)
        body.update(params)
        if tools:
            body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
        if response_format:
            body["response_format"] = response_format

        start = time.perf_counter()
        try:
            data = self._post(body)
            choice = data["choices"][0]
            msg = choice["message"]
        except LLMError as e:
            self._trace(body, None, start, str(e))
            raise
        except (KeyError, IndexError, TypeError) as e:
            err = f"malformed response from {self.role.endpoint.name}: {e!r}"
            self._trace(body, None, start, err)
            raise LLMError(err) from e

        completion = Completion(
            content=msg.get("content"),
            tool_calls=_parse_tool_calls(msg.get("tool_calls")),
            finish_reason=choice.get("finish_reason"),
            usage=data.get("usage") or {},
            latency_ms=(time.perf_counter() - start) * 1000,
            reasoning=msg.get("reasoning_content"),
            raw=data,
        )
        self._trace(body, data, start, None)
        return completion

    def structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[T],
        *,
        retries: int = 2,
        **params: Any,
    ) -> T:
        """Return a validated `schema` instance.

        Uses grammar-constrained decoding (response_format json_schema) when the role
        supports it, then validates with Pydantic and feeds errors back for a retry.
        """
        msgs = list(messages)
        response_format = None
        json_schema = schema.model_json_schema()
        if self.role.supports_json_schema:
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": True},
            }
        else:
            msgs.append(
                {
                    "role": "user",
                    "content": "Respond with only a JSON object matching this JSON schema:\n"
                    + json.dumps(json_schema),
                }
            )

        last_error = ""
        for _ in range(retries + 1):
            completion = self.chat(msgs, response_format=response_format, **params)
            try:
                return schema.model_validate_json(clean_json_text(completion.content or ""))
            except ValidationError as e:
                if completion.finish_reason == "length":
                    # Retrying with the same budget fails the same way: say why instead.
                    limit = params.get("max_tokens") or self.role.params.get("max_tokens")
                    thinking = " (mostly reasoning tokens)" if completion.reasoning else ""
                    raise LLMError(
                        f"{self.role.role}: output was cut off at max_tokens={limit}{thinking} "
                        "before the JSON was complete; raise max_tokens or turn thinking off "
                        "for this role (chat_template_kwargs: {enable_thinking: false})"
                    ) from e
                last_error = str(e)
                msgs = msgs + [
                    completion.as_message(),
                    {
                        "role": "user",
                        "content": f"That output was invalid:\n{last_error}\n"
                        "Reply with only the corrected JSON object.",
                    },
                ]
        raise LLMError(f"structured output failed after {retries + 1} attempts: {last_error}")

    # -- internals --------------------------------------------------------------------

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        last = ""
        for attempt in range(self.max_retries + 1):
            if attempt:
                time.sleep(min(2**attempt, 10) * self.backoff)
            try:
                r = self._http.post("/chat/completions", json=body)
            except httpx.TransportError as e:
                last = f"{type(e).__name__}: {e}"
                continue
            if r.status_code in RETRY_STATUS:
                last = f"HTTP {r.status_code}: {r.text[:500]}"
                continue
            if r.is_error:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
            try:
                return r.json()
            except ValueError as e:
                raise LLMError(f"response was not JSON: {r.text[:200]}") from e
        raise LLMError(
            f"{self.role.endpoint.base_url} failed after {self.max_retries + 1} attempts: {last}"
        )

    def _trace(
        self,
        body: dict[str, Any],
        data: dict[str, Any] | None,
        start: float,
        error: str | None,
    ) -> None:
        if self.tracer is None:
            return
        usage = (data or {}).get("usage") or {}
        self.tracer.log_llm(
            role=self.role.role,
            model=self.role.model,
            request=body,
            response=data,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=(time.perf_counter() - start) * 1000,
            error=error,
        )
