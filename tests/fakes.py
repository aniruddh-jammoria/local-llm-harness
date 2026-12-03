"""A scripted OpenAI-compatible server for tests (no GPU needed)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from harness.config import Endpoint, ModelRole

ROLE = ModelRole(role="main", endpoint=Endpoint("local", "http://test/v1"), model="test-model")


def reply(content: str | None = None, tool_calls: list[dict] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "choices": [
            {"message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def call(name: str, args: dict[str, Any] | str, call_id: str = "c1") -> dict[str, Any]:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class FakeServer:
    """Returns scripted responses in order and records every request body."""

    def __init__(self, responses: list[dict[str, Any] | httpx.Response]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        item = self.responses.pop(0)
        return item if isinstance(item, httpx.Response) else httpx.Response(200, json=item)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)
