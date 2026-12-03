"""Test helpers for harness projects: run agents and workflows offline, no GPU needed.

    from harness.testing import FakeServer, reply, call, isolated

    server = FakeServer([reply('{"category": "dining"}')])
    settings = isolated(load_settings("harness.yaml"), tmp_path)
    run_workflow(settings, "weekly", dry_run=True, transport=server.transport)
    assert server.requests[0]["messages"][0]["role"] == "system"
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx

from .config import Endpoint, ModelRole, Settings

FAKE_ROLE = ModelRole(role="main", endpoint=Endpoint("fake", "http://fake/v1"), model="fake-model")


def reply(content: str | None = None, tool_calls: list[dict] | None = None) -> dict[str, Any]:
    """A chat completion response body."""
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
    """A tool call inside a reply(); pass a str to send raw (possibly invalid) JSON."""
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class FakeServer:
    """Returns scripted responses in order and records every request body."""

    def __init__(self, responses: list[dict[str, Any] | httpx.Response]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        if not self.responses:
            raise AssertionError("FakeServer received more requests than scripted responses")
        item = self.responses.pop(0)
        return item if isinstance(item, httpx.Response) else httpx.Response(200, json=item)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


def isolated(settings: Settings, tmp_path: Path) -> Settings:
    """Copy of settings whose traces, workspace, cache and outbox live under tmp_path."""
    return replace(
        settings,
        trace_db=tmp_path / "traces.db",
        workspace_dir=tmp_path / "workspace",
        cache_dir=tmp_path / "cache",
        outbox_dir=tmp_path / "outbox",
    )
