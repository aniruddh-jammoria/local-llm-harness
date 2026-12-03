from dataclasses import replace

import httpx
import pytest
from fakes import ROLE, FakeServer, call, reply
from pydantic import BaseModel

from harness.llm import LLMClient, LLMError, clean_json_text
from harness.trace import Tracer


class City(BaseModel):
    name: str
    population_millions: float


def test_chat_parses_tool_calls_and_traces(tmp_path):
    server = FakeServer([reply(tool_calls=[call("calculate", {"expression": "1+1"})])])
    tracer = Tracer(tmp_path / "t.db")
    llm = LLMClient(ROLE, tracer=tracer, transport=server.transport)
    c = llm.chat([{"role": "user", "content": "hi"}], temperature=0)
    assert c.tool_calls[0].name == "calculate"
    assert c.tool_calls[0].arguments == {"expression": "1+1"}
    assert server.requests[0]["model"] == "fake-model"
    assert server.requests[0]["temperature"] == 0
    with tracer._conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0] == 1


def test_invalid_tool_arguments_are_flagged_not_raised():
    server = FakeServer([reply(tool_calls=[call("calculate", "{not json")])])
    c = LLMClient(ROLE, transport=server.transport).chat([])
    assert c.tool_calls[0].parse_error


def test_retries_on_503_then_succeeds():
    server = FakeServer([httpx.Response(503, text="loading model"), reply("ok")])
    c = LLMClient(ROLE, transport=server.transport, backoff=0).chat([])
    assert c.content == "ok"
    assert len(server.requests) == 2


def test_client_error_is_not_retried():
    server = FakeServer([httpx.Response(400, text="bad request"), reply("unused")])
    with pytest.raises(LLMError, match="HTTP 400"):
        LLMClient(ROLE, transport=server.transport, backoff=0).chat([])
    assert len(server.requests) == 1


def test_structured_uses_json_schema_and_retries_on_invalid_output():
    server = FakeServer(
        [
            reply("Sure! Tokyo has about 14 million people."),
            reply('```json\n{"name": "Tokyo", "population_millions": 14.0}\n```'),
        ]
    )
    city = LLMClient(ROLE, transport=server.transport).structured([], City)
    assert city == City(name="Tokyo", population_millions=14.0)
    assert server.requests[0]["response_format"]["type"] == "json_schema"
    assert "invalid" in server.requests[1]["messages"][-1]["content"]


def test_structured_stops_when_reasoning_exhausts_max_tokens():
    cut_off = reply("")
    cut_off["choices"][0]["finish_reason"] = "length"
    cut_off["choices"][0]["message"]["reasoning_content"] = "Thinking Process: ..."
    server = FakeServer([cut_off, reply("unused")])
    with pytest.raises(LLMError, match="cut off at max_tokens=512 \\(mostly reasoning"):
        LLMClient(ROLE, transport=server.transport).structured([], City, max_tokens=512)
    assert len(server.requests) == 1  # no pointless retries


def test_structured_without_schema_support_instructs_in_prompt():
    role = replace(ROLE, supports_json_schema=False)
    server = FakeServer([reply('{"name": "Tokyo", "population_millions": 14}')])
    LLMClient(role, transport=server.transport).structured([], City)
    assert "response_format" not in server.requests[0]
    assert "JSON schema" in server.requests[0]["messages"][-1]["content"]


def test_clean_json_text_strips_think_and_fences():
    assert clean_json_text('<think>hmm</think>\n```json\n{"a": 1}\n```') == '{"a": 1}'
