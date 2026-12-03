from fakes import ROLE, FakeServer, call, reply

from harness.agent import FINAL_NUDGE, Agent
from harness.llm import LLMClient
from harness.spec import AgentSpec, ApprovalPolicy
from harness.toolkit import build_registry
from harness.tools import ToolContext
from harness.trace import Tracer


def make_agent(tmp_path, server, tool_names, *, approver=None, max_steps=5, approval=None):
    tracer = Tracer(tmp_path / "traces.db")
    spec = AgentSpec(
        name="test",
        prompt="unused.md",
        tools=tool_names,
        max_steps=max_steps,
        approval=approval or ApprovalPolicy(),
    )
    agent = Agent(
        spec,
        "You are a test agent.",
        LLMClient(ROLE, tracer=tracer, transport=server.transport),
        build_registry().select(tool_names),
        tracer,
        ToolContext(workspace=tmp_path / "ws"),
        approver=approver,
    )
    return agent, tracer


def tool_messages(server, request_index):
    return [m for m in server.requests[request_index]["messages"] if m["role"] == "tool"]


def test_tool_round_trip_and_trace(tmp_path):
    server = FakeServer(
        [reply(tool_calls=[call("calculate", {"expression": "2+3"})]), reply("It is 5.")]
    )
    agent, tracer = make_agent(tmp_path, server, ["calculate"])
    result = agent.run("what is 2+3?")

    assert (result.output, result.stopped, result.steps) == ("It is 5.", "final", 2)
    assert tool_messages(server, 1) == [{"role": "tool", "tool_call_id": "c1", "content": "5"}]
    run, llm_calls, tool_calls = tracer.run_detail(result.run_id)
    assert run["status"] == "ok" and run["output"] == "It is 5."
    assert len(llm_calls) == 2 and len(tool_calls) == 1
    assert llm_calls[0]["run_id"] == result.run_id


def test_write_needs_approval_and_denial_is_reported(tmp_path):
    server = FakeServer(
        [
            reply(tool_calls=[call("write_file", {"path": "a.txt", "content": "hi"})]),
            reply("Could not write."),
        ]
    )
    agent, _ = make_agent(tmp_path, server, ["write_file"], approver=lambda tool, args: False)
    agent.run("write a file")
    assert tool_messages(server, 1)[0]["content"].startswith("DENIED")
    assert not (tmp_path / "ws" / "a.txt").exists()


def test_approved_write_runs(tmp_path):
    server = FakeServer(
        [
            reply(tool_calls=[call("write_file", {"path": "a.txt", "content": "hi"})]),
            reply("Done."),
        ]
    )
    agent, _ = make_agent(tmp_path, server, ["write_file"], approver=lambda tool, args: True)
    agent.run("write a file")
    assert (tmp_path / "ws" / "a.txt").read_text() == "hi"


def test_deny_policy_overrides_approver(tmp_path):
    server = FakeServer(
        [
            reply(tool_calls=[call("write_file", {"path": "a.txt", "content": "hi"})]),
            reply("Done."),
        ]
    )
    agent, _ = make_agent(
        tmp_path, server, ["write_file"], approver=lambda t, a: True,
        approval=ApprovalPolicy(write="deny"),
    )
    agent.run("write a file")
    assert not (tmp_path / "ws" / "a.txt").exists()


def test_tool_errors_go_back_to_the_model(tmp_path):
    server = FakeServer(
        [
            reply(
                tool_calls=[
                    call("calculate", {"expression": "1/0"}, "c1"),
                    call("calculate", "{bad json", "c2"),
                    call("nonexistent", {}, "c3"),
                    call("calculate", {"wrong_arg": 1}, "c4"),
                ]
            ),
            reply("Recovered."),
        ]
    )
    agent, _ = make_agent(tmp_path, server, ["calculate"])
    assert agent.run("break things").output == "Recovered."
    contents = [m["content"] for m in tool_messages(server, 1)]
    assert contents[0] == "ERROR: ZeroDivisionError: division by zero"
    assert "not valid JSON" in contents[1]
    assert "unknown tool 'nonexistent'" in contents[2]
    assert "invalid arguments" in contents[3] and "expression" in contents[3]


def test_step_limit_forces_a_final_answer(tmp_path):
    loop = reply(tool_calls=[call("current_time", {})])
    server = FakeServer([loop, loop, reply("Best guess.")])
    agent, tracer = make_agent(tmp_path, server, ["current_time"], max_steps=2)
    result = agent.run("loop forever")
    assert (result.output, result.stopped) == ("Best guess.", "max_steps")
    assert server.requests[-1]["tool_choice"] == "none"
    assert server.requests[-1]["messages"][-1]["content"] == FINAL_NUDGE
    assert tracer.run_detail(result.run_id)[0]["status"] == "max_steps"


def test_long_tool_output_is_truncated(tmp_path):
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "big.txt").write_text("x" * 20000)
    server = FakeServer([reply(tool_calls=[call("read_file", {"path": "big.txt"})]), reply("ok")])
    agent, _ = make_agent(tmp_path, server, ["read_file"])
    agent.tool_output_chars = 100
    agent.run("read it")
    content = tool_messages(server, 1)[0]["content"]
    assert content.startswith("x" * 100) and "truncated 19900 chars" in content
