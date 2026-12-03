import json
import textwrap
import uuid

import pytest
from fakes import FakeServer, reply

from harness.config import ConfigError, load_settings
from harness.runtime import build_agent
from harness.testing import call, isolated
from harness.toolkit import build_registry
from harness.trace import Tracer
from harness.workflow import BatchAborted, WorkflowContext, run_workflow


def make_project(tmp_path, workflow_body: str, tools_body: str = "") -> tuple:
    """A throwaway project with its own package (unique name: modules are cached)."""
    pkg = f"proj_{uuid.uuid4().hex[:8]}"
    src = tmp_path / "src" / pkg
    src.mkdir(parents=True)
    (src / "__init__.py").write_text("")
    (src / "tools.py").write_text(
        "from harness import Registry\ntools = Registry()\n" + textwrap.dedent(tools_body)
    )
    (src / "flows.py").write_text(textwrap.dedent(workflow_body))
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "greet.md").write_text("Greet {{ name }} in {{lang}}.")
    (tmp_path / "harness.yaml").write_text(
        "endpoints: {local: {base_url: 'http://fake/v1'}}\n"
        "roles: {main: {endpoint: local, model: m}, fast: {endpoint: local, model: f}}\n"
        f"toolkits: [{pkg}.tools]\n"
        f"workflows: {{flow: '{pkg}.flows:run'}}\n"
    )
    return load_settings(tmp_path / "harness.yaml"), pkg


def test_project_toolkit_is_loaded(tmp_path):
    settings, _ = make_project(
        tmp_path,
        "def run(ctx): pass\n",
        """
        @tools.tool
        def shout(text: str) -> str:
            '''Uppercase text.'''
            return text.upper()
        """,
    )
    registry = build_registry(settings)
    assert "shout" in registry.names() and "calculate" in registry.names()


def test_workflow_runs_traced_with_roles_prompts_and_dry_run_notify(tmp_path):
    settings, _ = make_project(
        tmp_path,
        """
        def run(ctx):
            content = ctx.prompt("greet", name=ctx.args["who"], lang="Hindi")
            text = ctx.llm("fast").chat([{"role": "user", "content": content}]).content
            ctx.notify.telegram(text)
            return {"said": text}
        """,
    )
    server = FakeServer([reply("Namaste Ana")])
    result = run_workflow(
        settings, "flow", args={"who": "Ana"}, dry_run=True, transport=server.transport
    )

    assert result.output == {"said": "Namaste Ana"}
    request = server.requests[0]
    assert request["model"] == "f"
    assert request["messages"][0]["content"] == "Greet Ana in Hindi."
    outbox = list((tmp_path / "data" / "outbox" / "flow").glob("*/message.md"))
    assert outbox and outbox[0].read_text() == "Namaste Ana"

    run, llm_calls, tool_calls = Tracer(settings.trace_db).run_detail(result.run_id)
    assert run["agent"] == "workflow:flow" and run["status"] == "ok"
    assert json.loads(run["output"]) == {"said": "Namaste Ana"}
    assert len(llm_calls) == 1
    assert tool_calls[0]["name"] == "notify.telegram" and tool_calls[0]["tier"] == "external"


def test_workflow_failure_marks_run_as_error(tmp_path):
    settings, _ = make_project(tmp_path, "def run(ctx):\n    raise ValueError('boom')\n")
    with pytest.raises(ValueError):
        run_workflow(settings, "flow")
    run = Tracer(settings.trace_db).recent_runs(1)[0]
    assert run["status"] == "error" and "boom" in run["error"]


def test_unknown_workflow_and_missing_module(tmp_path):
    settings, pkg = make_project(tmp_path, "def run(ctx): pass\n")
    with pytest.raises(ConfigError, match="unknown workflow"):
        run_workflow(settings, "nope")
    (tmp_path / "harness.yaml").write_text(
        (tmp_path / "harness.yaml").read_text().replace(f"{pkg}.flows", "missing_pkg.flows")
    )
    with pytest.raises(ConfigError, match="cannot import"):
        run_workflow(load_settings(tmp_path / "harness.yaml"), "flow")


def test_workflow_can_delegate_to_an_agent(tmp_path):
    settings, _ = make_project(
        tmp_path,
        """
        def run(ctx):
            return ctx.agent("calc").run("2+2?").output
        """,
    )
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "calc.yaml").write_text("prompt: greet.md\ntools: [calculate]\n")
    server = FakeServer([reply(tool_calls=[call("calculate", {"expression": "2+2"})]), reply("4")])
    assert run_workflow(settings, "flow", transport=server.transport).output == "4"
    assert build_agent(settings, "calc").spec.name == "calc"


# -- context helpers ------------------------------------------------------------------


@pytest.fixture
def ctx(tmp_path):
    settings, _ = make_project(tmp_path, "def run(ctx): pass\n")
    settings = isolated(settings, tmp_path)
    return WorkflowContext(settings, "t", tracer=Tracer(settings.trace_db), run_id="r1")


def test_prompt_requires_every_variable(ctx):
    with pytest.raises(KeyError, match="lang"):
        ctx.prompt("greet.md", name="x")


def test_cached_reuses_results_per_params(ctx):
    calls = []

    def fetch():
        calls.append(1)
        return {"n": len(calls)}

    assert ctx.cached("search", fetch, params={"q": "a"}) == {"n": 1}
    assert ctx.cached("search", fetch, params={"q": "a"}) == {"n": 1}  # cache hit
    assert ctx.cached("search", fetch, params={"q": "b"}) == {"n": 2}  # different params
    assert ctx.cached("search", fetch, params={"q": "a"}, max_age_hours=0) == {"n": 3}


def test_batch_skips_failures_and_reports_them(ctx):
    def fn(x):
        if x == 2:
            raise ValueError("bad item")
        return x * 10

    result = ctx.batch([1, 2, 3, 4], fn, label="t")
    assert result.results == [10, None, 30, 40]
    assert result.errors == {1: "ValueError: bad item"}
    assert result.succeeded == [(1, 10), (3, 30), (4, 40)]


def test_batch_aborts_on_consecutive_failures(ctx):
    seen = []

    def fn(x):
        seen.append(x)
        raise ConnectionError("model down")

    with pytest.raises(BatchAborted, match="3 items failed in a row"):
        ctx.batch(range(10), fn)
    assert seen == [0, 1, 2]  # stopped early instead of failing all 10


def test_batch_aborts_on_high_failure_rate(ctx):
    def fn(x):
        if x % 3:
            raise ValueError("flaky")
        return x

    with pytest.raises(BatchAborted, match="4 of 6 items failed"):
        ctx.batch(range(6), fn, max_consecutive_errors=99)
