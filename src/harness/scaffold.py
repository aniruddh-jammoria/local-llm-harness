"""`harness init PATH`: create a new project that builds on the harness.

The project gets its own harness.yaml (extending the harness's base config, so model
roles are defined once per machine), a Python package for its tools and workflows,
prompts, an example agent, an offline test, and a requirements.txt that installs the
harness in editable mode so harness improvements are live immediately.
"""

from __future__ import annotations

import re
from pathlib import Path

import harness


def harness_checkout() -> Path | None:
    """The harness repo root when installed editable from a checkout, else None."""
    root = Path(harness.__file__).resolve().parents[2]
    is_checkout = (root / "pyproject.toml").is_file() and (root / "harness.yaml").is_file()
    return root if is_checkout else None


def package_name(project_dir: Path) -> str:
    name = re.sub(r"\W+", "_", project_dir.name.lower()).strip("_")
    return name if name and not name[0].isdigit() else f"project_{name}"


def init_project(project_dir: Path, *, base_config: Path | None = None) -> list[Path]:
    """Write the project skeleton; refuse to touch a non-empty folder. Returns files written."""
    project_dir = project_dir.resolve()
    if project_dir.exists() and any(project_dir.iterdir()):
        raise FileExistsError(f"{project_dir} is not empty; init only writes into a new folder")

    checkout = harness_checkout()
    if base_config is None and checkout is not None:
        base_config = checkout / "harness.yaml"
    pkg = package_name(project_dir)
    values = {
        "name": project_dir.name,
        "pkg": pkg,
        "roles": _extends_block(base_config) if base_config else ROLES_BLOCK,
        "harness_requirement": (
            f"-e {checkout.as_posix()}"
            if checkout
            else "local-llm-harness  # set a git URL or path"
        ),
    }

    files = {
        "harness.yaml": HARNESS_YAML,
        "requirements.txt": REQUIREMENTS,
        ".gitignore": GITIGNORE,
        ".env.example": ENV_EXAMPLE,
        "README.md": README,
        "CLAUDE.md": CLAUDE_MD,
        f"src/{pkg}/__init__.py": PACKAGE_INIT,
        f"src/{pkg}/tools.py": TOOLS_PY,
        f"src/{pkg}/workflows.py": WORKFLOWS_PY,
        "prompts/hello.md": HELLO_PROMPT,
        "prompts/helper.md": HELPER_PROMPT,
        "agents/helper.yaml": HELPER_AGENT,
        "tests/test_project.py": TEST_PY,
    }
    written = []
    for rel, template in files.items():
        path = project_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_render(template, values), encoding="utf-8")
        written.append(path)
    return written


def _extends_block(base: Path) -> str:
    return (
        "# Endpoints and model roles (main, batch, fast) come from the machine-wide base\n"
        "# config; anything set here overrides it. One place to change models for all projects.\n"
        f"extends: {base.resolve().as_posix()}\n"
    )


def _render(template: str, values: dict[str, str]) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m.group(1)], template)


# -- templates ------------------------------------------------------------------------
# Scaffold placeholders are {{name}}, {{pkg}}, {{roles}}, {{harness_requirement}} (no
# spaces). Prompt variables inside templates must be written {{ var }} (with spaces) so
# the scaffold leaves them for ctx.prompt() to fill at run time.

ROLES_BLOCK = """\
endpoints:
  local:
    base_url: http://127.0.0.1:8080/v1
    timeout: 600

roles:
  main:  {endpoint: local, model: main, context: 32768, params: {temperature: 0.3}}
  batch: {endpoint: local, model: main-batch, context: 32768, params: {temperature: 0.2}}
  fast:
    endpoint: local
    model: fast
    context: 16384
    params: {temperature: 0.0, chat_template_kwargs: {enable_thinking: false}}
"""

HARNESS_YAML = """\
# {{name}}: built on local-llm-harness.
name: {{name}}

{{roles}}
# Project code: tools the agents can use, and workflows `harness workflow NAME` runs.
python_path: [src]
toolkits: [{{pkg}}.tools]
workflows:
  hello: {{pkg}}.workflows:hello

notify:
  telegram:
    bot_token_env: TELEGRAM_BOT_TOKEN   # set both in .env
    chat_id_env: TELEGRAM_CHAT_ID

paths:
  agents: agents
  prompts: prompts
  workspace: workspace
  trace_db: data/traces.db
  cache: data/cache
  outbox: data/outbox
"""

REQUIREMENTS = """\
# The harness, installed editable: improvements to it are live here immediately.
# To pin a release instead, replace the line with e.g.
#   local-llm-harness @ git+https://github.com/<you>/local-llm-harness@v0.1.0
{{harness_requirement}}

pytest>=8

# Project dependencies
"""

GITIGNORE = """\
__pycache__/
*.py[cod]
.venv/
.pytest_cache/
.ruff_cache/

# Secrets
.env

# Runtime data: traces, caches, outbox, agent workspaces (may hold personal data)
data/
workspace/
"""

ENV_EXAMPLE = """\
# Copy to .env (git-ignored). The harness loads it automatically.
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
"""

README = """\
# {{name}}

<!-- TODO: one line on what this project does -->

Built on [local-llm-harness](https://github.com/aniruddh-jammoria/local-llm-harness): the
harness provides the model client, agent loop, tracing, Telegram delivery and the CLI;
this repo holds only the project's own tools, workflows, prompts and agents.

## Setup

```powershell
python -m venv .venv
.\\.venv\\Scripts\\pip install -r requirements.txt
copy .env.example .env    # then fill in the Telegram bot token and chat id
```

The local model server (llama-swap) is shared by every project on the machine; start
it from the harness repo. Check it with `harness ping` and `harness smoke --role fast`.

## Usage

```powershell
.\\.venv\\Scripts\\harness agents                         # agents, workflows, tools
.\\.venv\\Scripts\\harness workflow hello name=Ana --dry-run   # writes to data/outbox
.\\.venv\\Scripts\\harness workflow hello name=Ana             # sends to Telegram
.\\.venv\\Scripts\\harness run helper "How many words are in 'the quick brown fox'?"
.\\.venv\\Scripts\\harness runs ; .\\.venv\\Scripts\\harness show <run-id>
.\\.venv\\Scripts\\python -m pytest -q                    # offline, no GPU
```

## Layout

| Path | What |
|---|---|
| `harness.yaml` | Model roles (inherited), toolkits, workflows, paths |
| `src/{{pkg}}/tools.py` | Tools agents can call (`tools = Registry()`) |
| `src/{{pkg}}/workflows.py` | Workflows: `def name(ctx: WorkflowContext)` |
| `prompts/` | Prompt files; `ctx.prompt("x.md", var=...)` fills `{{ var }}` |
| `agents/` | Agent specs (role, prompt, tools, approval policy) |

## Scheduling

Windows Task Scheduler action: program `<repo>\\.venv\\Scripts\\harness.exe`, arguments
`workflow hello`, start in `<repo>`.
"""

CLAUDE_MD = """\
# {{name}}
A project built on local-llm-harness (installed editable from requirements.txt).

## Commands
- setup: `python -m venv .venv; .\\.venv\\Scripts\\pip install -r requirements.txt`
- run: `.\\.venv\\Scripts\\harness workflow hello --dry-run`
- test: `.\\.venv\\Scripts\\python -m pytest -q` (offline: harness.testing fakes the model)

## Conventions
- Generic capabilities (model client, delivery, batching, caching, tracing) belong in
  the harness, not here. If a second project would want it, add it to the harness.
- Workflows use `ctx.llm(role)`, `ctx.prompt`, `ctx.batch`, `ctx.cached`, `ctx.notify`.
- Name model roles (main/batch/fast), never models. Arithmetic goes through code/tools.
"""

PACKAGE_INIT = '''\
"""{{name}}: tools and workflows run by local-llm-harness."""
'''

TOOLS_PY = '''\
"""Tools for {{name}}. Listed in harness.yaml under `toolkits`.

Type hints become the JSON schema; the docstring's Args: section describes parameters.
Add `ctx: ToolContext` as a parameter to get the agent's workspace folder.
Give side-effecting tools tier=Tier.WRITE (local changes) or Tier.EXTERNAL (leaves
the machine) so agents' approval policies apply.
"""

from harness import Registry

tools = Registry()


@tools.tool
def word_count(text: str) -> int:
    """Count the words in a piece of text.

    Args:
        text: The text to count.
    """
    return len(text.split())
'''

WORKFLOWS_PY = '''\
"""Workflows for {{name}}. Listed in harness.yaml under `workflows`.

Run with `harness workflow NAME [key=value ...] [--dry-run]`.
"""

from pydantic import BaseModel

from harness import WorkflowContext


class Greeting(BaseModel):
    greeting: str
    fun_fact: str


def hello(ctx: WorkflowContext) -> str:
    """Ask the fast model for a greeting and deliver it (to data/outbox with --dry-run)."""
    name = ctx.args.get("name", "there")
    greeting = ctx.llm("fast").structured(
        [
            {"role": "system", "content": ctx.prompt("hello.md", name=name)},
            {"role": "user", "content": f"Greet {name}."},
        ],
        Greeting,
        max_tokens=2048,  # room for reasoning tokens on thinking models
    )
    message = f"{greeting.greeting}\\n\\nFun fact: {greeting.fun_fact}"
    ctx.notify.telegram(message)
    return message
'''

HELLO_PROMPT = """\
You write short, warm greetings. The person's name is {{ name }}.
Add one surprising but true fun fact, in a single sentence.
"""

HELPER_PROMPT = """\
You are a helpful assistant running on the user's own machine.
Use tools for counting and arithmetic instead of working them out yourself.
Reply with the final answer only.
"""

HELPER_AGENT = """\
name: helper
description: Example agent using a project tool and a built-in one.
model: main
prompt: helper.md
tools: [word_count, calculate, current_time]
max_steps: 6
approval: {read: allow, write: ask, external: deny}
"""

TEST_PY = '''\
"""Offline tests: harness.testing scripts the model's replies, so no GPU is needed."""

from pathlib import Path

from harness import load_settings, run_workflow
from harness.runtime import build_agent
from harness.testing import FakeServer, call, isolated, reply

ROOT = Path(__file__).resolve().parents[1]


def settings(tmp_path):
    return isolated(load_settings(ROOT / "harness.yaml"), tmp_path)


def test_hello_workflow(tmp_path):
    server = FakeServer([reply('{"greeting": "Hi Ana!", "fun_fact": "Octopuses have 3 hearts."}')])
    result = run_workflow(
        settings(tmp_path), "hello", args={"name": "Ana"}, dry_run=True,
        transport=server.transport,
    )
    assert "3 hearts" in result.output
    assert "Ana" in server.requests[0]["messages"][0]["content"]  # prompt variable filled
    assert list((tmp_path / "outbox" / "hello").glob("*/message.md"))  # dry run: not sent


def test_helper_agent_uses_project_tool(tmp_path):
    server = FakeServer([
        reply(tool_calls=[call("word_count", {"text": "the quick brown fox"})]),
        reply("4 words."),
    ])
    agent = build_agent(settings(tmp_path), "helper", transport=server.transport)
    assert agent.run("How many words in 'the quick brown fox'?").output == "4 words."
    assert server.requests[1]["messages"][-1]["content"] == "4"
'''
