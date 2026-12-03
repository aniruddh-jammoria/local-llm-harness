# local-llm-harness

A general-purpose, model-agnostic agent harness that runs agents and LLM workflows on local inference.

Personal finance, newsletter generation and similar jobs handle data that should stay on your own machine. They also need more than a chat window: tools, structured output, approvals before anything risky, and a record of what the model actually did. This harness provides those pieces once, so each new agent is just a YAML spec, a prompt and a few tools. It talks to any OpenAI-compatible endpoint. It is set up for llama.cpp (through llama-swap) on two GPUs, but the same agent can run against vLLM, Ollama or a cloud API by editing config.

<!-- TODO: demo (terminal recording of `harness run assistant ...` and `harness show`) -->

## Quick start

Requires Python 3.11+ and an OpenAI-compatible server.

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"

# Start local inference (edit the model paths in inference/llama-swap.yaml first)
llama-swap --config inference/llama-swap.yaml --listen 127.0.0.1:8080

.\.venv\Scripts\harness ping            # is the endpoint up, which models does it serve?
.\.venv\Scripts\harness smoke --role main   # chat, tool calling and JSON output all work?
.\.venv\Scripts\harness run assistant "How many days until 1 April 2027? Show the math."
```

## Usage

| Command | What it does |
|---|---|
| `harness init PATH` | Creates a new project that builds on the harness (see below) |
| `harness ping` | Checks each endpoint and lists its models |
| `harness smoke --role ROLE` | Tests plain chat, a tool call and schema-constrained JSON on one role, with llama-server speed stats |
| `harness agents` | Lists agents, workflows and tools |
| `harness run AGENT TASK [--yes]` | Runs an agent; `--yes` approves every `ask`-tier tool call |
| `harness workflow NAME [k=v ...] [--dry-run]` | Runs a workflow; `--dry-run` writes notifications to `data/outbox/` instead of sending |
| `harness notify [TEXT] [--file F] [--dry-run]` | Sends a Telegram message, to check the setup |
| `harness runs` / `harness show RUN_ID` | Lists recent runs / replays one run's model and tool calls from the trace database |

### Build a project on the harness

Each job (weekly finance, the research newsletter, ...) is its own repo that installs the harness and contains only its own code:

```powershell
harness init D:\Projects\weekly-finance
```

This creates a `harness.yaml` that `extends:` this repo's config, so model roles are defined once per machine. It also creates `src/<package>/tools.py` and `workflows.py`, prompts, an example agent, offline tests, and a `requirements.txt` that installs the harness in editable mode, so harness improvements reach every project immediately. See [ADR 0003](docs/adr/0003-projects-build-on-the-harness.md).

### Add an agent

Create `agents/<name>.yaml` and a prompt in `prompts/`:

```yaml
name: budget
description: Answers questions about my spending.
model: main                       # a role from harness.yaml
prompt: budget.md
tools: [calculate, read_file]
max_steps: 12
approval: {read: allow, write: ask, external: deny}
```

### Add a tool

Write a typed Python function in a module under `src/harness/toolkit/` and register it. The schema comes from the type hints, and the descriptions come from the docstring. A `ctx` parameter receives the agent's workspace and is hidden from the model.

```python
from ..tools import Registry, Tier, ToolContext

tools = Registry()

@tools.tool(tier=Tier.WRITE)
def save_note(ctx: ToolContext, title: str, body: str) -> str:
    """Save a note to the workspace.

    Args:
        title: Short title, used as the file name.
        body: Note text in Markdown.
    """
    ...
```

### Write a workflow

When the steps are fixed (fetch, then summarize, then render), write a workflow instead of an agent: a function that takes a `WorkflowContext`, registered under `workflows:` in `harness.yaml`. Run it with `harness workflow NAME`.

```python
from pydantic import BaseModel
from harness import WorkflowContext

class Summary(BaseModel):
    title: str
    summary: str

def weekly(ctx: WorkflowContext) -> str:
    articles = ctx.cached("search", lambda: search(ctx.args["topic"]), params=ctx.args)
    system = ctx.prompt("summarize.md", words=120)        # fills {{ words }}
    summaries = ctx.batch(                                 # progress, ETA, abort rules
        articles,
        lambda a: ctx.llm("batch").structured(
            [{"role": "system", "content": system}, {"role": "user", "content": a["text"]}],
            Summary,
        ),
        label="summarize",
    )
    pdf = render(summaries.succeeded)
    ctx.notify.telegram(file=pdf, caption=f"{len(summaries.succeeded)} articles")
    return "sent"
```

Every model call, tool call and notification is traced under one run (`harness show`). Test workflows offline with `harness.testing.FakeServer`.

## Configuration

- `harness.yaml`: endpoints, model **roles** (`main`, `batch`, `fast`), paths and limits. Agents name a role, never a model.
- `inference/llama-swap.yaml`: the llama-server command for each local model, including GPU split mode. Tensor split is used for decode-heavy work and layer split for prefill-heavy work (see [ADR 0002](docs/adr/0002-dual-gpu-split-modes.md)).
- API keys for cloud endpoints are read from the environment variable named by `api_key_env`. They are never stored in config. A `.env` next to `harness.yaml` is loaded automatically.
- Telegram: set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (the variable names can be changed under `notify.telegram`).
- Run traces go to `data/traces.db` (SQLite). Agent and workflow files go to `workspace/<name>/`, caches to `data/cache/`, and dry-run notifications to `data/outbox/`.

## Project docs

- [CHANGELOG.md](CHANGELOG.md): what changed
- [docs/DEVLOG.md](docs/DEVLOG.md): how and why
- [docs/specs/0001-harness-core.md](docs/specs/0001-harness-core.md): design principles and architecture
- [docs/adr/](docs/adr/): decisions

## License

MIT, see [LICENSE](LICENSE).
