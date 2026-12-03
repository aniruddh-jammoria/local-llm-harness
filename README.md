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
| `harness ping` | Checks each endpoint and lists its models |
| `harness smoke --role ROLE` | Tests plain chat, a tool call and schema-constrained JSON on one role, with llama-server speed stats |
| `harness agents` | Lists agents and available tools |
| `harness run AGENT TASK [--yes]` | Runs an agent; `--yes` approves every `ask`-tier tool call |
| `harness runs` / `harness show RUN_ID` | Lists recent runs / replays one run's model and tool calls from the trace database |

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

When the steps are fixed (fetch, then summarize, then render), skip the agent loop and call the model directly. You still get tracing and validated output:

```python
from pydantic import BaseModel
from harness import Tracer, load_settings
from harness.runtime import client

class Summary(BaseModel):
    title: str
    summary: str

settings = load_settings()
tracer = Tracer(settings.trace_db)
with client(settings, "batch", tracer=tracer) as llm, tracer.run("summarize", "weekly"):
    s = llm.structured([{"role": "user", "content": article_text}], Summary)
```

## Configuration

- `harness.yaml`: endpoints, model **roles** (`main`, `batch`, `fast`), paths and limits. Agents name a role, never a model.
- `inference/llama-swap.yaml`: the llama-server command for each local model, including GPU split mode. Tensor split is used for decode-heavy work and layer split for prefill-heavy work (see [ADR 0002](docs/adr/0002-dual-gpu-split-modes.md)).
- API keys for cloud endpoints are read from the environment variable named by `api_key_env`. They are never stored in config.
- Run traces go to `data/traces.db` (SQLite). Agent files go to `workspace/<agent>/`.

## Project docs

- [CHANGELOG.md](CHANGELOG.md): what changed
- [docs/DEVLOG.md](docs/DEVLOG.md): how and why
- [docs/specs/0001-harness-core.md](docs/specs/0001-harness-core.md): design principles and architecture
- [docs/adr/](docs/adr/): decisions

## License

MIT, see [LICENSE](LICENSE).
