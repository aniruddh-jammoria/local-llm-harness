# Spec 0001: Harness core

- Status: phases 1–2 scaffolded (2026-12-03)

## Problem

I want agents for personal finance, newsletter creation and other recurring jobs. They should run on my own hardware, so the data never leaves the machine. Each one-off script ends up rebuilding the same plumbing: a model client, retries, JSON parsing, tool calling, logging. Each script is also tied to one model or provider.

## Target user

Me: a single developer on one Windows machine with 2× RTX 5060 Ti (32 GB VRAM) and 32 GB RAM, running jobs on demand or on a schedule.

## Goals

1. **Model agnostic.** Any OpenAI-compatible endpoint works. Agents request a role, not a model.
2. **General purpose.** A new agent is a YAML spec, a prompt and tools. The core does not change.
3. **Reliable with small models.** Constrained JSON, validated output, errors fed back to the model, narrow toolsets.
4. **Safe by default.** Tools have permission tiers. Writes and external actions need approval. File tools are sandboxed to a workspace.
5. **Observable.** Every model call and tool call is traced and can be replayed.

## Non-goals

- Multi-user serving, a web UI, or distributed execution.
- Autonomous long-horizon planning. Fixed workflows are preferred where the steps are known.
- Fine-tuning or training.

## Design principles

1. One wire protocol: OpenAI Chat Completions.
2. Workflows by default. Use the agent loop only where the next step depends on results.
3. Constrain output (grammar or JSON schema), then validate with Pydantic and retry.
4. Tools are the extension point. Give each agent 3–8 tools. MCP comes later so tools can be shared with other clients.
5. Treat context as a budget: truncate tool output and pass references instead of whole files.
6. Code does the arithmetic and the model does the judgment. Rules come first and the LLM handles what remains.
7. Tiered permissions with a human approval step.
8. Trace everything.
9. Every agent gets an eval set before its model is swapped.

## Architecture

| Layer | Module | Status |
|---|---|---|
| Inference | llama-swap → llama-server (`inference/llama-swap.yaml`) | template |
| Model client | `llm.py`: chat, structured, retries | done |
| Tools | `tools.py` registry + `toolkit/` | done (MCP: planned) |
| Runtime | `agent.py` loop, `runtime.py` wiring | done |
| Specs | `spec.py`, `agents/*.yaml`, `prompts/` | done |
| Tracing | `trace.py` (SQLite) | done |
| Workflows | `workflow.py`: WorkflowContext, batch, cache | done |
| Projects | `plugins.py`, `scaffold.py` (`harness init`), `extends:` | done ([ADR 0003](../adr/0003-projects-build-on-the-harness.md)) |
| Delivery | `notify.py` (Telegram, dry-run outbox) | done |
| Interfaces | `cli.py` | done (Telegram approvals: planned) |
| Memory | SQLite state + sqlite-vec retrieval | planned |
| Evals | per-agent reference sets | planned |

## Key flows

- **Agent run:** `harness run AGENT TASK` → load the spec → resolve the role → loop: model → tool calls (approval check) → results → … → final answer, or a forced answer at `max_steps`. Everything is traced under one run id.
- **Workflow:** Python code calls `client(settings, role).structured(...)` inside `tracer.run(...)`.
- **Smoke test:** `harness smoke --role R` checks chat, tool calling and JSON-schema output against a live endpoint.

## Phases

1. Inference: llama-swap plus roles. Pass `harness smoke` on each role.
2. Core library. **Scaffolded.**
3. Port the newsletter pipeline onto the core, as a workflow using the `batch` and `fast` roles.
4. Finance agent:
   - Import CSV/OFX statements into SQLite.
   - Categorize with rules first, then the `fast` role for the rest.
   - Produce a monthly report.
   - Add a question-answering agent with a read-only SQL tool.
5. MCP tool sources, Telegram approvals, eval sets, memory.

## Success criteria

- `harness smoke` passes on `main`, `batch` and `fast` against local llama-swap.
- The newsletter pipeline runs on the core with no provider-specific code of its own.
- Adding a new agent takes only a spec, a prompt and tools: no core edits.

## Open questions

- Is `--parallel N` with tensor split worth it when several agents run at once? It needs a benchmark.
- MCP client: stdio servers only, or HTTP too?
- Where approvals happen when jobs run under Task Scheduler with no terminal (Telegram?).
