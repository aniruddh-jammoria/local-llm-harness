# ADR 0003: Projects are separate repos that install the harness and plug in through config

- Status: accepted
- Date: 2026-12-03

## Context

The harness should serve every local-LLM job (weekly finance, the research newsletter, more later). An improvement made once, such as better retries, Telegram delivery, batching or a new model, should reach all of them. Each job has its own code, prompts and private data.

## Decision

- **A project is its own repo**, created with `harness init`. It holds only project-specific things: tools, workflows, prompts, agent specs, eval cases and data.
- **The harness is a dependency.** Install it editable (`-e <checkout>` in `requirements.txt`) while both are changing, then pin a git tag once a project is stable.
- **Project code plugs in through `harness.yaml`**: `toolkits:` (modules with `tools = Registry()`), `workflows:` (`module:function`) and `python_path:`. The harness CLI (`workflow`, `run`, `show`, `notify`) works in any project folder, so projects contain no CLI or wiring code.
- **Model setup is machine-wide.** A project's config `extends:` the harness's `harness.yaml` and inherits `endpoints`, `roles`, `notify` and `limits`. Paths and plugins are never inherited. Changing a model is one edit in the harness config or in `inference/llama-swap.yaml`.
- **The public interface is what `harness/__init__.py` exports**, plus `harness.testing` and `harness.runtime`. Projects should import nothing else.

## Consequences

- Finance code and data stay in a private repo, and the harness can be shared.
- A harness change can break a project. The safeguards: each project's offline tests (`harness.testing`), and pinning a version once the project matters.
- The rule for deciding where code goes: if a second project would want it, it belongs in the harness.
- Workflows share one llama-swap. Two scheduled jobs running at once will make it swap models back and forth, so stagger their schedules.
