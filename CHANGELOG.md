# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Model client for any OpenAI-compatible endpoint, with retries, tool-call parsing and schema-constrained JSON output (`LLMClient.structured`) that validates and retries.
- Agent loop with a step budget, a forced final answer at the limit, error reporting back to the model, and tool output truncation.
- Tool registry that turns typed Python functions into tools, with read/write/external permission tiers and per-agent approval policies.
- Built-in tools: `current_time`, `calculate`, `list_files`, `read_file`, `write_file` (sandboxed to the agent's workspace).
- SQLite tracing of every run, model call and tool call.
- YAML agent specs, model roles in `harness.yaml`, and a llama-swap template for two GPUs.
- CLI: `ping`, `smoke`, `agents`, `run`, `runs`, `show`.
- Projects: `harness init PATH` creates a new project that builds on the harness. The project gets its own tools, workflows, prompts, agents and offline tests, installs the harness in editable mode, and inherits model roles from the harness config.
- Project plugins in `harness.yaml`: `toolkits:` (modules with `tools = Registry()`), `workflows:` (`module:function`) and `python_path:`.
- `extends:` in `harness.yaml`: inherit endpoints, roles, notify and limits from a base config, so models are configured once per machine.
- Workflows: `harness workflow NAME [key=value ...] [--dry-run]` runs a function that takes a `WorkflowContext`. The context provides traced model clients per role, prompt files with `{{ var }}` filling, a cache for costly fetches, batch processing with progress, ETA and abort rules, Telegram delivery, and delegation to agents.
- Telegram delivery (`ctx.notify.telegram`, `harness notify`): text, documents and photos; captions over 1024 characters move to follow-up messages and text over 4096 characters is split. `--dry-run` writes to an outbox instead, the bot token never appears in errors, and every send is traced.
- The project's `.env` is loaded automatically; variables already set in the environment win.
- `harness.testing`: a scripted fake model endpoint plus `isolated()` settings, so projects can test agents and workflows offline.

### Changed
- `inference/llama-swap.yaml` now points at this machine's llama.cpp b11429 build and `D:/llama-models`, with the binary and models folder set in two macros.
- The `fast` role turns thinking off (`chat_template_kwargs: {enable_thinking: false}`). Its smoke-test chat went from 7.6 s to 0.45 s.
- `harness smoke` gives thinking models 4096 tokens.

### Fixed
- `LLMClient.structured` no longer retries when the model hits `max_tokens` before finishing the JSON. That usually means hidden reasoning used up the budget, so it now raises an error that says so and suggests the fix.
