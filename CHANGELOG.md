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
