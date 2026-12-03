# local-llm-harness
General-purpose, model-agnostic agent harness for local LLM inference over OpenAI-compatible endpoints.

## Commands
- setup: `python -m venv .venv; .\.venv\Scripts\pip install -e ".[dev]"`
- run: `.\.venv\Scripts\harness run assistant "<task>"` (needs an endpoint; check with `harness ping` / `harness smoke`)
- test: `.\.venv\Scripts\python -m pytest -q` (no GPU or server needed; tests use a scripted fake endpoint)
- lint: `.\.venv\Scripts\ruff check src tests`

## Layout
- `src/harness/`: llm.py (client), agent.py (loop), tools.py (registry), trace.py (SQLite), spec.py (agent YAML), config.py (harness.yaml), runtime.py (wiring), cli.py
- `src/harness/toolkit/`: tool collections, one module per domain, each with `tools = Registry()`
- `agents/*.yaml` + `prompts/*.md`: agent definitions; `inference/`: llama-swap config

## Conventions
- Agents name a model *role* (main/batch/fast), never a model; models live in harness.yaml.
- Arithmetic goes through tools, never the model. Side-effecting tools get Tier.WRITE or Tier.EXTERNAL.
- Prefer a workflow (fixed steps + `LLMClient.structured`) over an agent loop unless steps depend on results.
- After completing a feature or notable change, update CHANGELOG.md ([Unreleased]) and add a docs/DEVLOG.md entry; write an ADR in docs/adr/ for significant decisions.
- New features start with a spec in docs/specs/ (use the spec skill).
