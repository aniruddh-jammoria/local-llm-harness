# local-llm-harness
General-purpose, model-agnostic agent harness for local LLM inference over OpenAI-compatible endpoints.

## Commands
- setup: `python -m venv .venv; .\.venv\Scripts\pip install -e ".[dev]"`
- run: `.\.venv\Scripts\harness run assistant "<task>"` (needs an endpoint; check with `harness ping` / `harness smoke`)
- test: `.\.venv\Scripts\python -m pytest -q` (no GPU or server needed; tests use a scripted fake endpoint)
- lint: `.\.venv\Scripts\ruff check src tests`

## Layout
- `src/harness/`: llm.py (client), agent.py (loop), tools.py (registry), trace.py (SQLite), spec.py (agent YAML), config.py (harness.yaml, extends, .env), runtime.py (wiring), workflow.py (WorkflowContext, batch, cache), notify.py (Telegram), plugins.py (project toolkits/workflows), scaffold.py (`harness init` templates), testing.py (fakes for projects), cli.py
- `src/harness/toolkit/`: built-in tools; `build_registry(settings)` adds project toolkits
- `agents/*.yaml` + `prompts/*.md`: agent definitions; `inference/`: llama-swap config
- Projects (e.g. D:/Projects/weekly-finance) install this repo editable; `harness/__init__.py` exports are their API: keep them stable

## Conventions
- Agents name a model *role* (main/batch/fast), never a model; models live in harness.yaml.
- Arithmetic goes through tools, never the model. Side-effecting tools get Tier.WRITE or Tier.EXTERNAL.
- Prefer a workflow (fixed steps + `LLMClient.structured`) over an agent loop unless steps depend on results.
- After completing a feature or notable change, update CHANGELOG.md ([Unreleased]) and add a docs/DEVLOG.md entry; write an ADR in docs/adr/ for significant decisions.
- New features start with a spec in docs/specs/ (use the spec skill).
