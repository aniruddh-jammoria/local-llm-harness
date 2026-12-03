# Devlog

Dated entries on how and why the project changed. Decisions get an ADR in [adr/](adr/).

## 2026-12-03: Scaffold the harness core

Built phases 1–2 of [spec 0001](specs/0001-harness-core.md): model client, agent loop, tool registry, SQLite tracing, YAML agent specs, CLI, and a llama-swap template.

- **Thin core instead of a framework** ([ADR 0001](adr/0001-thin-python-core.md)). About 1,250 lines including docstrings, with three runtime dependencies (httpx, pydantic, pyyaml).
- **Split modes from measurements, not assumptions** ([ADR 0002](adr/0002-dual-gpu-split-modes.md)). The first design avoided tensor parallelism because GPU1 sits on a PCIe 4.0 x2 chipset link. The eval-dual-GPU benchmarks showed llama.cpp `--split-mode tensor` still wins decode by 50–70% on dense models, because decode is latency-bound and moves only ~170–350 MB/s per GPU. Layer split still wins prefill, so the config has two roles over the same weights: `main` (tensor) and `batch` (layer).
- **Errors go back to the model.** Unknown tools, invalid JSON arguments, validation failures, exceptions and denials all come back as tool results the model can react to, instead of aborting the run. Small local models often recover on the next step.
- **Tests need no GPU.** `httpx.MockTransport` scripts endpoint responses, so the loop, approvals, retries and structured output are all tested offline (31 tests).

Not yet verified against a live llama-swap. The first step on real hardware is `harness smoke --role main`.

## 2026-12-03: Projects, workflows and notifications

Made the harness a platform that other projects build on ([ADR 0003](adr/0003-projects-build-on-the-harness.md)). The first project, `weekly-finance`, was created with `harness init`. Its generated tests pass, and its CLI lists its own tools next to the built-in ones.

Several features come from what the research-newsletter pipeline had to learn on its own:

- **Telegram limits.** Captions max out at 1024 characters and messages at 4096. Overflowing captions become follow-up messages instead of failing the send, and long text is split at paragraph breaks.
- **Batch abort rules** (`ctx.batch`). Three failures in a row mean the model is down, not that the items are hard, so the run stops instead of publishing something near-empty. More than 50% failures overall also aborts. Each item gets a progress line with an ETA, because slow local runs otherwise look hung.
- **Caching costly fetches** (`ctx.cached`). A rerun after a late failure doesn't pay for the Exa search again.
- **Dry run** (`--dry-run`) replaces the newsletter's `--test` mode. Output goes to `data/outbox/` instead of Telegram.
- **Reasoning tokens.** The generated workflow sets `max_tokens` with room for hidden thinking tokens, a lesson from `summarize.py`.
- **`.env` loading.**

The newsletter's `llama_server.py` (starting and stopping llama-server, cleaning up orphaned processes) has no counterpart here. llama-swap runs as one long-lived service for every project.

Bugs the new tests caught before they shipped:

- `ctx.prompt(name, **vars)` collided with the most common prompt variable, `name`. The file argument is now positional-only.
- The scaffold filled `{{name}}` inside the prompt templates it was writing. Prompt variables in templates now use the `{{ var }}` form, which the scaffold doesn't touch.

Still to do: the newsletter's agent-memory file injection, cost tracking for cloud roles, and Telegram approvals for unattended runs.

## 2026-12-04: First run on real hardware

Installed llama-swap v278 at `D:\llama-swap` (the SHA-256 matched the release checksums) in front of llama.cpp b11429. `harness smoke` passes on all three roles:

| Role | Model / split | Chat | Tool call | JSON | Decode (short answers) |
|---|---|---|---|---|---|
| fast | Qwen3.5 9B Q4_K_M, tensor | pass | pass | pass | ~83–100 tok/s |
| main | Qwen3.6 27B Q4_K_M, tensor | pass | pass | pass | 30.6 tok/s |
| batch | Qwen3.6 27B Q4_K_M, layer | pass | pass | pass | 14.9 tok/s |

- **Reasoning used up the token budget.** The first `fast` run failed JSON output: Qwen spent all 1,024 `max_tokens` thinking (`finish_reason: length`, empty content). This is the same lesson as the newsletter's `summarize.py`. The fix has three parts: thinking is off for the `fast` role, `structured()` fails fast with an explanation instead of retrying pointlessly, and the smoke test allows 4,096 tokens.
- **Decode is below the benchmark.** eval-dual-GPU measured 37.7 tok/s (tensor) and 23.0 tok/s (layer) at 8k context. Here it was 30.6 and 14.9 at 32k context, with GPU0 also driving the display (~3.3 GB in use before loading; 15.0 of 16.3 GB after). Smoke-test answers are too short for a reliable number. Benchmark with real workloads before tuning.
- **GPU0 memory is tight** with the 27B at 32k context. Larger contexts or models need either a smaller context or moving the display off GPU0.
