# Devlog

Dated entries on how and why the project changed. Decisions get an ADR in [adr/](adr/).

## 2026-12-03: Scaffold the harness core

Built phases 1–2 of [spec 0001](specs/0001-harness-core.md): model client, agent loop, tool registry, SQLite tracing, YAML agent specs, CLI, and a llama-swap template.

- **Thin core instead of a framework** ([ADR 0001](adr/0001-thin-python-core.md)). About 1,250 lines including docstrings, with three runtime dependencies (httpx, pydantic, pyyaml).
- **Split modes from measurements, not assumptions** ([ADR 0002](adr/0002-dual-gpu-split-modes.md)). The first design avoided tensor parallelism because GPU1 sits on a PCIe 4.0 x2 chipset link. The eval-dual-GPU benchmarks showed llama.cpp `--split-mode tensor` still wins decode by 50–70% on dense models, because decode is latency-bound and moves only ~170–350 MB/s per GPU. Layer split still wins prefill, so the config has two roles over the same weights: `main` (tensor) and `batch` (layer).
- **Errors go back to the model.** Unknown tools, invalid JSON arguments, validation failures, exceptions and denials all come back as tool results the model can react to, instead of aborting the run. Small local models often recover on the next step.
- **Tests need no GPU.** `httpx.MockTransport` scripts endpoint responses, so the loop, approvals, retries and structured output are all tested offline (31 tests).

Not yet verified against a live llama-swap. The first step on real hardware is `harness smoke --role main`.
