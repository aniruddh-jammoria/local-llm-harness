# ADR 0002: Tensor split for decode-heavy roles, layer split for prefill-heavy roles

- Status: accepted
- Date: 2026-12-03

## Context

The machine has two RTX 5060 Ti 16 GB cards. GPU0 is on PCIe 5.0 x8 from the CPU (~32 GB/s). GPU1 is on PCIe 4.0 x2 through the B650 chipset (~4 GB/s). The usual advice is to avoid tensor parallelism over a slow link. The [eval-dual-GPU](https://github.com/aniruddh-jammoria/eval-dual-GPU) benchmarks (llama.cpp, concurrency 1, 8k context) measured this machine directly:

| Model | Decode tok/s: one GPU / layer split / tensor split | Prefill tok/s: layer / tensor |
|---|---|---|
| Qwen3.5 9B Q4_K_M | 70.1 / 68.0 / **103.1** | **1196** / 803 |
| Qwen3.6 27B Q4_K_M | 10.0 (spills) / 23.0 / **37.7** | **392** / 308 |
| Gemma 4 31B Q5_K_XL | 4.4 (spills) / 17.6 / **29.2** | n/a |

Decode is latency-bound and moves only ~170–350 MB/s per GPU, so the x2 link is not the bottleneck. Prefill is link-bound, which is why layer split wins it. Tensor split gains less on mixture-of-experts models (12–16%) than on dense models.

## Decision

- `main` role (agent loops, chat, generation-heavy): `--split-mode tensor --tensor-split 1,1`.
- `batch` role (long inputs with short outputs, such as article summarization): the same weights with `--split-mode layer`.
- `fast` role (9B): tensor split.
- llama-swap serves all three on one endpoint, one model at a time.

## Consequences

- Agent loops get the fastest decode the hardware offers.
- Switching between roles reloads weights, which is slower for GPU1 over the x2 link. Workflows should group their calls by role.
- These figures were measured at concurrency 1. Serving several agents at once with `--parallel N` needs its own benchmark before changing this decision.
