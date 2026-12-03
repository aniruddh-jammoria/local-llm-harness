# ADR 0001: A thin Python core instead of an agent framework

- Status: accepted
- Date: 2026-12-03

## Context

The harness has to host very different jobs (personal finance, newsletter generation, more later), run on local ~10–30B models, and stay model-agnostic. The existing newsletter pipeline is Python, already has a provider-agnostic `llm.py`, and already uses llama.cpp in local mode.

The options were an agent framework (LangGraph, CrewAI, OpenAI Agents SDK, Pydantic AI, smolagents) or a small core written for this project.

## Decision

Write a small core in Python, about 1,250 lines including docstrings: an OpenAI-compatible client, an agent loop, a tool registry, SQLite tracing and YAML specs. Use Pydantic for schemas and validation and httpx for HTTP. Treat OpenAI Chat Completions as the one wire protocol.

## Consequences

- Every prompt the model sees is visible in one file. With small local models, most failures come from what the model was sent, so this matters more than features.
- Any OpenAI-compatible server works, and a cloud fallback is just config.
- No framework abstractions to work around when a local model's tool calling is imperfect.
- We maintain the loop, retries and tracing ourselves. Features like MCP, memory and parallel tool calls have to be built when needed.
- The newsletter pipeline can move onto this core and drop its own `llm.py` and `llama_server.py`.
