"""SQLite tracing: every run, model call and tool call, for debugging, replay and evals."""

from __future__ import annotations

import contextvars
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    agent TEXT,
    task TEXT,
    started_at TEXT,
    ended_at TEXT,
    status TEXT,
    output TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    ts TEXT,
    role TEXT,
    model TEXT,
    request TEXT,
    response TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    latency_ms REAL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    ts TEXT,
    name TEXT,
    tier TEXT,
    arguments TEXT,
    result TEXT,
    approved INTEGER,
    latency_ms REAL,
    is_error INTEGER
);
CREATE INDEX IF NOT EXISTS idx_llm_run ON llm_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_tool_run ON tool_calls(run_id);
"""

# The run that model/tool calls belong to; None for calls made outside a run.
_current_run: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "harness_run_id", default=None
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class RunHandle:
    def __init__(self, run_id: str) -> None:
        self.id = run_id
        self.output: str | None = None
        self.status = "ok"


class Tracer:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def run(self, agent: str, task: str) -> Iterator[RunHandle]:
        """Group every call made inside the block under one run id."""
        handle = RunHandle(uuid.uuid4().hex[:12])
        with self._conn() as c:
            c.execute(
                "INSERT INTO runs (id, agent, task, started_at, status) VALUES (?, ?, ?, ?, ?)",
                (handle.id, agent, task, _now(), "running"),
            )
        token = _current_run.set(handle.id)
        error = None
        try:
            yield handle
        except BaseException as e:
            handle.status = "interrupted" if isinstance(e, KeyboardInterrupt) else "error"
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            _current_run.reset(token)
            with self._conn() as c:
                c.execute(
                    "UPDATE runs SET ended_at = ?, status = ?, output = ?, error = ? WHERE id = ?",
                    (_now(), handle.status, handle.output, error, handle.id),
                )

    def log_llm(
        self,
        *,
        role: str,
        model: str,
        request: dict[str, Any],
        response: dict[str, Any] | None,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: float,
        error: str | None,
    ) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO llm_calls (run_id, ts, role, model, request, response, prompt_tokens,"
                " completion_tokens, latency_ms, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _current_run.get(),
                    _now(),
                    role,
                    model,
                    json.dumps(request, ensure_ascii=False),
                    json.dumps(response, ensure_ascii=False) if response is not None else None,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    error,
                ),
            )

    def log_tool(
        self,
        *,
        name: str,
        tier: str | None,
        arguments: str,
        result: str,
        approved: bool | None,
        latency_ms: float,
        is_error: bool,
    ) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO tool_calls (run_id, ts, name, tier, arguments, result, approved,"
                " latency_ms, is_error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _current_run.get(),
                    _now(),
                    name,
                    tier,
                    arguments,
                    result,
                    None if approved is None else int(approved),
                    latency_ms,
                    int(is_error),
                ),
            )

    # -- queries ----------------------------------------------------------------------

    def recent_runs(self, limit: int = 20) -> list[sqlite3.Row]:
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()

    def run_detail(
        self, run_id: str
    ) -> tuple[sqlite3.Row | None, list[sqlite3.Row], list[sqlite3.Row]]:
        """Return (run, llm_calls, tool_calls); `run_id` may be a unique prefix."""
        with self._conn() as c:
            matches = c.execute(
                "SELECT * FROM runs WHERE id LIKE ? ORDER BY started_at DESC", (run_id + "%",)
            ).fetchall()
            if len(matches) != 1:
                return None, [], []
            run = matches[0]
            llm = c.execute(
                "SELECT * FROM llm_calls WHERE run_id = ? ORDER BY id", (run["id"],)
            ).fetchall()
            tools = c.execute(
                "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY id", (run["id"],)
            ).fetchall()
            return run, llm, tools
