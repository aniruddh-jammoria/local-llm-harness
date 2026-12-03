"""Workflows: fixed pipelines written as plain Python, run by the harness.

A workflow is a function `def run(ctx: WorkflowContext) -> str | dict | None`,
registered in the project's harness.yaml under `workflows:`. The context provides
everything a pipeline needs, already wired to config and tracing:

    llm = ctx.llm("fast")                       # traced client for a model role
    system = ctx.prompt("categorize.md", n=10)  # prompts/ file, {{var}} substitution
    data = ctx.cached("search", fetch, params={...})  # reuse costly fetches on rerun
    out = ctx.batch(items, fn, label="summarize")     # progress, ETA, abort rules
    ctx.notify.telegram(text, file=pdf)         # dry-run aware delivery
    ctx.agent("budget").run("why is dining up?")  # hand a sub-task to an agent
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import httpx

from .agent import Agent, Approver
from .config import Settings
from .llm import LLMClient
from .notify import Notifier
from .plugins import resolve_workflow
from .trace import Tracer

ItemT = TypeVar("ItemT")
ResultT = TypeVar("ResultT")

_VARIABLE = re.compile(r"\{\{\s*(\w+)\s*\}\}")
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


class BatchAborted(RuntimeError):
    """Too many items failed: the model or a dependency is probably down."""


@dataclass
class BatchResult(Generic[ItemT, ResultT]):
    items: list[ItemT]
    results: list[ResultT | None]  # aligned with items; None where the item failed
    errors: dict[int, str]  # item index -> error message
    elapsed_s: float

    @property
    def succeeded(self) -> list[tuple[ItemT, ResultT]]:
        return [
            (item, result)  # type: ignore[misc]
            for i, (item, result) in enumerate(zip(self.items, self.results, strict=True))
            if i not in self.errors
        ]


@dataclass
class WorkflowResult:
    name: str
    run_id: str
    output: Any


class WorkflowContext:
    def __init__(
        self,
        settings: Settings,
        name: str,
        *,
        tracer: Tracer,
        run_id: str,
        args: dict[str, str] | None = None,
        dry_run: bool = False,
        transport: httpx.BaseTransport | None = None,
        notify_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.name = name
        self.tracer = tracer
        self.run_id = run_id
        self.args = dict(args or {})
        self.dry_run = dry_run
        self.workspace = settings.workspace_dir / name
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.notify = Notifier(
            settings.telegram,
            outbox=settings.outbox_dir / name,
            dry_run=dry_run,
            tracer=tracer,
            transport=notify_transport,
        )
        self._transport = transport
        self._clients: dict[str, LLMClient] = {}

    def llm(self, role: str = "main") -> LLMClient:
        """A traced client for a model role. Reused within the run; closed at the end."""
        if role not in self._clients:
            self._clients[role] = LLMClient(
                self.settings.role(role), tracer=self.tracer, transport=self._transport
            )
        return self._clients[role]

    def prompt(self, file: str, /, **variables: Any) -> str:
        """Load prompts/<file> (".md" assumed) and fill {{variables}}."""
        path = self.settings.prompts_dir / file
        if not path.suffix:
            path = path.with_suffix(".md")
        text = path.read_text(encoding="utf-8")

        def fill(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in variables:
                raise KeyError(f"prompt {file!r} needs variable {key!r}")
            return str(variables[key])

        return _VARIABLE.sub(fill, text)

    def cached(
        self,
        key: str,
        fetch: Callable[[], Any],
        *,
        params: dict[str, Any] | None = None,
        max_age_hours: float = 24,
    ) -> Any:
        """Return fetch()'s result, reusing a stored copy for the same key and params.

        For costly or slow calls (paid search APIs, scraping): if a later step fails,
        rerunning the workflow does not pay for them again. The value must be
        JSON-serializable, and comes back as parsed JSON either way.
        """
        params = params or {}
        digest = hashlib.sha256(
            json.dumps(params, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        path = self.settings.cache_dir / self.name / f"{_UNSAFE_NAME.sub('_', key)}_{digest}.json"
        if path.is_file():
            entry = json.loads(path.read_text(encoding="utf-8"))
            age_hours = (time.time() - entry["saved_at"]) / 3600
            if age_hours <= max_age_hours:
                self.log(f"cache hit: {key} (saved {age_hours:.1f} h ago)")
                return entry["value"]
        value = json.loads(json.dumps(fetch(), default=str))
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"saved_at": time.time(), "key": key, "params": params, "value": value}
        path.write_text(json.dumps(entry, ensure_ascii=False, default=str), encoding="utf-8")
        return value

    def batch(
        self,
        items: Iterable[ItemT],
        fn: Callable[[ItemT], ResultT],
        *,
        label: str = "batch",
        describe: Callable[[ItemT], str] | None = None,
        max_consecutive_errors: int = 3,
        max_failed_fraction: float = 0.5,
    ) -> BatchResult[ItemT, ResultT]:
        """Apply fn to each item with a progress line per item and an ETA.

        A failing item is recorded and skipped. But several failures in a row means
        the model is down, not that the items are hard, and a high overall failure
        rate means the output would be mostly empty: both abort with BatchAborted.
        """
        items = list(items)
        total = len(items)
        results: list[ResultT | None] = [None] * total
        errors: dict[int, str] = {}
        consecutive = 0
        start = time.perf_counter()
        self.log(f"[{label}] {total} items")
        for i, item in enumerate(items):
            item_start = time.perf_counter()
            try:
                results[i] = fn(item)
                consecutive, status = 0, "ok"
            except Exception as e:  # recorded; the abort rules below decide
                errors[i] = f"{type(e).__name__}: {e}"
                consecutive, status = consecutive + 1, "FAILED"
            done = i + 1
            elapsed = time.perf_counter() - start
            eta = elapsed / done * (total - done)
            what = describe(item)[:50] if describe else ""
            self.log(
                f"[{label}] {done:>4}/{total} {status:<6} {time.perf_counter() - item_start:6.1f}s"
                f"  eta {_duration(eta):>7}  {what}"
            )
            if status == "FAILED":
                self.log(f"    {errors[i][:300]}")
            if consecutive >= max_consecutive_errors:
                raise BatchAborted(
                    f"[{label}] {consecutive} items failed in a row (last: {errors[i]}); "
                    "the model or a dependency is probably down"
                )
        elapsed = time.perf_counter() - start
        if total and len(errors) / total > max_failed_fraction:
            raise BatchAborted(f"[{label}] {len(errors)} of {total} items failed")
        self.log(f"[{label}] done: {total - len(errors)}/{total} ok in {_duration(elapsed)}")
        return BatchResult(items, results, errors, elapsed)

    def agent(self, name: str, *, approver: Approver | None = None) -> Agent:
        """Build one of the project's agents (agents/<name>.yaml) to delegate a sub-task."""
        from .runtime import build_agent  # avoid an import cycle

        return build_agent(self.settings, name, approver=approver, transport=self._transport)

    def log(self, message: str) -> None:
        print(f"[{self.name}] {message}", file=sys.stderr, flush=True)

    def close(self) -> None:
        for client in self._clients.values():
            client.close()
        self._clients.clear()


def run_workflow(
    settings: Settings,
    name: str,
    *,
    args: dict[str, str] | None = None,
    dry_run: bool = False,
    transport: httpx.BaseTransport | None = None,
    notify_transport: httpx.BaseTransport | None = None,
) -> WorkflowResult:
    """Run a registered workflow as one traced run."""
    fn = resolve_workflow(settings, name)
    tracer = Tracer(settings.trace_db)
    task = json.dumps({"args": args or {}, "dry_run": dry_run})
    with tracer.run(f"workflow:{name}", task) as run:
        ctx = WorkflowContext(
            settings,
            name,
            tracer=tracer,
            run_id=run.id,
            args=args,
            dry_run=dry_run,
            transport=transport,
            notify_transport=notify_transport,
        )
        try:
            output = fn(ctx)
        finally:
            ctx.close()
        if output is not None and not isinstance(output, str):
            run.output = json.dumps(output, ensure_ascii=False, default=str)
        else:
            run.output = output
        return WorkflowResult(name, run.id, output)


def _duration(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02}:{secs:02}" if hours else f"{minutes}:{secs:02}"
