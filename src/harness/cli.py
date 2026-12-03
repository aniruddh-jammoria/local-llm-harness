"""Command line for local-llm-harness and the projects built on it."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .agent import Approver, describe_call
from .config import ConfigError, Settings, load_settings
from .llm import Completion, LLMClient, LLMError
from .notify import Notifier, NotifyError
from .runtime import build_agent, client
from .spec import load_agents
from .toolkit import build_registry
from .tools import Tool
from .trace import Tracer
from .workflow import BatchAborted, run_workflow


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles choke on some model output
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(prog="harness", description=__doc__)
    parser.add_argument("--config", help="path to harness.yaml (default: ./harness.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create a new project that builds on the harness")
    p.add_argument("path", type=Path, help="folder to create (must be new or empty)")

    sub.add_parser("ping", help="check that each endpoint answers and list its models")

    p = sub.add_parser("smoke", help="test chat, tool calling and JSON output for a role")
    p.add_argument("--role", default="main")

    sub.add_parser("agents", help="list agents, workflows and tools")

    p = sub.add_parser("run", help="run an agent on a task")
    p.add_argument("agent")
    p.add_argument("task", nargs="+", help="the task; use - to read it from stdin")
    p.add_argument("-y", "--yes", action="store_true", help="approve every 'ask' tool call")

    p = sub.add_parser("workflow", help="run a workflow: harness workflow NAME [key=value ...]")
    p.add_argument("name")
    p.add_argument("params", nargs="*", metavar="key=value", help="passed to ctx.args")
    p.add_argument(
        "--dry-run", action="store_true", help="write notifications to the outbox; send nothing"
    )

    p = sub.add_parser("notify", help="send a Telegram message (checks the setup)")
    p.add_argument("text", nargs="*")
    p.add_argument("--file", type=Path, help="attach a file")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("runs", help="list recent runs")
    p.add_argument("-n", type=int, default=20)

    p = sub.add_parser("show", help="show one run's calls")
    p.add_argument("run_id", help="run id or a unique prefix")

    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            return cmd_init(args)
        settings = load_settings(args.config)
        return COMMANDS[args.command](settings, args)
    except (ConfigError, LLMError, NotifyError, BatchAborted, KeyError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


# -- commands -------------------------------------------------------------------------


def cmd_ping(settings: Settings, args: argparse.Namespace) -> int:
    ok = True
    seen: set[str] = set()
    for role in settings.roles.values():
        ep = role.endpoint
        if ep.name in seen:
            continue
        seen.add(ep.name)
        with LLMClient(role) as llm:
            try:
                models = llm.list_models()
                print(f"OK    {ep.name:<12} {ep.base_url}  models: {', '.join(models) or '(none)'}")
            except Exception as e:
                ok = False
                print(f"FAIL  {ep.name:<12} {ep.base_url}  {type(e).__name__}: {e}")
    return 0 if ok else 1


# Thinking models spend reasoning tokens from the same budget before answering.
SMOKE_MAX_TOKENS = 4096


class _City(BaseModel):
    city: str
    country: str
    population_millions: float


def cmd_smoke(settings: Settings, args: argparse.Namespace) -> int:
    role = settings.role(args.role)
    tracer = Tracer(settings.trace_db)
    print(f"smoke test: role={role.role} model={role.model} endpoint={role.endpoint.base_url}")
    results: list[bool] = []
    with client(settings, role.role, tracer=tracer) as llm, tracer.run("smoke", role.role):

        def chat() -> str:
            c = llm.chat(
                [{"role": "user", "content": "Reply with exactly one word: pong"}],
                max_tokens=SMOKE_MAX_TOKENS,
            )
            assert "pong" in (c.content or "").lower(), f"got {c.content!r}"
            return _speed(c)

        def tool_call() -> str:
            calc = build_registry().get("calculate")
            c = llm.chat(
                [{"role": "user", "content": "What is 1234 * 5678? Use the calculate tool."}],
                tools=[calc.schema()],
                max_tokens=SMOKE_MAX_TOKENS,
            )
            assert c.tool_calls, f"no tool call; content={c.content!r}"
            call = c.tool_calls[0]
            assert call.name == "calculate" and not call.parse_error, call
            result = calc.invoke(call.arguments, None)  # type: ignore[arg-type]
            assert result == "7006652", f"tool returned {result}"
            return f"calculate({call.arguments}) -> {result}; {_speed(c)}"

        def structured() -> str:
            city = llm.structured(
                [{"role": "user", "content": "The capital of Japan: city, country and "
                  "approximate population in millions."}],
                _City,
                max_tokens=SMOKE_MAX_TOKENS,
            )
            assert "tokyo" in city.city.lower(), city
            return city.model_dump_json()

        results.append(_check("chat", chat))
        if role.supports_tools:
            results.append(_check("tool call", tool_call))
        results.append(_check("structured", structured))
    return 0 if all(results) else 1


def cmd_agents(settings: Settings, args: argparse.Namespace) -> int:
    specs = load_agents(settings.agents_dir) if settings.agents_dir.is_dir() else {}
    print(f"project: {settings.name}  ({settings.root})")
    print("agents:")
    for spec in specs.values():
        print(f"  {spec.name:<16} role={spec.model:<8} tools={','.join(spec.tools) or '-'}")
        if spec.description:
            print(f"  {'':<16} {spec.description}")
    if not specs:
        print("  (none)")
    print("workflows:")
    for name, target in settings.workflows.items():
        print(f"  {name:<16} {target}")
    if not settings.workflows:
        print("  (none)")
    print("tools:")
    for tool in build_registry(settings):
        print(f"  {tool.name:<16} [{tool.tier.value}] {tool.description}")
    return 0


def cmd_run(settings: Settings, args: argparse.Namespace) -> int:
    task = sys.stdin.read() if args.task == ["-"] else " ".join(args.task)
    agent = build_agent(settings, args.agent, approver=_cli_approver(args.yes))
    result = agent.run(task)
    print(result.output)
    print(f"\n[run {result.run_id} | {result.steps} steps | {result.stopped}]", file=sys.stderr)
    return 0


def cmd_workflow(settings: Settings, args: argparse.Namespace) -> int:
    params: dict[str, str] = {}
    for item in args.params:
        key, sep, value = item.partition("=")
        if not sep or not key:
            print(f"error: workflow parameters must be key=value, got {item!r}", file=sys.stderr)
            return 2
        params[key] = value
    result = run_workflow(settings, args.name, args=params, dry_run=args.dry_run)
    if result.output is not None:
        out = result.output
        print(out if isinstance(out, str) else json.dumps(out, indent=2, default=str))
    print(f"\n[run {result.run_id} | workflow {result.name}]", file=sys.stderr)
    return 0


def cmd_notify(settings: Settings, args: argparse.Namespace) -> int:
    text = " ".join(args.text) or None
    if text is None and args.file is None:
        text = f"Test message from {settings.name} via local-llm-harness."
    notifier = Notifier(
        settings.telegram,
        outbox=settings.outbox_dir / "notify",
        dry_run=args.dry_run,
        tracer=Tracer(settings.trace_db),
    )
    notifier.telegram(text, file=args.file)
    if not args.dry_run:
        print("sent")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    from .scaffold import harness_checkout, init_project

    written = init_project(args.path)
    root = args.path.resolve()
    print(f"created {root}")
    for path in written:
        print(f"  {path.relative_to(root).as_posix()}")
    if harness_checkout() is None:
        print("\nnote: the harness is not installed from a checkout; "
              "edit requirements.txt to point at it", file=sys.stderr)
    print(
        "\nnext:\n"
        f"  cd {root}\n"
        "  python -m venv .venv\n"
        "  .\\.venv\\Scripts\\pip install -r requirements.txt\n"
        "  .\\.venv\\Scripts\\python -m pytest -q\n"
        "  .\\.venv\\Scripts\\harness workflow hello --dry-run"
    )
    return 0


def cmd_runs(settings: Settings, args: argparse.Namespace) -> int:
    for r in Tracer(settings.trace_db).recent_runs(args.n):
        task = (r["task"] or "").replace("\n", " ")
        print(f"{r['id']}  {r['started_at'][:19]}  {r['status']:<10} {r['agent']:<14} {task[:60]}")
    return 0


def cmd_show(settings: Settings, args: argparse.Namespace) -> int:
    run, llm_calls, tool_calls = Tracer(settings.trace_db).run_detail(args.run_id)
    if run is None:
        print(f"error: no unique run matches {args.run_id!r}", file=sys.stderr)
        return 1
    print(f"run {run['id']}  agent={run['agent']}  status={run['status']}")
    print(f"task: {run['task']}")
    events = [("llm", c) for c in llm_calls] + [("tool", c) for c in tool_calls]
    for kind, c in sorted(events, key=lambda e: e[1]["ts"]):
        if kind == "llm":
            tokens = f"{c['prompt_tokens']}->{c['completion_tokens']} tok"
            print(f"\n[model {c['role']}/{c['model']}  {tokens}  {c['latency_ms']:.0f} ms]")
            if c["error"]:
                print(f"  ERROR {c['error']}")
            else:
                msg = json.loads(c["response"])["choices"][0]["message"]
                if msg.get("content"):
                    print(_indent(msg["content"], 600))
                for tc in msg.get("tool_calls") or []:
                    print(f"  -> {tc['function']['name']}({tc['function']['arguments']})")
        else:
            approved = {None: "", 1: " approved", 0: " DENIED"}[c["approved"]]
            print(f"\n[tool {c['name']} ({c['tier']}){approved}  {c['latency_ms']:.0f} ms]")
            print(_indent(c["result"], 400))
    if run["output"]:
        print(f"\noutput:\n{_indent(run['output'], 2000)}")
    return 0


COMMANDS: dict[str, Callable[[Settings, argparse.Namespace], int]] = {
    "ping": cmd_ping,
    "smoke": cmd_smoke,
    "agents": cmd_agents,
    "run": cmd_run,
    "workflow": cmd_workflow,
    "notify": cmd_notify,
    "runs": cmd_runs,
    "show": cmd_show,
}


# -- helpers --------------------------------------------------------------------------


def _cli_approver(auto_yes: bool) -> Approver:
    def approve(tool: Tool, arguments: dict[str, Any]) -> bool:
        if auto_yes:
            return True
        if not sys.stdin.isatty():
            print(f"[approval] denied {tool.name}: no terminal to ask (use --yes)", file=sys.stderr)
            return False
        print(f"\n[approval needed] {describe_call(tool, arguments)}", file=sys.stderr)
        return input("Allow? [y/N] ").strip().lower() in ("y", "yes")

    return approve


def _check(name: str, fn: Callable[[], str]) -> bool:
    try:
        detail = fn()
        print(f"  PASS  {name:<12} {detail}")
        return True
    except Exception as e:  # AssertionError, LLMError, ValidationError...
        print(f"  FAIL  {name:<12} {type(e).__name__}: {e}")
        return False


def _speed(c: Completion) -> str:
    timings = c.raw.get("timings") or {}  # llama-server extension
    parts = [f"{c.latency_ms:.0f} ms"]
    if "prompt_per_second" in timings:
        parts.append(f"prefill {timings['prompt_per_second']:.0f} tok/s")
    if "predicted_per_second" in timings:
        parts.append(f"decode {timings['predicted_per_second']:.1f} tok/s")
    return ", ".join(parts)


def _indent(text: str, limit: int) -> str:
    if len(text) > limit:
        text = text[:limit] + f" ...[{len(text) - limit} more chars]"
    return "\n".join("  " + line for line in text.splitlines())


if __name__ == "__main__":
    raise SystemExit(main())
