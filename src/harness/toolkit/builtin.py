"""General-purpose tools every agent can opt into."""

from __future__ import annotations

import ast
import operator
from datetime import datetime

from ..tools import Registry, Tier, ToolContext, ToolError

tools = Registry()


@tools.tool
def current_time() -> str:
    """Return the current local date and time, with the weekday."""
    return datetime.now().astimezone().strftime("%A %Y-%m-%d %H:%M:%S %Z")


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sum": lambda *a: sum(a)}


def _evaluate(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ToolError("exponent too large")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return _FUNCS[node.func.id](*(_evaluate(a) for a in node.args))
    raise ToolError(f"unsupported element in expression: {type(node).__name__}")


@tools.tool
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression exactly. Use this for all math.

    Args:
        expression: Arithmetic using numbers, + - * / // % **, parentheses, and
            abs, round, min, max, sum. Example: round((1234.5 - 99) * 0.18, 2)
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ToolError(f"could not parse expression: {e.msg}") from None
    value = _evaluate(tree)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return format(value, ".12g")
    return str(value)


@tools.tool
def list_files(ctx: ToolContext, folder: str = ".") -> str:
    """List files in the agent's workspace.

    Args:
        folder: Folder relative to the workspace root.
    """
    root = ctx.resolve(folder)
    if not root.is_dir():
        raise ToolError(f"{folder!r} is not a folder")
    base = ctx.workspace.resolve()
    entries = sorted(p.relative_to(base).as_posix() for p in root.rglob("*") if p.is_file())
    return "\n".join(entries) if entries else "(no files)"


@tools.tool
def read_file(ctx: ToolContext, path: str) -> str:
    """Read a text file from the agent's workspace.

    Args:
        path: File path relative to the workspace root.
    """
    target = ctx.resolve(path)
    if not target.is_file():
        raise ToolError(f"no such file: {path}")
    return target.read_text(encoding="utf-8", errors="replace")


@tools.tool(tier=Tier.WRITE)
def write_file(ctx: ToolContext, path: str, content: str) -> str:
    """Create or overwrite a text file in the agent's workspace.

    Args:
        path: File path relative to the workspace root.
        content: The full text to write.
    """
    target = ctx.resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} characters to {path}"
