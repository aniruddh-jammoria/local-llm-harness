import pytest
from pydantic import ValidationError

from harness.toolkit import build_registry
from harness.toolkit.builtin import calculate
from harness.tools import Registry, Tier, ToolContext, ToolError, make_tool


def sample(ctx: ToolContext, query: str, limit: int = 5, tags: list[str] | None = None) -> dict:
    """Search the notes.

    Args:
        query: What to look for.
        limit: Maximum results,
            between 1 and 50.
        tags: Optional tag filter.

    Returns:
        Matching notes.
    """
    return {"query": query, "limit": limit, "workspace": ctx.workspace.name}


def test_schema_from_signature_and_docstring():
    tool = make_tool(sample)
    params = tool.parameters
    assert tool.description == "Search the notes."
    assert set(params["properties"]) == {"query", "limit", "tags"}  # ctx hidden
    assert params["required"] == ["query"]
    assert params["properties"]["limit"]["description"] == "Maximum results, between 1 and 50."
    assert "title" not in params and "title" not in params["properties"]["query"]


def test_property_named_title_survives_title_stripping():
    def note(title: str) -> str:
        """Make a note."""
        return title

    assert "title" in make_tool(note).parameters["properties"]


def test_invoke_validates_and_injects_context(tmp_path):
    tool = make_tool(sample)
    ctx = ToolContext(workspace=tmp_path)
    assert '"limit": 3' in tool.invoke({"query": "x", "limit": "3"}, ctx)  # coerced
    with pytest.raises(ValidationError):
        tool.invoke({"limit": 3}, ctx)


def test_registry_rejects_duplicates_and_unknown_names():
    reg = Registry()
    reg.tool(sample)
    with pytest.raises(ValueError):
        reg.tool(sample)
    with pytest.raises(KeyError, match="nope"):
        reg.select(["sample", "nope"])


def test_builtin_tiers():
    reg = build_registry()
    assert reg.get("read_file").tier is Tier.READ
    assert reg.get("write_file").tier is Tier.WRITE


@pytest.mark.parametrize(
    "expr, expected",
    [("1234 * 5678", "7006652"), ("round((1234.5 - 99) * 0.18, 2)", "204.39"), ("7 / 2", "3.5"),
     ("max(3, 9, 4) - abs(-2)", "7"), ("2 ** 10", "1024")],
)
def test_calculate(expr, expected):
    assert calculate(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "(1).real", "9 ** 99999"])
def test_calculate_rejects_unsafe_input(expr):
    with pytest.raises(ToolError):
        calculate(expr)


def test_workspace_paths_cannot_escape(tmp_path):
    ctx = ToolContext(workspace=tmp_path / "ws")
    read_file = build_registry().get("read_file")
    with pytest.raises(ToolError, match="outside the workspace"):
        read_file.invoke({"path": "../secret.txt"}, ctx)
