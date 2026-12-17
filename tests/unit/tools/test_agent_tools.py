"""The built-in tools as the model sees them: names, schemas and calls."""

from __future__ import annotations

from pathlib import Path

import pytest

from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.tools.builtins.filesystem_tool import FilesystemTool
from ant_ai.tools.builtins.human_input import HumanInputNeededTool
from ant_ai.tools.builtins.shell_tool import ShellTool
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import Tool


def _tools(*namespaces: Tool) -> dict[str, Tool]:
    return {t.name: t for t in ToolRegistry(tools=list(namespaces)).tools}


@pytest.fixture
def builtins(tmp_path: Path) -> dict[str, Tool]:
    return _tools(
        FilesystemTool(workspace_root=str(tmp_path)),
        ShellTool(cwd=str(tmp_path)),
        HumanInputNeededTool(),
    )


@pytest.mark.parametrize(
    ("name", "properties", "required"),
    [
        ("FilesystemTool_read_file", ["path", "offset", "limit"], ["path"]),
        ("FilesystemTool_write_file", ["path", "content"], ["path", "content"]),
        (
            "FilesystemTool_edit_file",
            ["path", "old_string", "new_string", "replace_all"],
            ["path", "old_string", "new_string"],
        ),
        ("FilesystemTool_list_dir", ["path", "depth"], []),
        ("FilesystemTool_search", ["pattern", "path", "depth"], ["pattern"]),
        ("ShellTool_run", ["command", "timeout"], ["command"]),
        ("HumanInputNeededTool_ask", ["question"], ["question"]),
    ],
)
def test_builtin_tool_schema(
    builtins: dict[str, Tool], name: str, properties: list[str], required: list[str]
) -> None:
    schema = builtins[name].model_dump()["function"]["parameters"]
    assert schema["type"] == "object"
    assert list(schema["properties"]) == properties
    assert schema.get("required", []) == required


def test_builtins_expose_exactly_these_tools(builtins: dict[str, Tool]) -> None:
    assert set(builtins) == {
        "FilesystemTool_read_file",
        "FilesystemTool_write_file",
        "FilesystemTool_edit_file",
        "FilesystemTool_list_dir",
        "FilesystemTool_search",
        "ShellTool_run",
        "HumanInputNeededTool_ask",
    }


async def test_filesystem_tools_write_then_read(builtins: dict[str, Tool]) -> None:
    written = await builtins["FilesystemTool_write_file"].ainvoke(
        path="hello.txt", content="hi"
    )
    assert written == "Written 2 bytes to hello.txt"
    assert await builtins["FilesystemTool_read_file"].ainvoke(path="hello.txt") == "hi"
    assert await builtins["FilesystemTool_list_dir"].ainvoke() == ["hello.txt"]


async def test_shell_tool_run(builtins: dict[str, Tool]) -> None:
    result = await builtins["ShellTool_run"].ainvoke(command="echo hi")
    assert result == {
        "stdout": "hi\n",
        "stderr": "",
        "returncode": 0,
        "timed_out": False,
        "omitted": 0,
    }


async def test_human_input_tool_returns_the_question(
    builtins: dict[str, Tool],
) -> None:
    result = await builtins["HumanInputNeededTool_ask"].ainvoke(question="Which?")
    assert result == ClarificationNeededOutput(question="Which?")
