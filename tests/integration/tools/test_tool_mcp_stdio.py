from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from ant_ai.tools.tool import MCPStdioServer, ToolError

SERVER: str = str(Path(__file__).with_name("stdio_mcp_server.py"))


def _by_name(tools) -> dict:
    return {t.name: t for t in tools}


async def test_the_process_keeps_its_state_between_calls():
    server = MCPStdioServer(sys.executable, [SERVER])
    tools = _by_name(await server.open())
    try:
        assert [await tools["count"].ainvoke() for _ in range(2)] == [
            {"result": 1},
            {"result": 2},
        ]
    finally:
        await server.close()


async def test_cwd_and_env_reach_the_process(tmp_path):
    server = MCPStdioServer(
        sys.executable, [SERVER], env={"GREETING": "hi"}, cwd=str(tmp_path)
    )
    tools = _by_name(await server.open())
    try:
        where = await tools["where"].ainvoke()
    finally:
        await server.close()

    assert where == {"result": f"{os.path.realpath(tmp_path)}|hi"}


async def test_tools_fail_once_the_server_is_closed():
    server = MCPStdioServer(sys.executable, [SERVER])
    tools = _by_name(await server.open())
    await server.close()

    with pytest.raises(ToolError, match="not running"):
        await tools["count"].ainvoke()


async def test_a_command_that_cannot_start_raises():
    server = MCPStdioServer("/nonexistent/mcp-server")

    with pytest.raises(OSError):
        await server.open()
