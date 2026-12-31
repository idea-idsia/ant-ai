from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest
from mcp import MCPError
from mcp.types import (
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    UNSUPPORTED_PROTOCOL_VERSION,
)

from ant_ai.tools import MCPStdioServer, ToolError

SERVER: str = str(Path(__file__).with_name("stdio_mcp_server.py"))
OLD_SERVER: str = str(Path(__file__).with_name("old_stdio_mcp_server.py"))
REFUSING_SERVER: str = str(Path(__file__).with_name("refusing_stdio_mcp_server.py"))
NEW_SERVER: str = str(Path(__file__).with_name("new_stdio_mcp_server.py"))
SILENT_SERVER: str = str(Path(__file__).with_name("silent_stdio_mcp_server.py"))


def _by_name(tools) -> dict:
    return {t.name: t for t in tools}


def _recording_pid(file: Path) -> str:
    """Code that runs `SERVER` after writing its process id to `file`."""
    return (
        f"import os, runpy; open({str(file)!r}, 'w').write(str(os.getpid()))\n"
        f"runpy.run_path({SERVER!r}, run_name='__main__')"
    )


async def _pid(file: Path) -> int:
    async with asyncio.timeout(5):
        while not (file.exists() and file.read_text()):
            await asyncio.sleep(0.02)
    return int(file.read_text())


async def _wait_until_stopped(pid: int) -> None:
    async with asyncio.timeout(10):
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await asyncio.sleep(0.02)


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


async def test_a_command_that_exits_is_started_once(tmp_path):
    starts = tmp_path / "starts"
    code = f"open({str(starts)!r}, 'a').write('x')"
    server = MCPStdioServer(sys.executable, ["-c", code])

    with pytest.raises(ExceptionGroup) as info:
        await server.open()

    assert info.group_contains(Exception, match="Connection closed")
    assert starts.read_text() == "x"


async def test_a_server_that_speaks_both_protocols_is_asked_for_the_old_one():
    server = MCPStdioServer(sys.executable, [SERVER])
    tools = _by_name(await server.open())
    try:
        assert await tools["protocol"].ainvoke() == {"result": "2025-11-25"}
    finally:
        await server.close()


@pytest.mark.parametrize("on_unknown_method", ["answer", "ignore", "exit"])
async def test_an_old_server_opens_at_once(on_unknown_method):
    server = MCPStdioServer(sys.executable, [OLD_SERVER, on_unknown_method])
    try:
        async with asyncio.timeout(5):
            tools = _by_name(await server.open())
        assert await tools["ping"].ainvoke() == "pong"
    finally:
        await server.close()


async def test_a_server_that_refuses_the_old_protocol_is_started_again(tmp_path):
    pids = tmp_path / "pids"
    server = MCPStdioServer(sys.executable, [NEW_SERVER, str(pids)])
    tools = _by_name(await server.open())
    try:
        first, second = map(int, pids.read_text().split())
        with pytest.raises(ProcessLookupError):
            os.kill(first, 0)
        os.kill(second, 0)
        assert await tools["ping"].ainvoke() == "pong"
    finally:
        await server.close()

    with pytest.raises(ProcessLookupError):
        os.kill(second, 0)


@pytest.mark.parametrize(
    ("code", "starts"),
    [(INTERNAL_ERROR, 1), (METHOD_NOT_FOUND, 2), (UNSUPPORTED_PROTOCOL_VERSION, 2)],
)
async def test_the_first_refusal_is_raised_and_only_a_protocol_one_is_retried(
    tmp_path, code, starts
):
    log = tmp_path / "starts"
    server = MCPStdioServer(sys.executable, [REFUSING_SERVER, str(code), str(log)])

    with pytest.raises(ExceptionGroup) as info:
        async with asyncio.timeout(5):
            await server.open()

    assert info.group_contains(MCPError, match="refused by start 1")
    assert len(log.read_text().splitlines()) == starts


async def test_a_cancelled_open_stops_the_process(tmp_path):
    server = MCPStdioServer(sys.executable, [SILENT_SERVER, str(tmp_path / "pid")])
    opening = asyncio.create_task(server.open())
    pid = await _pid(tmp_path / "pid")

    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening

    await _wait_until_stopped(pid)


async def test_a_server_can_be_closed_while_it_opens(tmp_path):
    server = MCPStdioServer(sys.executable, [SILENT_SERVER, str(tmp_path / "pid")])
    opening = asyncio.create_task(server.open())
    pid = await _pid(tmp_path / "pid")

    async with asyncio.timeout(10):
        await server.close()
        with pytest.raises(ToolError, match="was closed"):
            await opening

    await _wait_until_stopped(pid)


async def test_a_cancelled_close_still_stops_the_process(tmp_path):
    pid_file = tmp_path / "pid"
    code = _recording_pid(pid_file) + "\nimport time; time.sleep(20)"
    server = MCPStdioServer(sys.executable, ["-c", code])
    await server.open()
    pid = await _pid(pid_file)

    start = time.monotonic()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.5):
            await server.close()
    await _wait_until_stopped(pid)

    assert time.monotonic() - start < 10


async def test_a_failed_listing_stops_the_process(tmp_path, monkeypatch):
    async def fail(client):
        raise RuntimeError("no tools")

    monkeypatch.setattr("ant_ai.tools.mcp_tools._list_tools", fail)
    pid_file = tmp_path / "pid"
    server = MCPStdioServer(sys.executable, ["-c", _recording_pid(pid_file)])

    with pytest.raises(RuntimeError, match="no tools"):
        await server.open()

    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


async def test_a_closed_server_can_be_opened_again():
    server = MCPStdioServer(sys.executable, [SERVER])
    for _ in range(2):
        tools = _by_name(await server.open())
        assert await tools["count"].ainvoke() == {"result": 1}
        await server.close()
