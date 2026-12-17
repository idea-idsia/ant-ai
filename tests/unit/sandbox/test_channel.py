from __future__ import annotations

import asyncio
import base64
import os
import time
from contextlib import aclosing
from pathlib import Path

import pytest

from ant_ai.sandbox import _mailbox
from ant_ai.sandbox.channel import Channel
from ant_ai.sandbox.messages import CallMessage, DefineMessage, ServeRequest
from ant_ai.sandbox.protocol import SandboxError
from ant_ai.sandbox.shipping import ship
from ant_ai.tools.tool import Tool
from tests.unit.sandbox import tool_agents
from tests.unit.sandbox._local import REPO, LocalBackend

REQUEST = ServeRequest()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def until(condition, seconds: float = 10) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.02)


async def consume(channel: Channel, tool: Tool | None = None) -> None:
    """Call `tool`, then read every message."""
    if tool is not None:
        packed = base64.b64encode(ship({"k": tool}).data).decode()
        await channel.send(DefineMessage(id="0", tools=packed, paths=[str(REPO)]))
        await channel.send(CallMessage(id="1", key="k", tool=tool.name or ""))
    async with aclosing(channel.messages()) as messages:
        async for _ in messages:
            pass


async def test_worker_crash_is_reported_with_its_stderr(tmp_path: Path):
    channel = Channel(LocalBackend(tmp_path))
    await channel.open(REQUEST)
    with pytest.raises(SandboxError, match=r"status 7: (?s:.*)last words"):
        await consume(channel, tool_agents.die)
    await channel.close()


async def test_malformed_line_is_refused(tmp_path: Path):
    channel = Channel(LocalBackend(tmp_path))
    await channel.open(REQUEST)
    with Path(f"{channel._dir}/outbox.jsonl").open("a") as outbox:
        outbox.write('{"type": "outcome"}\n')
    with pytest.raises(SandboxError, match="Invalid message"):
        await consume(channel)
    await channel.close()


async def test_too_long_line_is_refused(tmp_path: Path):
    channel = Channel(LocalBackend(tmp_path))
    await channel.open(REQUEST)
    with Path(f"{channel._dir}/outbox.jsonl").open("ab") as outbox:
        outbox.write(b"x" * (_mailbox.MAX_LINE + 1))
    with pytest.raises(SandboxError, match="too long"):
        await consume(channel)
    await channel.close()


async def test_cancelling_stops_the_worker_and_its_children(tmp_path: Path):
    channel = Channel(LocalBackend(tmp_path))
    child = tmp_path / "child.pid"

    async def run() -> None:
        try:
            await channel.open(REQUEST)
            await consume(channel, tool_agents.hang)
        finally:
            await channel.close()

    task = asyncio.create_task(run())
    await until(child.exists)
    run_dir = Path(channel._dir or "")
    worker = int((run_dir / "worker.pid").read_text())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await until(lambda: not alive(int(child.read_text())))
    assert not alive(worker)
    assert not list(run_dir.parent.glob(f"{run_dir.name}*"))
    await channel.close()


async def test_closing_before_the_worker_is_up(tmp_path: Path):
    backend = LocalBackend(tmp_path)
    channel = Channel(backend)
    await channel.open(REQUEST)
    await channel.close()
    assert not Path(channel._dir or "").exists()
    # One that was already starting finds its directory gone and exits.
    async with asyncio.timeout(10):
        while (await backend.exec(f"pgrep -f '[r]un {channel._dir}'")).stdout:
            await asyncio.sleep(0.02)


async def test_calls_sent_together_share_a_command(tmp_path: Path):
    backend = LocalBackend(tmp_path)
    channel = Channel(backend)
    channel._dir = str(tmp_path)
    calls = [CallMessage(id=str(i), key="k", tool="é") for i in range(50)]
    async with asyncio.TaskGroup() as group:
        for message in calls:
            group.create_task(channel.send(message))
    lines = (tmp_path / "inbox.jsonl").read_text().splitlines()
    assert [CallMessage.model_validate_json(line) for line in lines] == calls
    assert len(backend.commands) <= 2


async def test_unopened_channel(tmp_path: Path):
    channel = Channel(LocalBackend(tmp_path))
    with pytest.raises(SandboxError, match="not open"):
        await consume(channel)
    await channel.close()


def test_poll_leaves_an_incomplete_line(tmp_path: Path, capfdbinary):
    path = tmp_path / "outbox.jsonl"
    path.write_bytes(b"one\ntwo\nhal")
    assert _mailbox.poll(path, 4, 0) == 0
    assert capfdbinary.readouterr().out == b"8\ntwo\n"
    start = time.monotonic()
    assert _mailbox.poll(path, 8, 0.1) == 0
    assert time.monotonic() - start >= 0.1
    assert capfdbinary.readouterr().out == b"8\n"


def test_poll_is_bounded(tmp_path: Path, capfdbinary, monkeypatch):
    monkeypatch.setattr(_mailbox, "MAX_POLL", 8)
    path = tmp_path / "outbox.jsonl"
    path.write_bytes(b"aaa\nbbb\nccc\n" + b"d" * 20 + b"\n")
    _mailbox.poll(path, 0, 0)
    assert capfdbinary.readouterr().out == b"8\naaa\nbbb\n"
    _mailbox.poll(path, 12, 0)
    assert capfdbinary.readouterr().out == b"33\n" + b"d" * 20 + b"\n"
