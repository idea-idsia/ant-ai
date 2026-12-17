from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest

from ant_ai import Agent, tool
from ant_ai.sandbox.protocol import SandboxError
from ant_ai.sandbox.sandbox import Sandbox
from ant_ai.sandbox.sessions import SandboxSession, SessionSandboxes
from tests.fakes import ScriptedLLM
from tests.unit.sandbox._sessions import FakeSandboxes


@tool
def local() -> str:
    """Stay."""
    return ""


AGENT = Agent(name="a", system_prompt="p", llm=ScriptedLLM(), tools=[local])


class Pool(FakeSandboxes):
    async def turn(self, name: str, **options: Any) -> None:
        async with self.use(SandboxSession(name), AGENT, **options):
            pass


async def test_a_session_keeps_its_sandbox_and_shares_it_with_none():
    pool = Pool()
    for name in ("a", "b", "a"):
        await pool.turn(name)
    assert pool.open == ["a", "b"]
    assert len(pool.made[0].placed) == 1
    await pool.aclose()
    assert pool.open == []


async def test_the_first_messages_of_a_session_open_one_sandbox():
    pool = Pool()
    await asyncio.gather(*(pool.turn("a") for _ in range(5)))
    assert len(pool.made) == 1


async def test_an_idle_sandbox_is_closed_but_not_one_in_use():
    pool = Pool(idle_timeout=0.02)
    async with pool.use(SandboxSession("busy"), AGENT):
        await pool.turn("busy")
        await pool.turn("idle")
        await asyncio.sleep(0.1)
        assert pool.open == ["busy"]
    await asyncio.sleep(0.1)
    assert pool.open == []


async def test_one_that_stopped_is_replaced():
    pool = Pool()
    await pool.turn("a")
    pool.made[0].working = False
    await pool.turn("a")
    assert [f.closed for f in pool.made] == [1, 0]
    assert len(pool.made[1].placed) == 1


async def test_another_folder_takes_another_sandbox():
    pool = Pool()
    for cwd in ("/a", "/a", "/b"):
        async with pool.use(SandboxSession("s", cwd=cwd), AGENT):
            pass
    assert [(f.session.cwd, f.closed) for f in pool.made] == [("/a", 1), ("/b", 0)]


async def test_at_the_limit_the_longest_idle_makes_room():
    pool = Pool(max_open=2)
    for name in ("a", "b", "a", "c"):
        await pool.turn(name)
    assert pool.open == ["a", "c"]


async def test_at_the_limit_with_all_in_use_a_new_session_fails():
    pool = Pool(max_open=1)
    async with pool.use(SandboxSession("a"), AGENT):
        with pytest.raises(SandboxError, match="max_open"):
            await pool.turn("b")
        assert pool.open == ["a"]
    await pool.turn("b")
    assert pool.open == ["b"]


async def test_a_session_closed_during_a_turn_keeps_its_sandbox_until_the_end():
    pool = Pool()
    async with pool.use(SandboxSession("a"), AGENT):
        await pool.close("a")
        assert pool.open == ["a"]
    assert pool.open == []


async def test_a_turn_cancelled_while_opening_leaves_nothing():
    pool = Pool(max_open=1)
    pool.gated = True
    turn = asyncio.create_task(pool.turn("a"))
    await asyncio.sleep(0)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    pool.gated = False
    await pool.turn("b")
    assert pool.open == ["b"]


async def test_nothing_opens_once_the_server_stops():
    pool = Pool()
    pool.gated = True
    first, second = (asyncio.create_task(pool.turn("a")) for _ in range(2))
    await asyncio.sleep(0)
    stopping = asyncio.create_task(pool.aclose())
    await asyncio.sleep(0)
    pool.made[0].gate.set()
    await asyncio.gather(first, second, stopping, return_exceptions=True)
    assert pool.open == []
    assert len(pool.made) == 1
    with pytest.raises(SandboxError, match="stopping"):
        await pool.turn("b")


async def test_tools_stay_on_the_host_only_if_the_agent_has_them():
    pool = Pool(host_tools=["mine"])
    await pool.turn("a", host_tools=["local", "absent"])
    assert pool.made[0].placed == [(AGENT, ["mine", "local"])]


async def test_a_tool_added_to_the_agent_since_is_placed_too():
    pool = Pool()
    agent = AGENT._with_tools(lambda t: t)
    for _ in range(2):
        async with pool.use(SandboxSession("a"), agent):
            pass
        agent.add_tool(tool(name=f"added{len(agent.registry.tools)}")(lambda: ""))
    assert len(pool.made[0].placed) == 2


def test_the_limit_must_allow_one():
    with pytest.raises(ValueError, match="max_open"):
        SessionSandboxes(lambda _: cast("Sandbox", None), max_open=0)
