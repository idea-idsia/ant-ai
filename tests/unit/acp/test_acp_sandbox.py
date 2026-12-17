"""An ACP server whose sessions each have a sandbox."""

from __future__ import annotations

import acp.core
import pytest

from ant_ai import Agent, tool
from ant_ai.acp import ACP_ALL_TOOLS
from ant_ai.acp.server import (
    ACPAdapter,
    ACPCommand,
    ACPServer,
    sessions as sessions_module,
)
from ant_ai.tools.tool import MCPTool
from tests.fakes import ScriptedLLM
from tests.unit.acp.support import FakeWorkflow, new_session, prompt
from tests.unit.sandbox._sessions import FakeSandboxes


def _agent(name: str = "base") -> Agent:
    return Agent(name=name, system_prompt="p", llm=ScriptedLLM())


@pytest.fixture
def pool() -> FakeSandboxes:
    return FakeSandboxes()


def _adapter(
    pool: FakeSandboxes, workflow: FakeWorkflow, commands: list[ACPCommand]
) -> ACPAdapter:
    return ACPAdapter(_agent(), workflow, commands=commands, sandbox=pool)


async def test_sessions_and_forks_have_a_sandbox_each(pool, workflow):
    adapter = _adapter(pool, workflow, [])
    first = await new_session(adapter, cwd="/one")
    assert pool.made == []
    await prompt(adapter, first, "hi")
    fork = (await adapter.fork_session(session_id=first, cwd="/two")).session_id
    await prompt(adapter, fork, "hi")
    await prompt(adapter, first, "hi")
    assert [(f.session.id, f.session.cwd) for f in pool.made] == [
        (first, "/one"),
        (fork, "/two"),
    ]

    await adapter.close_session(first)
    assert pool.open == [fork]
    await adapter.delete_session(fork)
    assert pool.open == []


async def test_mcp_servers_of_the_editor_stay_on_the_host(pool, workflow, monkeypatch):
    remote = MCPTool(name="remote")

    async def load(*_):
        return [remote], []

    monkeypatch.setattr(sessions_module, "load_mcp_tools", load)
    adapter = _adapter(pool, workflow, [])
    await prompt(adapter, await new_session(adapter), "hi")
    [(placed, _)] = pool.made[0].placed
    assert "remote" not in placed.registry
    assert workflow.agents[0].registry["remote"] is remote


async def test_an_agent_that_a_command_installs_or_runs_is_sandboxed(pool, workflow):
    replacement = _agent("replacement")
    ran = []

    async def swap(ctx):
        ctx.replace_agent(replacement)

    async def run(ctx):
        async with ctx.running_agent() as agent:
            ran.append(agent.name)

    adapter = _adapter(
        pool,
        workflow,
        [
            ACPCommand(name="swap", description="", kind="code", handler=swap),
            ACPCommand(name="run", description="", kind="code", handler=run),
        ],
    )
    session_id = await new_session(adapter)
    for text in ("hi", "/swap", "hi", "/run"):
        await prompt(adapter, session_id, text)
    assert len(pool.made) == 1
    assert [agent.name for agent, _ in pool.made[0].placed] == ["base", "replacement"]
    assert ran == ["replacement"]


def test_stdio_closes_the_sandboxes(pool, workflow, monkeypatch):
    async def talk(adapter, **_):
        await prompt(adapter, await new_session(adapter), "hi")
        assert len(pool.open) == 1
        raise ConnectionError("the editor left")

    monkeypatch.setattr(acp.core, "run_agent", talk)
    server = ACPServer(agent=_agent(), workflow=workflow, sandbox=pool)
    with pytest.raises(ConnectionError):
        server.serve_stdio()
    assert len(pool.made) == 1
    assert pool.open == []


def test_editor_tools_run_only_on_the_host():
    assert all(t.is_host_only for t in ACP_ALL_TOOLS)

    @tool
    def own() -> str:
        """Run anywhere."""
        return ""

    assert not own.is_host_only
