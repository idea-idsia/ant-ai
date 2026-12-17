"""Where the tools of a placed agent run."""

from __future__ import annotations

import importlib
import os
import threading
from pathlib import Path

import pytest
from loguru import logger
from pydantic import BaseModel

from ant_ai import Agent, InvocationContext, tool
from ant_ai.acp.server.sessions import with_tools
from ant_ai.agent.subagent import SubagentTool
from ant_ai.environment import LocalEnvironment
from ant_ai.memory.protocol import Memory
from ant_ai.sandbox import Sandbox, SandboxError
from ant_ai.sandbox.layout import PROJECT_DIR
from ant_ai.sandbox.remote_tools import RemoteTool
from ant_ai.tools.builtins import FilesystemTool, ShellTool
from ant_ai.tools.tool import MCPTool, ToolError
from tests.fakes import ScriptedLLM, call, user_state
from tests.unit.sandbox import tool_agents
from tests.unit.sandbox._local import REPO, LocalBackend


@pytest.fixture(autouse=True)
def no_install(monkeypatch):
    async def nothing(*_):
        pass

    monkeypatch.setattr("ant_ai.sandbox.installer.RuntimeInstaller.prepare", nothing)
    monkeypatch.setattr("ant_ai.sandbox.installer.RuntimeInstaller.install", nothing)


@pytest.fixture
async def sandbox(tmp_path):
    async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        yield box


def agent_with(*tools, **fields) -> Agent:
    return Agent(
        name="a", system_prompt="p", llm=ScriptedLLM(), tools=list(tools), **fields
    )


async def use(agent, tool_name, /, **kwargs):
    return await agent.registry[tool_name].ainvoke(**kwargs)


def make_tools(prefix: str):
    seen: list[str] = []

    @tool
    def note(text: str) -> int:
        """Note it."""
        seen.append(prefix + text)
        return os.getpid()

    @tool
    async def notes(ctx: InvocationContext | None = None) -> list[str]:
        """The notes."""
        return [*seen, ctx.session_id if ctx else ""]

    return note, notes


async def test_an_agent_made_in_a_function_with_nested_tools(sandbox):
    helper = Agent(
        name="helper", description="", system_prompt="", llm=ScriptedLLM(),
        tools=[tool_agents.pid],
    )  # fmt: skip
    agent = sandbox.agent(agent_with(*make_tools("> "), helper))
    pid = await use(agent, "note", text="a")
    assert pid != os.getpid()
    ctx = InvocationContext(session_id="s")
    assert await use(agent, "notes", ctx=ctx) == ["> a", "s"]
    nested = agent.registry["helper"]._source.agent
    assert await use(nested, "pid") == pid


async def test_what_cannot_leave_is_refused_before_the_run(sandbox):
    lock = threading.Lock()

    @tool
    def locked() -> str:
        """Lock."""
        with lock:
            return "here"

    with pytest.raises(ValueError, match=r"locked uses `lock`.*`host_tools`"):
        sandbox.agent(agent_with(locked, tool_agents.pid))
    agent = sandbox.agent(agent_with(locked, tool_agents.pid), host_tools=["locked"])
    assert await use(agent, "locked") == "here"
    assert await use(agent, "pid") != os.getpid()


async def test_tools_added_later_run_in_the_sandbox_too(sandbox):
    agent = sandbox.agent(agent_with(tool_agents.pid))
    agent.add_tool(tool_agents.Counter())
    agent.add_tool(ShellTool())
    agent.add_tool(agent_with(tool_agents.helper_pid).as_tool(name="other"))
    note, _ = make_tools("")
    copy = with_tools(agent, [note])
    pid = await use(agent, "pid")
    assert await use(copy, "note", text="") == pid != os.getpid()
    assert await use(agent, "Counter_add") == 1
    assert agent.registry["ShellTool_run"]._source.env is sandbox
    nested = agent.registry["other"]._source.agent
    assert isinstance(nested.registry["helper_pid"], RemoteTool)


async def test_tools_of_a_service_must_be_named_unless_added_later(sandbox):
    remote = MCPTool(name="search")
    with pytest.raises(ValueError, match="search cannot run in the sandbox"):
        sandbox.agent(agent_with(remote))
    kept = sandbox.agent(agent_with(remote), host_tools=["search"])
    assert kept.registry["search"] is remote
    agent = sandbox.agent(agent_with())
    agent.add_tool(remote)
    assert agent.registry["search"] is remote


class Notes(Memory):
    def recall(self) -> int:
        """Recall."""
        return os.getpid()


class Holder(BaseModel):
    agent: Agent


async def test_what_is_part_of_the_agent_stays(sandbox):
    agent = agent_with(tool_agents.pid, SubagentTool(), memory=Notes(), planning=True)
    copy = sandbox.agent(agent)
    assert await use(copy, "Notes_recall") == os.getpid()
    assert [t.name for t in copy.registry.tools] == [
        t.name for t in agent.registry.tools
    ]
    assert len(copy._private_tools) == len(agent._private_tools) > 0
    for served in (Holder(agent=copy).agent, with_tools(copy, [MCPTool(name="m")])):
        assert await use(served, "pid") != os.getpid()
        assert "subagent" not in served._delegable_tools()


class Mine(ShellTool):
    """May do more than act through its `env`."""


@pytest.mark.parametrize(
    "shell", [ShellTool(env=LocalEnvironment()), Mine(name="ShellTool")]
)
async def test_a_shell_of_its_own_runs_in_the_worker(sandbox, tmp_path, shell):
    agent = sandbox.agent(agent_with(shell))
    assert isinstance(agent.registry["ShellTool_run"], RemoteTool)
    ran = await use(agent, "ShellTool_run", command="pwd")
    assert ran["stdout"] == f"{tmp_path.resolve()}\n"


def _skill(directory: Path) -> Path:
    folder = directory / "skills" / "greet"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: greet\ndescription: Greets.\n---\nHi\n"
    )
    return folder.parent


@pytest.mark.parametrize("where", ["project", "elsewhere"])
async def test_skills_are_read_at_their_place_in_the_sandbox(tmp_path, where):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    agent = agent_with(FilesystemTool(name="F"), skills=_skill(tmp_path / where))
    backend = LocalBackend(workspace)
    async with Sandbox(backend, project=tmp_path / "project") as box:
        copy = box.agent(agent)
        prompt = copy.system_message.content or ""
        assert str(tmp_path) not in prompt
        path = f"{copy._skills[0].skill_dir}/SKILL.md"
        assert path in prompt and path.startswith(PROJECT_DIR)
        assert (await use(copy, "F_read_file", path=path)).endswith("Hi\n")
        with pytest.raises(ToolError, match="escapes"):
            await use(copy, "F_write_file", path=path, content="")


async def test_a_file_that_is_missing_there_is_explained(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "dynamic_tools.py").write_text(
        "import importlib, os\nfrom ant_ai import tool\n"
        "plugin = importlib.import_module('the_' + 'plugin')\n"
        "@tool\ndef name() -> str:\n    'Name.'\n    return plugin.NAME\n"
    )
    (project / "the_plugin.py").write_text("NAME = 'found'\n")
    monkeypatch.syspath_prepend(project)
    name = importlib.import_module("dynamic_tools").name
    async with Sandbox(LocalBackend(tmp_path), project=project) as box:
        with pytest.raises(SandboxError, match=r"`include`(?s:.*)the_plugin"):
            await use(box.agent(agent_with(name)), "name")
    async with Sandbox(
        LocalBackend(tmp_path), project=project, include=["the_plugin.py"]
    ) as box:
        assert await use(box.agent(agent_with(name)), "name") == "found"


async def test_what_is_sent_is_logged(sandbox):
    logged: list[str] = []
    sink = logger.add(logged.append, level="INFO", format="{message}")
    agent = sandbox.agent(agent_with(*make_tools("> ")))
    await use(agent, "note", text="a")
    logger.remove(sink)
    text = "".join(logged)
    assert "sent along with note: prefix, seen" in text
    assert "copied from" in text and "test_remote_agents.py" in text


async def test_a_run_with_tools_and_models_where_they_belong(sandbox, monkeypatch):
    agent = agent_with(*make_tools("> "))
    agent.llm = ScriptedLLM(call("note", {"text": "x"}), "done")
    agent._loop = agent._make_loop()
    state = user_state("go")
    assert await sandbox.agent(agent).ainvoke(state) == "done"
    assert state.messages[-2].content != str(os.getpid())


async def test_tools_may_call_models_with_the_network(tmp_path):
    backend = LocalBackend(tmp_path)
    async with Sandbox(backend, project=REPO, network=True) as box:
        agent = box.agent(agent_with(tool_agents.ask_model))
        assert await use(agent, "ask_model", kind="ainvoke") == "answered"
