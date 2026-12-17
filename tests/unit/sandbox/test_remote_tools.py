from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger

from ant_ai import Agent, InvocationContext
from ant_ai.core.events import ClarificationNeededEvent
from ant_ai.core.message import ToolCallResultMessage
from ant_ai.environment import LocalEnvironment
from ant_ai.sandbox import Sandbox, SandboxError
from ant_ai.sandbox.protocol import ExecResult, SandboxUnavailableError
from ant_ai.tools.builtins import FilesystemTool, ShellTool
from ant_ai.tools.tool import ToolError
from tests.fakes import ScriptedLLM, call, calls, user_state
from tests.unit.sandbox import tool_agents
from tests.unit.sandbox._local import REPO, LocalBackend

AGENT = "tests.unit.sandbox.tool_agents:agent"


@pytest.fixture
def no_install(monkeypatch):
    async def nothing(*_):
        pass

    monkeypatch.setattr("ant_ai.sandbox.installer.RuntimeInstaller.prepare", nothing)
    monkeypatch.setattr("ant_ai.sandbox.installer.RuntimeInstaller.install", nothing)


@pytest.fixture
async def sandbox(tmp_path, no_install):
    async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        yield box


def script(monkeypatch, agent, *replies):
    llm = ScriptedLLM(*replies)
    monkeypatch.setattr(agent, "llm", llm)
    return llm


@pytest.fixture
def logged() -> Iterator[list[str]]:
    messages: list[str] = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    yield messages
    logger.remove(sink)


async def use(agent, tool_name, /, **kwargs):
    return await agent.registry[tool_name].ainvoke(**kwargs)


async def test_it_is_a_real_agent_and_its_tools_run_in_one_other_process(
    sandbox, monkeypatch
):
    llm = script(
        monkeypatch,
        tool_agents.agent,
        calls(("pid", {}, "c1"), ("own_way", {}, "c2")),
        "done",
    )
    agent = sandbox.agent(AGENT)
    assert type(agent) is Agent
    state = user_state("go")
    assert await agent.ainvoke(state) == "done"
    found = {
        m.tool_call_id: m.content
        for m in state.messages
        if isinstance(m, ToolCallResultMessage)
    }
    assert found["c1"] == found["c2"] != str(os.getpid())
    assert "pid" in llm.requests[0].tool_names
    # The agent of the module is left as it was.
    assert await use(tool_agents.agent, "pid") == os.getpid()


async def test_the_model_sees_the_same_tools_and_prompt(sandbox):
    agent = sandbox.agent(AGENT)
    own = {t.name: t.model_dump() for t in tool_agents.agent.registry.tools}
    assert {t.name: t.model_dump() for t in agent.registry.tools} == own
    assert agent.system_message == tool_agents.agent.system_message


async def test_tools_keep_their_state_between_calls(sandbox):
    agent = sandbox.agent(AGENT)
    assert [await use(agent, "Counter_add") for _ in range(3)] == [1, 2, 3]


@pytest.mark.parametrize(
    "kind", ["model", "dict", "bool", "none", "float", "path", "tuple"]
)
async def test_results_read_the_same(sandbox, kind):
    from ant_ai.steps.tool_call import serialize_result

    agent = sandbox.agent(AGENT)
    here = await use(tool_agents.agent, "results", kind=kind)
    there = await use(agent, "results", kind=kind)
    assert serialize_result(there) == serialize_result(here)


async def test_the_context_and_the_call_reach_the_tool(sandbox, monkeypatch):
    script(monkeypatch, tool_agents.agent, call("session", {}, "c9"), "done")
    state = user_state("go")
    agent = sandbox.agent(AGENT)
    await agent.ainvoke(state, ctx=InvocationContext(session_id="s1"))
    assert state.messages[-2].content == "s1 c9"


async def test_a_nested_agent_stays_and_its_tools_move(sandbox, monkeypatch):
    script(monkeypatch, tool_agents.agent, call("helper", {"message": "x"}), "done")
    helper = script(monkeypatch, tool_agents.helper, call("helper_pid", {}), "ok")
    await sandbox.agent(AGENT).ainvoke(user_state("go"))
    assert helper.seen[1][-1].content not in ("", str(os.getpid()))
    assert helper.seen[1][-1].is_error is False


async def test_a_subagent_gets_the_tools_of_the_sandbox(sandbox, monkeypatch):
    spec = {"name": "s", "task": "t", "tools": ["pid"]}
    llm = script(
        monkeypatch,
        tool_agents.agent,
        call("subagent", spec),
        call("pid", {}),
        "sub",
        "done",
    )
    await sandbox.agent(AGENT).ainvoke(user_state("go"))
    result = llm.seen[2][-1]
    assert result.name == "pid"
    assert result.content.isdecimal()
    assert result.content != str(os.getpid())


async def test_a_question_reaches_the_user(sandbox, monkeypatch):
    script(
        monkeypatch,
        tool_agents.agent,
        call("HumanInputNeededTool_ask", {"question": "which?"}),
    )
    agent = sandbox.agent(AGENT)
    events = [e async for e in agent.stream(user_state("go"))]
    assert any(
        isinstance(e, ClarificationNeededEvent) and e.content == "which?"
        for e in events
    )


async def test_the_failure_of_a_tool_is_for_the_model(sandbox):
    agent = sandbox.agent(AGENT)
    with pytest.raises(ToolError, match="no luck"):
        await use(agent, "fail")


async def test_a_crash_is_for_the_model_and_the_tools_start_again(sandbox):
    agent = sandbox.agent(AGENT)
    await use(agent, "Counter_add")
    first = await use(agent, "pid")
    napping = asyncio.create_task(use(agent, "nap"))
    await asyncio.sleep(0.1)
    with pytest.raises(ToolError, match=r"status 7: (?s:.*)last words(?s:.*)lost"):
        await use(agent, "die")
    with pytest.raises(ToolError, match="status 7"):
        await napping
    again = await asyncio.gather(*(use(agent, "pid") for _ in range(3)))
    assert len({first, *again}) == 2
    assert await use(agent, "Counter_add") == 1


async def test_a_lost_sandbox_ends_the_run(tmp_path, no_install, monkeypatch):
    backend = LocalBackend(tmp_path)
    llm = script(
        monkeypatch, tool_agents.agent, call("helper", {"message": "x"}), "never"
    )
    script(monkeypatch, tool_agents.helper, call("helper_pid", {}))

    async def gone():
        return False

    async with Sandbox(backend, project=REPO) as box:
        agent = box.agent(AGENT)
        monkeypatch.setattr(backend, "alive", gone)
        with pytest.raises(SandboxError, match="status 7"):
            await use(agent, "die")

        async def lost(*_, **__):
            raise SandboxUnavailableError("the container is gone")

        monkeypatch.setattr(backend, "exec", lost)
        with pytest.raises(SandboxError, match="gone"):
            await agent.ainvoke(user_state("go"))
    assert len(llm.requests) == 1


@pytest.mark.parametrize("kind", ["new", "late", "invoke", "ainvoke", "stream"])
async def test_a_tool_that_calls_a_model_ends_the_run(sandbox, monkeypatch, kind):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    agent = sandbox.agent(AGENT)
    with pytest.raises(SandboxError, match="host_tools"):
        await use(agent, "ask_model", kind=kind)


async def test_a_model_may_be_held_and_works_on_the_host(sandbox):
    agent = sandbox.agent(AGENT, host_tools=["ask_model"])
    assert await use(agent, "model_name") == "scripted"
    assert await use(agent, "ask_model", kind="ainvoke") == "answered"


@pytest.mark.parametrize(
    ("kind", "error"),
    [("cancelled", "CancelledError"), ("panic", "out"), ("surrogate", "not text")],
)
async def test_whatever_a_tool_raises_is_reported(sandbox, kind, error):
    agent = sandbox.agent(AGENT)
    async with asyncio.timeout(20):
        with pytest.raises(ToolError, match=error):
            await use(agent, "escape", kind=kind)


async def test_a_worker_that_cannot_answer_is_reported(sandbox):
    agent = sandbox.agent(AGENT)
    async with asyncio.timeout(20):
        with pytest.raises(ToolError, match="status 1"):
            await use(agent, "break_outbox")


async def test_a_failed_write_fails_every_call(tmp_path, no_install):
    class Failing(LocalBackend):
        broken = False

        async def exec(self, command, **kwargs):
            if self.broken and "inbox.jsonl" in command:
                await asyncio.sleep(0.05)
                return ExecResult(stderr="lost", returncode=1)
            return await super().exec(command, **kwargs)

    backend = Failing(tmp_path)
    async with Sandbox(backend, project=REPO) as box, asyncio.timeout(20):
        agent = box.agent(AGENT)
        running = asyncio.create_task(use(agent, "wait", name="a"))
        while not (tmp_path / "a.started").exists():
            await asyncio.sleep(0.02)
        backend.broken = True
        cancelled, *others = [asyncio.create_task(use(agent, "pid")) for _ in range(3)]
        await asyncio.sleep(0.02)
        cancelled.cancel()
        results = await asyncio.gather(
            cancelled, running, *others, return_exceptions=True
        )
    assert isinstance(results[0], asyncio.CancelledError)
    assert all(isinstance(r, SandboxError) for r in results[1:])


async def test_closing_during_the_first_call_is_a_sandbox_error(
    tmp_path, no_install, monkeypatch
):
    started = asyncio.Event()

    async def install(*_):
        started.set()
        await asyncio.sleep(60)

    monkeypatch.setattr("ant_ai.sandbox.installer.RuntimeInstaller.install", install)
    async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        calling = asyncio.create_task(use(box.agent(AGENT), "pid"))
        await started.wait()
    with pytest.raises(SandboxError, match="closed"):
        await calling


async def test_a_cancelled_call_stops_in_the_sandbox_and_others_go_on(
    sandbox, tmp_path
):
    agent = sandbox.agent(AGENT)
    running = asyncio.create_task(use(agent, "wait", name="a"))
    async with asyncio.timeout(20):
        while not (tmp_path / "a.started").exists():
            await asyncio.sleep(0.02)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        while not (tmp_path / "a.stopped").exists():
            await asyncio.sleep(0.02)
    assert await use(agent, "nap") == "rested"


async def test_calls_run_at_the_same_time(sandbox):
    agent = sandbox.agent(AGENT)
    await use(agent, "pid")
    start = asyncio.get_running_loop().time()
    await asyncio.gather(*(use(agent, "nap") for _ in range(5)))
    assert asyncio.get_running_loop().time() - start < 2


async def test_host_tools_stay(sandbox):
    agent = sandbox.agent(AGENT, host_tools=["pid", "helper_pid"])
    assert await use(agent, "pid") == os.getpid()
    sandbox.agent(AGENT, host_tools=["subagent"])
    with pytest.raises(ValueError, match="no tool nope"):
        sandbox.agent(AGENT, host_tools=["nope"])


async def test_where_each_tool_runs_is_logged(sandbox, logged):
    sandbox.agent(AGENT, host_tools=["pid"])
    inside, _, outside = "".join(logged).partition("on the host")
    assert "ShellTool_run" in inside and "/helper_pid" in inside
    assert ": pid," in outside


async def test_nothing_runs_after_the_sandbox_closes(tmp_path, no_install):
    async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        used = box.agent(AGENT)
        unused = box.agent(AGENT)
        await use(used, "pid")
    for agent in (used, unused):
        with pytest.raises(SandboxError, match="closed"):
            await use(agent, "pid")


async def test_tools_run_in_the_workspace(sandbox, tmp_path):
    agent = sandbox.agent(AGENT)
    assert await use(agent, "where") == f"{tmp_path.resolve()} {tmp_path}"
    assert (await use(agent, "ShellTool_run", command="pwd"))["stdout"] == (
        f"{tmp_path.resolve()}\n"
    )


async def test_large_values(sandbox):
    agent = sandbox.agent(AGENT)
    text = "é\n" * 200_000
    assert await use(agent, "echo", text=text) == text
    with pytest.raises(ToolError, match="too long"):
        await use(agent, "huge")
    assert await use(agent, "echo", text="still here") == "still here"


async def test_a_context_the_sandbox_cannot_import_ends_the_run(sandbox):
    class Local(InvocationContext):
        pass

    agent = sandbox.agent(AGENT)
    with pytest.raises(SandboxError, match="top level"):
        await use(agent, "session", ctx=Local(session_id="s"))


def test_invoke_in_synchronous_code(tmp_path, no_install, monkeypatch):
    script(monkeypatch, tool_agents.agent, call("pid", {}), "a", call("pid", {}), "b")
    with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        agent = box.agent(AGENT)
        first, second = user_state("1"), user_state("2")
        assert agent.invoke(first) == "a"
        assert agent.invoke(second) == "b"
    assert first.messages[-2].content == second.messages[-2].content
    assert first.messages[-2].content != str(os.getpid())


async def _no_call(*_):
    raise AssertionError("not called")


def _skill(directory: Path) -> Path:
    folder = directory / "skills" / "greet"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: greet\ndescription: Greets.\n---\nHi\n"
    )
    return folder.parent


async def test_builtin_tools_need_no_worker(tmp_path, monkeypatch):
    async def refuse(*_):
        raise AssertionError("nothing is to be installed")

    monkeypatch.setattr("ant_ai.sandbox.installer.RuntimeInstaller.install", refuse)
    monkeypatch.chdir(tmp_path)
    helper = Agent(
        name="helper", description="", system_prompt="", llm=ScriptedLLM(),
        tools=[ShellTool(timeout=7)],
    )  # fmt: skip
    lead = Agent(
        name="lead", system_prompt="", llm=ScriptedLLM(), planning=True,
        tools=[helper, FilesystemTool(), ShellTool(interactive=True)],
    )  # fmt: skip
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    async with Sandbox(LocalBackend(workspace)) as box:
        agent = box.agent(lead)
        await use(agent, "FilesystemTool_write_file", path="a.txt", content="hi")
        assert (await use(agent, "ShellTool_run", command="cat a.txt"))[
            "stdout"
        ] == "hi"
        started = await use(agent, "ShellTool_start", command="cat")
        # The methods of a tool share its state.
        await use(agent, "ShellTool_stop", session=started["session"])
        nested = agent.registry["helper"]._source.agent.registry["ShellTool_run"]
        assert (nested._source.timeout, nested._source.env) == (7, box)
    assert (workspace / "a.txt").read_text() == "hi"


async def test_the_sdk_of_a_model_is_not_loaded_in_the_sandbox():
    code = (
        "import sys, pathlib; from ant_ai.sandbox.tool_server import ToolServer;"
        "ToolServer(pathlib.Path(), models=False); import tests.unit.sandbox.tool_agents;"
        "print([m for m in ('litellm.main', 'openai._client') if m in sys.modules]);"
        "import openai; print(openai.OpenAI.__name__)"
    )
    ran = await LocalEnvironment(REPO).exec([sys.executable, "-c", code])
    assert ran.out == "[]\nOpenAI\n", ran.err


SCRIPT = """
import os, sys
from pathlib import Path
import helper
from ant_ai import Agent, InvocationContext, tool
from ant_ai.llm.integrations.openai_llm import OpenAIChat

class Context(InvocationContext):
    tenant: str

@tool
def tenant(ctx: Context) -> str:
    "The tenant."
    return f"{ctx.tenant} {type(ctx) is Context}"

agent = Agent(name="a", system_prompt="p", tools=[helper.pid, tenant],
              llm=OpenAIChat("m", api_key="k"))

async def nothing(*_): ...

if __name__ == "__main__":
    from ant_ai.sandbox import Sandbox
    from ant_ai.sandbox.installer import RuntimeInstaller
    from tests.fakes import ScriptedLLM, call, user_state
    from tests.unit.sandbox._local import LocalBackend

    RuntimeInstaller.install = nothing
    agent.llm = ScriptedLLM(call("pid", {}), call("tenant", {}), "done")
    project = Path(__file__).parents[1]
    state = user_state("go")
    with Sandbox(LocalBackend(project), project=project) as sandbox:
        context = Context(session_id="s", tenant="t")
        print(sandbox.agent(agent).invoke(state, ctx=context))
    results = [m.content for m in state.messages if m.role == "tool"]
    print(int(results[0]) != os.getpid(), results[1])
"""


def test_an_agent_of_the_script_being_run(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/run-me.py").write_text(SCRIPT)
    (tmp_path / "scripts/helper.py").write_text(
        "import os\nfrom ant_ai import tool\n"
        "@tool\ndef pid() -> int:\n    'The process.'\n    return os.getpid()\n"
    )
    ran = subprocess.run(
        [sys.executable, str(tmp_path / "scripts/run-me.py")],
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.stdout == "done\nTrue t True\n", ran.stderr


async def test_the_tools_see_no_key_from_a_dotenv(sandbox, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    agent = sandbox.agent(AGENT)
    command = "echo ${OPENAI_API_KEY-unset}"
    result = await use(agent, "ShellTool_run", command=command)
    assert result["stdout"] == "unset\n"


async def test_copies_of_an_agent_share_the_state_of_its_tools(sandbox):
    assert await use(sandbox.agent(AGENT), "Counter_add") == 1
    assert await use(sandbox.agent(AGENT), "Counter_add") == 2
    with pytest.raises(ToolError):
        await use(sandbox.agent(AGENT), "die")
    assert await use(sandbox.agent(AGENT), "Counter_add") == 1


def test_the_sandbox_is_closed_for_other_loops(tmp_path, no_install):
    async def open_and_close():
        async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
            return box.agent(AGENT)

    agent = asyncio.run(open_and_close())
    with pytest.raises(SandboxError, match="closed"):
        asyncio.run(use(agent, "pid"))


async def test_a_failed_start_is_tried_again(tmp_path, monkeypatch):
    attempts: list[int] = []

    async def install(*_):
        attempts.append(1)
        if len(attempts) == 1:
            raise SandboxError("network error")

    monkeypatch.setattr("ant_ai.sandbox.installer.RuntimeInstaller.install", install)
    async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        agent = box.agent(AGENT)
        with pytest.raises(SandboxError, match="network error"):
            await use(agent, "pid")
        assert await use(agent, "pid") != os.getpid()
    assert len(attempts) == 2
