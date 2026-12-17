"""An unmodified agent on the host whose tools run in an offline container."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

from ant_ai import Agent
from ant_ai.core.message import ToolCallResultMessage
from ant_ai.core.types import State
from ant_ai.llm.integrations.openai_llm import OpenAIChat
from ant_ai.sandbox import Sandbox
from ant_ai.sandbox.installer import RuntimeInstaller
from ant_ai.sandbox.integrations.docker import DockerBackend
from ant_ai.sandbox.layout import PROJECT_DIR, PYTHON
from ant_ai.tools.tool import ToolError
from tests.fakes import ScriptedLLM, call, calls, user_state

pytestmark = [
    pytest.mark.docker,
    pytest.mark.asyncio(loop_scope="module"),
    pytest.mark.xdist_group("docker"),
]

IMAGE = "ubuntu:24.04"
AGENT = "sandboxed_project:agent"
WORKER = "sandboxed_project:worker"
MODEL = "gpt-4o-mini"
REAL_KEY = os.getenv("OPENAI_API_KEY")


@pytest.fixture(scope="module")
def secrets() -> dict[str, str]:
    """Secrets of the host: never used by the test, so finding one is a leak."""
    names = ("OPENAI_API_KEY", "DB_PASSWORD", "DOTENV_KEY")
    return {name: f"canary-{uuid.uuid4().hex}" for name in names}


@pytest.fixture(scope="module")
def project(tmp_path_factory, secrets) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("project")
    shutil.copy(Path(__file__).with_name("agents.py"), root / "sandboxed_project.py")
    (root / ".env").write_text(f"DOTENV_KEY={secrets['DOTENV_KEY']}\n")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OPENAI_API_KEY", secrets["OPENAI_API_KEY"])
        patch.setenv("DB_PASSWORD", secrets["DB_PASSWORD"])
        yield root
    sys.modules.pop("sandboxed_project", None)


@pytest.fixture(scope="module")
async def sandbox(project) -> AsyncIterator[Sandbox]:
    async with Sandbox(DockerBackend(IMAGE), project=project) as box:
        yield box


def tool_results(state: State) -> dict[str, ToolCallResultMessage]:
    return {
        m.tool_call_id: m
        for m in state.messages
        if isinstance(m, ToolCallResultMessage)
    }


def agent_of(sandbox: Sandbox, llm) -> Agent:
    """The agent, answered by `llm`."""
    agent = sandbox.agent(AGENT)
    assert type(agent) is Agent
    agent.llm = llm
    agent._loop = agent._make_loop()
    return agent


async def test_an_unmodified_agent_completes_a_task(sandbox):
    llm = ScriptedLLM(
        call("ShellTool_run", {"command": "printf 'a\\nb\\n' > data.txt; pwd"}, "c1"),
        calls(
            ("FilesystemTool_read_file", {"path": "data.txt"}, "c2"),
            ("count_lines", {"path": "data.txt"}, "c3"),
        ),
        call("FilesystemTool_write_file", {"path": "n.txt", "content": "2"}, "c4"),
        "There are 2 lines.",
    )
    state = user_state("How many lines?")
    answer = await agent_of(sandbox, llm).ainvoke(state)

    assert answer == "There are 2 lines."
    results = tool_results(state)
    assert json.loads(results["c1"].content or "")["stdout"] == "/workspace\n"
    assert results["c2"].content == "a\nb\n"
    assert results["c3"].content == "2"
    assert (await sandbox.exec("cat n.txt")).out == "2"


async def test_there_is_no_network_inside(sandbox):
    await sandbox.install()
    connect = (
        "import socket; socket.create_connection(('1.1.1.1', 443), 3); print('open')"
    )
    resolve = "import socket; print(socket.gethostbyname('api.openai.com'))"
    llm = ScriptedLLM(
        calls(
            ("ShellTool_run", {"command": f'{PYTHON} -c "{connect}"'}, "c1"),
            ("ShellTool_run", {"command": f'{PYTHON} -c "{resolve}"'}, "c2"),
            ("ShellTool_run", {"command": "ls /sys/class/net"}, "c3"),
        ),
        "done",
    )
    state = user_state("Go online")
    await agent_of(sandbox, llm).ainvoke(state)
    results = {k: json.loads(m.content or "") for k, m in tool_results(state).items()}
    assert "Network is unreachable" in results["c1"]["stderr"]
    assert "gaierror" in results["c2"]["stderr"]
    assert "eth0" not in results["c3"]["stdout"]


async def test_curl_fails(project):
    backend = DockerBackend("curlimages/curl:8.11.1", user="root")
    async with Sandbox(backend, project=project) as box:
        by_name = await box.exec("curl -sS -m 5 https://example.com")
        by_address = await box.exec("curl -sS -m 5 http://1.1.1.1")
    assert "Resolving timed out" in by_name.err or by_name.returncode == 6
    assert by_address.returncode == 7


async def test_secrets_stay_on_the_host(sandbox, secrets):
    control = f"canary-{uuid.uuid4().hex}"
    await sandbox.exec(
        f"echo {control} > control.txt; KEY={control} sleep 60 >/dev/null 2>&1 &"
    )
    found: list[str] = []

    async def search(request):
        """Once a tool has run, look in every process and file."""
        if len(request.messages) == 2:
            return call("count_lines", {"path": "control.txt"})
        for value in (control, *secrets.values()):
            result = await sandbox.exec(
                f"grep -aslF {value} /proc/[0-9]*/environ; "
                f"grep -arslF {value} / --exclude-dir=proc --exclude-dir=sys",
                user="root",
            )
            # The search itself holds the value in its arguments, not in its environment.
            found.append(result.out)
        return "done"

    assert os.environ["OPENAI_API_KEY"] == secrets["OPENAI_API_KEY"]
    llm = ScriptedLLM(respond=search)
    await agent_of(sandbox, llm).ainvoke(user_state("x"))
    assert llm.seen[1][-1].content == "1"
    assert "/workspace/control.txt" in found[0]
    assert "/environ" in found[0]
    assert found[1:] == ["", "", ""]
    project = await sandbox.exec(f"ls -A {PROJECT_DIR}", user="root")
    assert "sandboxed_project.py" in project.out
    assert ".env" not in project.out


def test_synchronous_use(project):
    llm = ScriptedLLM(call("count_lines", {"path": "n.txt"}, "c1"), "2")
    with Sandbox(DockerBackend(IMAGE), project=project) as sandbox:
        sandbox.run(sandbox.exec("printf '1\\n2\\n' > n.txt"))
        state = user_state("How many lines?")
        assert agent_of(sandbox, llm).invoke(state) == "2"
    assert tool_results(state)["c1"].content == "2"


@pytest.mark.external
@pytest.mark.skipif(not REAL_KEY, reason="OPENAI_API_KEY is not set")
async def test_a_real_model(sandbox):
    llm = OpenAIChat(MODEL, api_key=REAL_KEY)
    agent = agent_of(sandbox, llm)
    state = user_state(
        "Write the numbers 1 to 7 in seven.txt, one per line. Once it is written, in "
        "a separate step, count its lines with count_lines. Answer with the count only."
    )
    assert "7" in await agent.ainvoke(state)
    lines = (await sandbox.exec("cat seven.txt")).out.split()
    assert lines == [str(n) for n in range(1, 8)]


async def test_closing_the_tools_stops_the_commands_they_left(project):
    async with Sandbox(DockerBackend(IMAGE), project=project) as box:
        shell = box.agent(WORKER).registry["ShellTool_run"]
        await shell.ainvoke(command="sleep 306 > /dev/null 2>&1 &")
        find = "cat /proc/[0-9]*/cmdline | tr '\\0' ' ' | grep -c '[s]leep 306'"
        assert (await box.exec(find)).out == "1\n"

        await box._agents.close()

        assert (await box.exec(find)).out == "0\n"


async def test_closing_the_tools_stops_the_programs_left_open(project):
    async with Sandbox(DockerBackend(IMAGE), project=project) as box:
        start = box.agent(WORKER).registry["ShellTool_start"]
        await start.ainvoke(command="trap '' HUP TERM; sleep 307", wait=0)
        find = "cat /proc/[0-9]*/cmdline | tr '\\0' ' ' | grep -c '[s]leep 307'"
        assert (await box.exec(find)).out == "1\n"

        await box._agents.close()

        assert (await box.exec(find)).out == "0\n"


@pytest.mark.parametrize("path", [AGENT, WORKER])
async def test_cancelling_a_command_stops_it(sandbox, path):
    await sandbox.exec("rm -f on.txt late.txt")
    shell = sandbox.agent(path).registry["ShellTool_run"]
    call = asyncio.create_task(
        shell.ainvoke(command="touch on.txt; (sleep 2; touch late.txt) && true")
    )
    while (await sandbox.exec("test -e on.txt")).returncode:
        await asyncio.sleep(0.05)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await asyncio.sleep(2.5)
    assert (await sandbox.exec("test -e late.txt")).returncode == 1


@pytest.mark.parametrize("path", [AGENT, WORKER])
async def test_a_program_stays_open_between_calls(sandbox, path):
    await sandbox.install()
    tools = sandbox.agent(path).registry
    started = await tools["ShellTool_start"].ainvoke(command=f"{PYTHON} -i")
    session = started["session"]
    await tools["ShellTool_send"].ainvoke(session=session, text="x = 20\n")
    answer = await tools["ShellTool_send"].ainvoke(
        session=session, text="print(x + 22)\n"
    )
    assert "42" in answer["output"]
    # Not together: Python may see an interrupt at its prompt only with the next line.
    await tools["ShellTool_send"].ainvoke(
        session=session, text="import time; time.sleep(60)\n", wait=0.5
    )
    interrupted = await tools["ShellTool_send"].ainvoke(session=session, text="\u0003")
    assert "KeyboardInterrupt" in interrupted["output"]
    await tools["ShellTool_stop"].ainvoke(session=session)


async def test_tools_run_in_a_sandbox_from_a_snapshot(project):
    async with Sandbox(DockerBackend(IMAGE), project=project) as box:
        await (
            box.agent(AGENT)
            .registry["ShellTool_run"]
            .ainvoke(command="printf 'a\\nb\\n' > data.txt")
        )
        await box.exec(f"touch {PROJECT_DIR}/stale.py", user="root")
        image = await box.snapshot()
    try:
        async with Sandbox(image, project=project) as copy:
            count = copy.agent(AGENT).registry["count_lines"]
            assert await count.ainvoke(path="data.txt") == 2
            listed = await copy.exec(f"ls {PROJECT_DIR}")
            assert "stale.py" not in listed.out
    finally:
        subprocess.run(["docker", "rmi", "-f", image], capture_output=True)


async def test_the_container_is_removed(project):
    backend = DockerBackend(IMAGE)
    async with Sandbox(backend, project=project):
        pass
    process = await asyncio.create_subprocess_exec(
        "docker", "container", "inspect", backend.name,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )  # fmt: skip
    assert await process.wait() != 0


async def test_tools_made_anywhere_run_in_the_container(project, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(project)
    skill = tmp_path / "skills/greet/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: greet\ndescription: Greets.\n---\nHi\n")
    (project / "prices.csv").write_text("1,2\n")
    seen: list[str] = []

    module = importlib.import_module("sandboxed_project")
    agent = module.make_agent(seen, tmp_path / "skills")
    async with Sandbox(
        IMAGE, project=project, include=["prices.csv"], env={"TOKEN": "t"}
    ) as box:
        tools = box.agent(agent).registry
        path = f"{PROJECT_DIR}/prices.csv"
        assert await tools["look"].ainvoke(path) == ["1,2\n", "t", "none"]
        assert len(await tools["look"].ainvoke(path)) == 4
        with pytest.raises(ToolError, match=r"status 3(?s:.*)lost what they kept"):
            await tools["die"].ainvoke()
        assert len(await tools["look"].ainvoke(path)) == 3
        placed = box.agent(agent)._skills[0].skill_dir
        text = await tools["F_read_file"].ainvoke(f"{placed}/SKILL.md")
        assert text.endswith("Hi\n")
    assert seen == []


WORKSPACE = {
    "pyproject.toml": """
[project]
name = "root"
version = "0"
requires-python = ">=3.14"
dependencies = ["member", "six", "ruff", "pygments"]
[tool.uv.workspace]
members = ["packages/*"]
[tool.uv.sources]
member = { workspace = true }
""",
    "packages/member/pyproject.toml": """
[project]
name = "member"
version = "0"
dependencies = ["markupsafe"]
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
""",
    "packages/member/src/member/__init__.py": "import markupsafe\nNAME = 'member'\n",
    "workspace_agent.py": """
import subprocess, sys
import member
from ant_ai import Agent, tool
from ant_ai.llm.integrations.openai_llm import OpenAIChat

@tool
def child() -> str:
    "What a child process of the tool can import."
    code = "import six, markupsafe, ant_ai, member, workspace_agent; print('imported')"
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return member.NAME + " " + ran.stdout + ran.stderr

@tool
def programs() -> str:
    "Programs of the dependencies: a binary and a Python entry point."
    ran = subprocess.run(
        "ruff --version && pygmentize -V", shell=True, capture_output=True, text=True
    )
    return ran.stdout + ran.stderr

agent = Agent(name="a", system_prompt="p", llm=OpenAIChat("m", api_key="k"), tools=[child, programs])
""",
}


@pytest.mark.parametrize("mounted", [True, False], ids=["volume", "copy"])
async def test_a_uv_workspace_and_the_children_of_a_tool(
    tmp_path, monkeypatch, mounted
):
    if not mounted:

        async def nothing(*_):
            pass

        monkeypatch.setattr(RuntimeInstaller, "prepare", nothing)
    monkeypatch.delitem(sys.modules, "workspace_agent", raising=False)
    monkeypatch.delitem(sys.modules, "member", raising=False)
    for name, text in WORKSPACE.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    subprocess.run(["uv", "lock", "-q"], cwd=tmp_path, check=True)
    # What an editable install of the member does.
    monkeypatch.syspath_prepend(tmp_path / "packages/member/src")
    monkeypatch.syspath_prepend(tmp_path)
    pytest.importorskip("markupsafe")
    module = importlib.import_module("workspace_agent")

    async with Sandbox(IMAGE, project=tmp_path) as box:
        agent = box.agent(module.agent)
        imported = await agent.registry["child"].ainvoke()
        programs = await agent.registry["programs"].ainvoke()
        await box.exec(
            "printf '#!/bin/sh\\necho of the image\\n' > /usr/local/bin/ruff"
            " && chmod +x /usr/local/bin/ruff",
            user="root",
        )
        replaced = await agent.registry["programs"].ainvoke()

    assert imported == "member imported\n"
    assert programs.startswith("ruff ")
    assert "Pygments version" in programs
    assert replaced.startswith("of the image\n")
