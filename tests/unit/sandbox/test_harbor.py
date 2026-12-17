from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")

from harbor.environments.base import ExecResult as HarborResult
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import NetworkMode, NetworkPolicy

from ant_ai.agent import Agent
from ant_ai.agent.subagent import SubagentTool
from ant_ai.core.events import FinalAnswerEvent, MaxStepsReachedEvent
from ant_ai.core.message import Message
from ant_ai.core.response import ChatLLMResponse
from ant_ai.core.types import State
from ant_ai.sandbox.integrations import harbor
from ant_ai.sandbox.integrations._metering import (
    BudgetExceededError,
    Meter,
    MeteredLLM,
    metered as metered_agent,
)
from ant_ai.sandbox.integrations.harbor import (
    AntAgent,
    AntAgentOptions,
    HarborBackend,
)
from ant_ai.sandbox.protocol import SandboxBackend, SandboxError

COMMIT0 = Path(__file__).parents[3] / "examples/benchmarks/commit0/template"


class FakeEnvironment:
    """Runs commands on this machine, with both outputs in one as Harbor's Docker does."""

    def __init__(
        self,
        root: Path,
        mode: NetworkMode = NetworkMode.NO_NETWORK,
        hosts: tuple[str, ...] = (),
    ) -> None:
        self.root = root
        self.network_policy = NetworkPolicy(
            network_mode=mode, allowed_hosts=list(hosts)
        )
        self.users: list[str | None] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.users.append(user)
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", command, cwd=self.root, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )  # fmt: skip
        stdout, _ = await process.communicate()
        return HarborResult(stdout=stdout.decode(), return_code=process.returncode or 0)

    async def is_dir(self, path, user=None):
        return Path(path).is_dir()

    async def upload_file(self, source, target):
        self.copied = (source, target)
        if Path(source).is_file():
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, target)

    async def download_file(self, source, target):
        self.copied = (source, target)
        if Path(source).is_file():
            shutil.copy(source, target)

    async def upload_dir(self, source, target):
        self.copied = (source, target)

    download_dir = upload_dir


class FakeLLM:
    model = "gpt-5-mini"
    api_key = None
    api_base = None

    async def ainvoke(self, messages, *, ctx=None, tools=None, response_format=None):
        return ChatLLMResponse(
            message=Message(role="assistant", content="hi"),
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 40},
            },
        )


@pytest.fixture
async def backend(tmp_path: Path) -> HarborBackend:
    backend = HarborBackend(FakeEnvironment(tmp_path))
    await backend.start(network=False)
    return backend


async def test_start_finds_the_workdir(backend: HarborBackend, tmp_path: Path):
    assert isinstance(backend, SandboxBackend)
    assert Path(backend.workdir).resolve() == tmp_path.resolve()


async def test_copies_resolve_links_and_relative_paths(
    backend: HarborBackend, tmp_path: Path
):
    (tmp_path / "real.txt").write_text("x")
    (tmp_path / "link.txt").symlink_to("real.txt")

    await backend.upload(tmp_path / "link.txt", "in.txt")
    assert backend._environment.copied == (
        (tmp_path / "real.txt").resolve(),
        f"{backend.workdir}/in.txt",
    )
    await backend.download("real.txt", tmp_path / "out.txt")
    assert backend._environment.copied[0] == f"{backend.workdir}/real.txt"


@pytest.mark.parametrize("mode", [NetworkMode.PUBLIC, NetworkMode.ALLOWLIST])
async def test_start_refuses_a_network_that_is_not_off(tmp_path: Path, mode):
    backend = HarborBackend(FakeEnvironment(tmp_path, mode))
    with pytest.raises(SandboxError, match=mode.value):
        await backend.start(network=False)
    await backend.start(network=True)


async def test_start_compares_the_allowlists(tmp_path: Path):
    environment = FakeEnvironment(tmp_path, NetworkMode.ALLOWLIST, ("a.com",))
    await HarborBackend(environment).start(network=["a.com", "b.com"])
    with pytest.raises(SandboxError, match="allowlist"):
        await HarborBackend(environment).start(network=["b.com"])
    public = FakeEnvironment(tmp_path, NetworkMode.PUBLIC)
    with pytest.raises(SandboxError, match="allowlist"):
        await HarborBackend(public).start(network=["a.com"])


async def test_output_comes_at_the_end(backend: HarborBackend):
    pieces: list[str] = []
    await backend.exec("echo out; echo err >&2", on_output=pieces.append)
    assert pieces == ["out\nerr\n"]


def test_workdir_needs_a_start(tmp_path: Path):
    with pytest.raises(SandboxError, match="not started"):
        _ = HarborBackend(FakeEnvironment(tmp_path)).workdir


@pytest.mark.parametrize(
    ("command", "stdout", "stderr", "returncode"),
    [
        ("echo out; echo err >&2; exit 3", "out\n", "err\n", 3),
        ("printf 'no newline'", "no newline", "", 0),
        ('echo "it\'s $((1 + 1))"', "it's 2\n", "", 0),
        ("exit 7", "", "", 7),
    ],
)
async def test_exec(backend: HarborBackend, command, stdout, stderr, returncode):
    result = await backend.exec(command)
    assert (result.out, result.err, result.returncode) == (stdout, stderr, returncode)


async def test_exec_passes_env_and_user(backend: HarborBackend):
    result = await backend.exec("echo $NAME", env={"NAME": "ant"}, user="agent")
    assert result.out == "ant\n"
    assert "agent" in backend._environment.users


async def test_what_a_command_wrote_is_read_as_its_user(backend: HarborBackend):
    users = backend._environment.users
    users.clear()
    await backend.exec("echo hi", user="agent")
    await backend.exec("sleep 5", user="agent", timeout=0.2)
    assert set(users) == {"agent"}


async def test_a_file_the_agent_may_not_read_is_refused(
    backend: HarborBackend, tmp_path: Path
):
    (tmp_path / "hidden").write_text("x")
    (tmp_path / "hidden").chmod(0)
    with pytest.raises(PermissionError):
        await backend.read_file("hidden")


async def test_exec_times_out_with_the_output_so_far(backend: HarborBackend):
    result = await backend.exec("echo early; sleep 5", timeout=0.5)
    assert (result.timed_out, result.returncode, result.out) == (True, None, "early\n")


async def test_exec_takes_stdin_cwd_and_cuts_long_output(
    backend: HarborBackend, tmp_path: Path
):
    (tmp_path / "sub").mkdir()
    result = await backend.exec("cat; pwd", stdin=b"in\n", cwd="sub")
    assert result.out.splitlines() == ["in", str((tmp_path / "sub").resolve())]
    cut = await backend.exec("printf 'a%.0s' $(seq 100)", max_output=10)
    assert (cut.out, cut.stdout_omitted) == ("a" * 10, 90)


async def test_files_round_trip(backend: HarborBackend):
    await backend.write_file("dir/a.bin", b"\x00\xff")
    assert await backend.read_file("dir/a.bin") == b"\x00\xff"
    with pytest.raises(FileNotFoundError):
        await backend.read_file("missing")


async def test_writing_keeps_the_mode(backend: HarborBackend, tmp_path: Path):
    script = tmp_path / "run.sh"
    script.write_text("old")
    script.chmod(0o755)
    await backend.write_file("run.sh", b"new")
    assert (script.read_text(), script.stat().st_mode & 0o777) == ("new", 0o755)


async def test_archives_round_trip(backend: HarborBackend, tmp_path: Path):
    await backend.write_file("dir/a.bin", b"\x00\xff")
    await backend.unpack("copy", await backend.pack("dir"))
    assert (tmp_path / "copy/a.bin").read_bytes() == b"\x00\xff"
    with pytest.raises(OSError):
        await backend.pack("missing")


async def test_a_meter_adds_up_and_prices():
    meter = Meter()
    for _ in range(2):
        await MeteredLLM(FakeLLM(), meter).ainvoke([])
    context = AgentContext()
    harbor.report(meter, context)
    assert (context.n_input_tokens, context.n_cache_tokens) == (200, 80)
    assert context.n_output_tokens == 20
    assert context.cost_usd is not None and context.cost_usd > 0
    assert list(context.model_usage or {}) == ["gpt-5-mini"]


async def test_a_meter_without_a_known_price():
    inner = FakeLLM()
    inner.model = "unknown-model"
    meter = Meter()
    await MeteredLLM(inner, meter).ainvoke([])
    context = AgentContext()
    harbor.report(meter, context)
    assert context.n_output_tokens == 10
    assert context.cost_usd is None


@pytest.mark.parametrize("budget", [{"max_tokens": 110}, {"max_llm_calls": 1}])
async def test_a_spent_budget_stops_the_next_call(budget):
    llm = MeteredLLM(FakeLLM(), Meter(**budget))
    await llm.ainvoke([])
    with pytest.raises(BudgetExceededError):
        await llm.ainvoke([])


def test_nested_agents_are_metered_too():
    helper = Agent(name="h", system_prompt="", llm=FakeLLM())
    lead = Agent(name="a", system_prompt="", llm=FakeLLM(), tools=[helper])
    metered = metered_agent(lead, Meter(), None)
    for agent in (metered, metered.registry["h"]._source.agent):
        assert isinstance(agent.llm, MeteredLLM)
        assert agent._loop.reason_step.llm is agent.llm


async def test_metering_leaves_the_agents_of_other_trials_alone():
    inner = Agent(name="inner", system_prompt="", llm=FakeLLM())
    helper = Agent(name="h", system_prompt="", llm=FakeLLM(), tools=[inner])
    lead = Agent(name="a", system_prompt="", llm=FakeLLM(), tools=[helper])
    meters = [Meter(max_llm_calls=1) for _ in range(2)]
    for meter in meters:
        metered = metered_agent(lead, meter, None)
        nested = metered.registry["h"]._source.agent
        await nested.registry["inner"].ainvoke(message="x")
    assert [meter.calls for meter in meters] == [1, 1]
    for agent in (lead, helper, inner):
        assert isinstance(agent.llm, FakeLLM)


async def test_subagents_of_a_metered_agent_are_metered():
    lead = Agent(
        name="a", system_prompt="", llm=FakeLLM(), tools=[SubagentTool()], planning=True
    )
    meter = Meter()
    metered = metered_agent(lead, meter, None)
    await metered.registry["subagent"].ainvoke(name="s", task="t", tools=[])
    assert meter.calls == 1
    assert metered._delegable_tools() == {}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("pandas>=2,<3", ["pandas>=2,<3"]),
        ("pandas>=2, <3, numpy", ["pandas>=2, <3", "numpy"]),
        ("a[x,y]>1,!=2,b[z],c", ["a[x,y]>1,!=2", "b[z]", "c"]),
        (["a>1,<2"], ["a>1,<2"]),
    ],
)
def test_requirements_option(value, expected):
    options = AntAgentOptions.model_validate({"agent": "m:a", "requirements": value})
    assert options.requirements == expected


class FakeAgent(Agent):
    """Yields the events of `FakeSandbox`, raising those that are errors."""

    async def stream(self, state, *, max_steps=10, ctx=None, response_schema=None):
        for event in FakeSandbox.events:
            if isinstance(event, Exception):
                raise event
            yield event


class FakeSandbox:
    """Stands for `Sandbox`."""

    events: list = []

    def __init__(self, backend, **options) -> None:
        self.options = options
        self.project = Path(__file__).parents[3]
        self.closed = False
        self.installed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> None:
        self.closed = True

    async def install(self) -> None:
        self.installed = True

    def agent(self, path: str, **options):
        self.agent_options = options
        return FakeAgent(name="a", system_prompt="", llm=FakeLLM())


@pytest.fixture
def ant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AntAgent:
    monkeypatch.setattr(harbor, "Sandbox", FakeSandbox)
    return AntAgent(
        logs_dir=tmp_path / "logs", agent="m:a", host_tools="x, y,", max_tokens=9
    )


@pytest.mark.parametrize(
    ("events", "stopped"),
    [
        ([FinalAnswerEvent(content="done")], "finished"),
        ([MaxStepsReachedEvent()], "max_steps"),
        ([FinalAnswerEvent(content="a"), BudgetExceededError("spent")], "spent"),
    ],
)
async def test_ant_agent_run(ant: AntAgent, monkeypatch, events, stopped):
    monkeypatch.setattr(FakeSandbox, "events", events)
    context = AgentContext()
    await ant.setup(SimpleNamespace())
    await ant.run("Do it", SimpleNamespace(), context)

    assert context.metadata == {
        "stopped": stopped,
        "llm_calls": 0,
        "usage_by_agent": {},
    }
    assert ant._sandbox.closed
    assert ant._sandbox.agent_options["host_tools"] == ["x", "y"]
    logged = (ant.logs_dir / "events.jsonl").read_text().splitlines()
    assert json.loads(logged[0])["kind"] == events[0].kind


async def test_ant_agent_raises_a_failed_run(ant: AntAgent, monkeypatch):
    monkeypatch.setattr(FakeSandbox, "events", [SandboxError("broken")])
    await ant.setup(SimpleNamespace())
    context = AgentContext()
    with pytest.raises(SandboxError, match="broken"):
        await ant.run("Do it", SimpleNamespace(), context)
    assert ant._sandbox.closed
    assert context.metadata["stopped"] == "error"


def test_ant_agent_needs_an_agent_or_a_run(tmp_path: Path):
    with pytest.raises(ValueError, match="one of `agent` and `run`"):
        AntAgent(logs_dir=tmp_path)
    with pytest.raises(ValueError, match="one of `agent` and `run`"):
        AntAgent(logs_dir=tmp_path, agent="m:a", run="m:run")


async def team(instruction: str, sandbox) -> str:
    """A `run` function: one agent, metered, answering the instruction."""
    agent = harbor.metered(Agent(name="solo", system_prompt="", llm=FakeLLM()))
    await agent.ainvoke(State(messages=[Message(role="user", content=instruction)]))
    return "done"


async def test_ant_agent_runs_a_function(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(harbor, "Sandbox", FakeSandbox)
    ant = AntAgent(
        logs_dir=tmp_path / "logs", run="tests.unit.sandbox.test_harbor:team"
    )
    await ant.setup(SimpleNamespace())
    context = AgentContext()
    await ant.run("Do it", SimpleNamespace(), context)
    assert not ant._sandbox.installed
    metadata = context.metadata or {}
    assert (metadata["stopped"], metadata["llm_calls"]) == ("finished", 1)
    assert metadata["usage_by_agent"]["solo"]["calls"] == 1
    assert context.n_output_tokens == 10


def test_metered_outside_a_run_is_the_agent_itself():
    agent = Agent(name="solo", system_prompt="", llm=FakeLLM())
    assert harbor.metered(agent) is agent


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.mark.parametrize("test_dir", ["lib/", "lib/checks", "tests/"])
def test_commit0_restores_the_tests(tmp_path: Path, test_dir: str):
    files = {
        "lib/code.py": "stub",
        "lib/tests/test_code.py": "original",
        "lib/checks/helpers.py": "original",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    _git(tmp_path, "init")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "base")

    (tmp_path / "lib/code.py").write_text("solved")
    (tmp_path / "lib/tests/test_code.py").write_text("fooled")
    (tmp_path / "lib/checks/helpers.py").write_text("fooled")
    (tmp_path / "lib/conftest.py").write_text("fooled")
    subprocess.run(
        [sys.executable, COMMIT0 / "restore.py", "lib", test_dir],
        cwd=tmp_path,
        check=True,
    )

    assert (tmp_path / "lib/code.py").read_text() == "solved"
    assert (tmp_path / "lib/tests/test_code.py").read_text() == "original"
    assert not (tmp_path / "lib/conftest.py").exists()
    helpers = (tmp_path / "lib/checks/helpers.py").read_text()
    assert helpers == ("original" if test_dir == "lib/checks" else "fooled")


def test_commit0_scores_the_expected_tests_only(tmp_path: Path):
    report = {
        "tests": [
            {"nodeid": "t.py::a", "call": {"outcome": "passed"}},
            {"nodeid": "t.py::b", "call": {"outcome": "failed"}},
            {"nodeid": "t.py::added", "call": {"outcome": "passed"}},
        ]
    }
    (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "ids.txt").write_text("t.py::a\nt.py::b\nt.py::gone\nt.py::c\n")
    subprocess.run(
        [sys.executable, COMMIT0 / "score.py", "report.json", "ids.txt", "reward.json"],
        cwd=tmp_path,
        check=True,
    )
    reward = json.loads((tmp_path / "reward.json").read_text())
    assert reward == {"reward": 0.25, "resolved": 0.0}


@pytest.mark.parametrize(
    "change",
    [
        {"repo": "commit-0/.."},
        {"repo": 'commit-0/x"y'},
        {"base_commit": "main; rm"},
        {"src_dir": "../other"},
        {"test": {"test_dir": "tests", "test_cmd": "pytest; curl x"}},
        {"setup": {"specification": 'x"\nmounts = []'}},
    ],
)
def test_commit0_refuses_unexpected_rows(change: dict):
    spec = importlib.util.spec_from_file_location(
        "generate", COMMIT0.parent / "generate.py"
    )
    assert spec is not None and spec.loader is not None
    generate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generate)
    row = {
        "repo": "commit-0/web3.py",
        "base_commit": "a" * 40,
        "reference_commit": "b" * 40,
        "src_dir": "web3/",
        "test": {"test_dir": "tests/core", "test_cmd": "pytest -p no:cov"},
        "setup": {"specification": "https://example.com/docs"},
    }
    generate.check(row)
    with pytest.raises(ValueError, match="Unexpected"):
        generate.check(row | change)
