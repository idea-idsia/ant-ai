from __future__ import annotations

import asyncio
import signal
import threading
from pathlib import Path

import pytest

from ant_ai.environment import Environment
from ant_ai.sandbox import (
    Sandbox,
    SandboxBackend,
    SandboxError,
    SandboxUnavailableError,
)
from ant_ai.sandbox.installer import RuntimeInstaller
from ant_ai.sandbox.integrations.docker import DockerBackend
from ant_ai.sandbox.protocol import Network
from ant_ai.tools.builtins.filesystem_tool import FilesystemTool
from ant_ai.tools.builtins.shell_tool import ShellTool
from tests.unit.sandbox._local import REPO, LocalBackend

AGENT = "tests.unit.sandbox.tool_agents:agent"


class Backend(LocalBackend):
    """Records its life, and fails to start if told to."""

    def __init__(self, workdir: Path, error: Exception | None = None) -> None:
        super().__init__(workdir)
        self.error = error
        self.log: list[str] = []

    async def start(self, *, network: Network) -> None:
        self.log.append(f"start network={network}")
        if self.error:
            raise self.error

    async def close(self) -> None:
        self.log.append("close")


@pytest.fixture(autouse=True)
def installs(monkeypatch) -> list[RuntimeInstaller]:
    """Replaces the installation of the runtime, which `LocalBackend` does not need."""
    done: list[RuntimeInstaller] = []

    async def install(self, backend) -> None:
        done.append(self)

    monkeypatch.setattr(RuntimeInstaller, "install", install)
    return done


@pytest.fixture
async def sandbox(tmp_path):
    async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        yield box


def test_local_backend_is_a_backend(tmp_path):
    assert isinstance(LocalBackend(tmp_path), SandboxBackend)


async def test_starts_and_closes_the_backend(tmp_path, installs):
    backend = Backend(tmp_path)
    async with Sandbox(backend) as box:
        assert (await box.exec("echo hi")).out == "hi\n"
    assert backend.log == ["start network=False", "close"]
    assert installs == []


async def test_closes_after_a_failed_start(tmp_path):
    backend = Backend(tmp_path, SandboxError("no isolation"))
    with pytest.raises(SandboxError, match="no isolation"):
        async with Sandbox(backend):
            raise AssertionError("must not start")
    assert backend.log[-1] == "close"


async def test_copies_files(sandbox, tmp_path):
    source = tmp_path / "a.txt"
    source.write_text("x")
    await sandbox.upload(source, str(tmp_path / "in" / "a.txt"))
    await sandbox.download(str(tmp_path / "in"), tmp_path / "out")
    assert (tmp_path / "out" / "a.txt").read_text() == "x"


async def test_the_runtime_is_installed_once_by_the_first_call(sandbox, installs):
    first, second = sandbox.agent(AGENT), sandbox.agent(AGENT)
    assert installs == []
    await asyncio.gather(
        *(agent.registry["pid"].ainvoke() for agent in (first, first, second))
    )
    assert len(installs) == 1


async def test_only_agents_can_be_named(sandbox):
    with pytest.raises(TypeError, match="not an agent"):
        sandbox.agent("tests.unit.sandbox.tool_agents:pid")


async def test_closing_kills_what_runs_inside(tmp_path):
    pid_file = tmp_path / "child.pid"
    async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        running = asyncio.create_task(box.agent(AGENT).registry["hang"].ainvoke())
        async with asyncio.timeout(20):
            while not pid_file.exists() or not pid_file.read_text():
                await asyncio.sleep(0.02)
    with pytest.raises(SandboxError, match="closed"):
        await running
    alive = await LocalBackend(tmp_path).exec(f"ps -o stat= -p {pid_file.read_text()}")
    assert alive.out.strip() in ("", "Z")


def test_synchronous_use(tmp_path, installs):
    backend = Backend(tmp_path)
    with Sandbox(backend, project=REPO) as box:
        assert box.run(box.exec("echo hi")).out == "hi\n"
    assert backend.log == ["start network=False", "close"]
    assert installs == []


def test_synchronous_use_closes_after_errors(tmp_path):
    backend = Backend(tmp_path, SandboxError("no isolation"))
    with pytest.raises(SandboxError, match="no isolation"), Sandbox(backend):
        raise AssertionError("must not start")
    assert backend.log[-1] == "close"

    backend = Backend(tmp_path)
    with pytest.raises(KeyError), Sandbox(backend):
        raise KeyError
    assert backend.log[-1] == "close"


async def test_synchronous_use_is_refused_in_async_code(sandbox, tmp_path):
    with pytest.raises(RuntimeError, match="async with"), Sandbox(Backend(tmp_path)):
        raise AssertionError("must not start")
    with pytest.raises(RuntimeError, match="use `await`"):
        sandbox.run(sandbox.exec("echo hi"))


class SlowBackend(Backend):
    """Takes a while to start and close, and is interrupted during one of the two."""

    def __init__(self, workdir: Path, interrupted: str) -> None:
        super().__init__(workdir)
        self._interrupted = interrupted

    async def _pause(self, step: str) -> None:
        if step == self._interrupted:
            signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
        await asyncio.sleep(0.2)

    async def start(self, *, network: Network) -> None:
        await self._pause("start")
        self.log.append("started")

    async def close(self) -> None:
        await self._pause("close")
        self.log.append("closed")


@pytest.fixture
def ctrl_c():
    """Python's own handling of Ctrl-C, which the workers of pytest-xdist turn off."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


@pytest.mark.usefixtures("ctrl_c")
def test_an_interrupted_start_still_closes(tmp_path):
    backend = SlowBackend(tmp_path, "start")
    with pytest.raises(KeyboardInterrupt), Sandbox(backend, project=REPO):
        raise AssertionError("must not start")
    assert "started" not in backend.log
    assert backend.log[-1] == "closed"


@pytest.mark.usefixtures("ctrl_c")
def test_an_interrupted_close_is_completed(tmp_path):
    backend = SlowBackend(tmp_path, "close")
    with pytest.raises(KeyboardInterrupt), Sandbox(backend, project=REPO):
        pass
    assert backend.log == ["started", "closed"]


async def test_a_cancelled_close_is_completed(tmp_path):
    backend = SlowBackend(tmp_path, "nothing")

    async def use() -> None:
        async with Sandbox(backend, project=REPO):
            asyncio.get_running_loop().call_later(0.05, task.cancel)

    task = asyncio.create_task(use())
    with pytest.raises(asyncio.CancelledError):
        await task
    assert backend.log == ["started", "closed"]


def test_the_project_is_found(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")
    box = Sandbox(LocalBackend(tmp_path))
    assert box.project == (tmp_path / "sub").resolve()
    assert Sandbox(LocalBackend(tmp_path), project=tmp_path).project == (
        tmp_path.resolve()
    )
    (tmp_path / "pyproject.toml").touch()
    box = Sandbox(LocalBackend(tmp_path))
    monkeypatch.chdir("/")
    assert box.project == tmp_path.resolve()


def test_variables_come_from_a_mapping_or_a_file(tmp_path):
    (tmp_path / ".env").write_text("# c\nexport A='x y'\nB=2\nEMPTY\n")
    backend = Sandbox("ubuntu:24.04", env=tmp_path / ".env").backend
    assert isinstance(backend, DockerBackend)
    assert backend._env == {"A": "x y", "B": "2"}
    backend = Sandbox("ubuntu:24.04", env={"A": "1"}).backend
    assert isinstance(backend, DockerBackend)
    assert backend._env == {"A": "1"}
    with pytest.raises(FileNotFoundError, match="no file"):
        Sandbox("ubuntu:24.04", env=str(tmp_path / "none"))
    with pytest.raises(ValueError, match="to the backend"):
        Sandbox(LocalBackend(tmp_path), env={"A": "1"})


async def test_bound_tools_need_no_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    async with Sandbox(LocalBackend(tmp_path)) as box:
        assert (await ShellTool(env=box).run("echo hi"))["stdout"] == "hi\n"


def test_an_image_name_is_a_docker_backend(tmp_path):
    backend = Sandbox("ubuntu:24.04", project=tmp_path).backend
    assert isinstance(backend, DockerBackend)
    assert backend.image == "ubuntu:24.04"


def test_a_sandbox_opens_once(tmp_path):
    backend = Backend(tmp_path)
    box = Sandbox(backend, project=REPO)
    with box:
        with pytest.raises(RuntimeError, match="only be opened once"), box:
            raise AssertionError("must not start")
        assert box.run(box.exec("echo hi")).out == "hi\n"
    with pytest.raises(RuntimeError, match="only be opened once"), box:
        raise AssertionError("must not start")
    assert backend.log == ["start network=False", "close"]


@pytest.mark.parametrize(
    ("network", "passed"),
    [([], False), (["PyPI.org", "*.a.com"], ("pypi.org", "*.a.com")), (True, True)],
)
async def test_the_network_is_passed_on(tmp_path, network, passed):
    backend = Backend(tmp_path)
    async with Sandbox(backend, project=REPO, network=network):
        pass
    assert backend.log[0] == f"start network={passed}"


@pytest.mark.parametrize(
    "network", ["pypi.org", ["https://pypi.org"], ["pypi.org:443"], ["*"], ["a.*.org"]]
)
def test_only_names_of_hosts_are_allowed(tmp_path, network):
    with pytest.raises(ValueError, match="host"):
        Sandbox(LocalBackend(tmp_path), project=REPO, network=network)


async def test_a_backend_without_snapshots_is_reported(sandbox):
    with pytest.raises(SandboxError, match="LocalBackend cannot save"):
        await sandbox.snapshot()


async def test_setup_runs_before_the_sandbox_is_used(tmp_path):
    async with Sandbox(
        Backend(tmp_path), project=REPO, setup=["echo ready > marker"]
    ) as box:
        assert await box.read_file("marker") == b"ready\n"


async def test_a_failed_setup_closes_the_sandbox(tmp_path):
    backend = Backend(tmp_path)
    with pytest.raises(SandboxError, match="Setup command failed: false"):
        async with Sandbox(backend, project=REPO, setup=["false"]):
            raise AssertionError("must not start")
    assert backend.log[-1] == "close"


async def test_the_runtime_can_be_built_at_the_start(tmp_path, installs):
    async with Sandbox(Backend(tmp_path), project=REPO, runtime=True):
        assert len(installs) == 1


async def test_a_sandbox_is_an_environment(sandbox):
    assert isinstance(sandbox, Environment)
    await sandbox.write_file("dir/a.txt", b"\x00bytes")
    assert await sandbox.read_file("dir/a.txt") == b"\x00bytes"
    archive = await sandbox.pack("dir")
    await sandbox.unpack("copy", archive)
    assert await sandbox.read_file("copy/a.txt") == b"\x00bytes"
    assert await sandbox.alive()


async def test_tools_bound_to_a_sandbox_act_on_it_from_here(sandbox, tmp_path):
    shell = ShellTool(env=sandbox)
    files = FilesystemTool(env=sandbox)
    assert shell.is_host_only and files.is_host_only
    assert not ShellTool().is_host_only
    await files.write_file("note.txt", "hello")
    assert (await shell.run("cat note.txt"))["stdout"] == "hello"
    assert (tmp_path / "note.txt").read_text() == "hello"


async def test_run_works_from_another_thread(sandbox):
    result = await asyncio.to_thread(sandbox.run, sandbox.exec("echo hi"))
    assert result.out == "hi\n"


async def test_a_closed_sandbox_is_unavailable(tmp_path):
    async with Sandbox(LocalBackend(tmp_path), project=REPO) as box:
        pass
    with pytest.raises(SandboxUnavailableError, match="closed"):
        await box.exec("true")


def test_run_is_refused_in_the_thread_of_the_sandbox(tmp_path):
    with Sandbox(LocalBackend(tmp_path), project=REPO) as box:

        async def helper() -> None:
            box.run(box.exec("true"))

        with pytest.raises(RuntimeError, match="use `await`"):
            box.run(helper())
