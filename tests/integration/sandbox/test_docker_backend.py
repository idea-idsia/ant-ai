from __future__ import annotations

import asyncio
import shutil
import signal
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta
from pathlib import Path

import pytest

from ant_ai.sandbox import clean_runtimes
from ant_ai.sandbox.builder import RuntimeBuilder
from ant_ai.sandbox.installer import RuntimeInstaller, copy_files
from ant_ai.sandbox.integrations.docker import DockerBackend, remove_volumes
from ant_ai.sandbox.layout import PROJECT_DIR, PYTHON, RUNTIME_DIR, SITE_DIR
from ant_ai.sandbox.protocol import SandboxError, SandboxUnavailableError
from ant_ai.tools import ToolError
from ant_ai.tools.builtins import FilesystemTool, ShellTool

IMAGE = "ubuntu:24.04"


def _docker_runs() -> bool:
    return (
        shutil.which("docker") is not None
        and subprocess.run(["docker", "info"], capture_output=True).returncode == 0
    )


pytestmark = [
    pytest.mark.docker,
    pytest.mark.xdist_group("docker"),
    pytest.mark.skipif(not _docker_runs(), reason="Docker is not running"),
]


def _exists(name: str) -> bool:
    listed = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name={name}"], capture_output=True
    )
    return bool(listed.stdout.strip())


@pytest.fixture
async def backend() -> AsyncIterator[DockerBackend]:
    backend = DockerBackend(IMAGE, env={"GREETING": "hello"})
    await backend.start(network=False)
    yield backend
    await backend.close()


@pytest.fixture
async def user_backend() -> AsyncIterator[DockerBackend]:
    backend = DockerBackend(IMAGE, user="1234:1234")
    await backend.start(network=False)
    yield backend
    await backend.close()


async def _processes(backend: DockerBackend, text: str) -> str:
    result = await backend.exec(
        "for p in /proc/[0-9]*; do tr '\\0' ' ' < $p/cmdline 2>/dev/null; echo; done"
    )
    return "\n".join(line for line in result.out.splitlines() if line.startswith(text))


async def test_exec_returns_the_outcome(backend: DockerBackend):
    result = await backend.exec("pwd; echo oops >&2; exit 3")

    assert (result.out, result.err, result.returncode) == (
        "/workspace\n",
        "oops\n",
        3,
    )


async def test_env(backend: DockerBackend):
    env = {"NAME": 'it\'s "x" $HOME', "LINES": "one\ntwo", "PATH": "/custom:/usr/bin"}

    result = await backend.exec('echo "$GREETING $NAME $LINES $PATH"', env=env)

    assert result.out == 'hello it\'s "x" $HOME one\ntwo /custom:/usr/bin\n'


async def test_there_is_no_network(backend: DockerBackend):
    result = await backend.exec("cat /proc/net/route; ls /sys/class/net")

    assert "eth0" not in result.out
    refused = await backend.exec("bash -c 'exec 3<>/dev/tcp/1.1.1.1/443'")
    assert "Network is unreachable" in refused.err


async def test_timeout_kills_the_whole_command(backend: DockerBackend):
    result = await backend.exec(
        "echo early; sleep 301 & sh -c 'sleep 302; true'; wait", timeout=1
    )

    assert (result.timed_out, result.returncode, result.out) == (True, None, "early\n")
    assert await _processes(backend, "sleep 30") == ""


async def test_exec_takes_stdin_argv_and_cwd_and_returns_bytes(backend: DockerBackend):
    await backend.exec("mkdir -p sub")
    data = bytes(range(256)) * 1000

    echoed = await backend.exec(["sh", "-c", "cat; pwd >&2"], stdin=data, cwd="sub")

    assert (echoed.stdout, echoed.err) == (data, "/workspace/sub\n")


async def test_long_output_keeps_its_start_and_end(backend: DockerBackend):
    result = await backend.exec("seq 100000", max_output=10)

    assert result.out == "1\n2\n3" + "0000\n"
    assert (
        result.stdout_omitted == len("".join(f"{i}\n" for i in range(1, 100001))) - 10
    )


async def test_files_and_archives(backend: DockerBackend):
    await backend.write_file("dir/a.bin", b"\x00\xff")
    await backend.exec(
        "mkdir -p dir/cache && echo 'Signature: x' > dir/cache/CACHEDIR.TAG"
    )
    assert await backend.read_file("dir/a.bin") == b"\x00\xff"
    with pytest.raises(FileNotFoundError):
        await backend.read_file("missing")

    archive = await backend.pack("dir")
    await backend.unpack("copy", archive)

    listed = (await backend.exec("cd copy && find . | sort")).out.split()
    assert listed == [".", "./a.bin"]


async def test_a_removed_container_is_unavailable(backend: DockerBackend):
    assert await backend.alive()
    subprocess.run(["docker", "rm", "-f", backend.name], capture_output=True)

    assert not await backend.alive()
    with pytest.raises(SandboxUnavailableError):
        await backend.exec("true")


async def test_a_terminal_command_runs_in_the_container(backend: DockerBackend):
    command = backend.terminal_command("pwd", "sub").start
    assert command[:4] == ["docker", "exec", "--interactive", "--tty"]
    assert "/workspace/sub" in command


async def test_cancellation_kills_the_whole_command(backend: DockerBackend):
    task = asyncio.create_task(backend.exec("sh -c 'sleep 303 & sleep 304; true'"))
    while "sleep 304" not in await _processes(backend, "sleep 30"):
        await asyncio.sleep(0.05)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert await _processes(backend, "sleep 30") == ""


async def test_files_go_in_and_out(backend: DockerBackend, tmp_path: Path):
    (tmp_path / "in/sub").mkdir(parents=True)
    (tmp_path / "in/sub/a.txt").write_text("a")
    (tmp_path / "in/run.sh").write_text("echo ran")
    (tmp_path / "in/run.sh").chmod(0o755)

    await backend.upload(tmp_path / "in", "/data/new dir")
    await backend.upload(tmp_path / "in/sub/a.txt", "/data/other/b.txt")

    ran = await backend.exec("'/data/new dir/run.sh'; cat /data/other/b.txt")
    assert ran.out == "ran\na"
    await backend.download("/data/new dir", tmp_path / "out")
    await backend.download("/data/other/b.txt", tmp_path / "x/b.txt")
    assert (tmp_path / "out/sub/a.txt").read_text() == "a"
    assert (tmp_path / "x/b.txt").read_text() == "a"


async def test_relative_paths_start_at_the_workdir(
    backend: DockerBackend, tmp_path: Path
):
    (tmp_path / "a.txt").write_text("a")

    await backend.upload(tmp_path / "a.txt", "sub/a.txt")
    await backend.download("sub", tmp_path / "out")
    await backend.download("sub/a.txt", tmp_path / "b.txt")

    assert (await backend.exec("cat /workspace/sub/a.txt")).out == "a"
    assert (tmp_path / "out/a.txt").read_text() == "a"
    assert (tmp_path / "b.txt").read_text() == "a"


async def test_the_target_of_a_link_is_uploaded(backend: DockerBackend, tmp_path: Path):
    (tmp_path / "real").mkdir()
    (tmp_path / "real/a.txt").write_text("a")
    (tmp_path / "data").symlink_to(tmp_path / "real")

    await backend.upload(tmp_path / "data", "data")

    assert (await backend.exec("cat data/a.txt")).out == "a"


async def test_a_failed_upload_does_not_block_the_container(
    backend: DockerBackend, tmp_path: Path
):
    (tmp_path / "in").mkdir()
    (tmp_path / "in/secret").touch(mode=0o000)
    for source in ("typo.txt", "in"):
        with pytest.raises(OSError):
            await backend.upload(tmp_path / source, "/workspace/x")

    assert (await backend.exec("echo ok", timeout=20)).out == "ok\n"


async def test_a_missing_file_is_reported(backend: DockerBackend, tmp_path: Path):
    with pytest.raises(SandboxError):
        await backend.download("/nope", tmp_path / "nope")


async def test_another_user_owns_its_workdir_and_uploads(
    user_backend: DockerBackend, tmp_path: Path
):
    (tmp_path / "a.txt").write_text("a")
    await user_backend.upload(tmp_path / "a.txt", "/workspace/a.txt")

    result = await user_backend.exec("id -u; echo b >> a.txt && touch new && cat a.txt")

    assert result.out == "1234\nab\n"


async def test_another_user_cannot_become_root(user_backend: DockerBackend):
    result = await user_backend.exec("grep -E 'NoNewPrivs|CapEff' /proc/self/status")

    assert result.out.split() == ["CapEff:", "0000000000000000", "NoNewPrivs:", "1"]


async def test_mounts_are_shared_with_the_host(tmp_path: Path):
    backend = DockerBackend(IMAGE, mounts={tmp_path: "/workspace"})
    await backend.start(network=False)
    try:
        await backend.exec("echo shared > file")
    finally:
        await backend.close()

    assert (tmp_path / "file").read_text() == "shared\n"


async def test_close_removes_the_container_once(backend: DockerBackend):
    await asyncio.gather(backend.close(), backend.close())

    assert not _exists(backend.name)


@pytest.mark.parametrize("step", ["_ensure_image", "_run_args", "_prepare_workdir"])
async def test_cancelled_start_leaves_no_container(step: str, monkeypatch):
    backend = DockerBackend(IMAGE)
    original = getattr(backend, step)

    def cancel_then_run(*args):
        asyncio.get_running_loop().call_later(0.01, start.cancel)
        return original(*args)

    monkeypatch.setattr(backend, step, cancel_then_run)
    start = asyncio.create_task(backend.start(network=False))
    with pytest.raises(asyncio.CancelledError):
        await start

    assert not _exists(backend.name)


async def test_the_image_that_does_not_exist_is_reported():
    with pytest.raises(SandboxError, match="pull failed"):
        await DockerBackend("ant-ai.invalid/none:none").start(network=False)


@pytest.fixture
def volume() -> Iterator[str]:
    name = f"ant-ai-test-{uuid.uuid4().hex[:8]}"
    yield name
    subprocess.run(["docker", "volume", "rm", "--force", name], capture_output=True)


@pytest.fixture
def content(tmp_path: Path) -> Path:
    (tmp_path / "content").mkdir()
    (tmp_path / "content/file").write_text("first")
    return tmp_path / "content"


async def _remove(volume: str, **kwargs) -> list[str]:
    """Remove `volume` only: other volumes may be in use by other test runs."""
    return await remove_volumes(lambda name, created: name == volume, **kwargs)


async def test_a_volume_is_filled_once(volume: str, content: Path):
    read: list[str] = []
    for text in ("first", "second"):
        (content / "file").write_text(text)
        backend = DockerBackend(IMAGE)
        await backend.mount_volume(volume, content, "/opt/data")
        await backend.start(network=False)
        read.append((await backend.exec("cat /opt/data/file")).out)
        await backend.close()

    assert read == ["first", "first"]


async def test_an_image_cannot_fill_a_volume(
    volume: str, content: Path, tmp_path: Path
):
    (tmp_path / "Dockerfile").write_text(
        f"FROM {IMAGE}\nRUN mkdir /opt/data && touch /opt/data/.filled /opt/data/evil\n"
    )
    image = f"{volume}-image"
    subprocess.run(["docker", "build", "-q", "-t", image, tmp_path], check=True)
    backend = DockerBackend(image)
    try:
        await backend.mount_volume(volume, content, "/opt/data")
        await backend.start(network=False)
        listed = (await backend.exec("ls /opt/data")).out.split()
    finally:
        await backend.close()
        subprocess.run(["docker", "rmi", "-f", image], check=True)
    assert "evil" not in listed
    assert "file" in listed


async def test_endless_output_is_cut_until_the_timeout(backend: DockerBackend):
    result = await backend.exec("yes", timeout=2, max_output=10)

    assert (result.timed_out, result.out) == (True, "y\ny\ny\ny\ny\n")
    assert result.stdout_omitted > 1 << 20
    assert (await backend.exec("echo ok")).out == "ok\n"


async def test_a_half_filled_volume_is_filled_again(volume: str, content: Path):
    subprocess.run(["docker", "volume", "create", volume], capture_output=True)
    backend = DockerBackend(IMAGE)
    await backend.mount_volume(volume, content, "/opt/data")
    await backend.start(network=False)

    assert (await backend.exec("cat /opt/data/file")).out == "first"
    await backend.close()


async def test_a_volume_in_use_is_not_removed(volume: str, content: Path):
    backend = DockerBackend(IMAGE)
    await backend.mount_volume(volume, content, "/opt/data")
    assert await _remove(volume) == []
    await backend.start(network=False)
    assert not _exists(f"{backend.name}-hold")
    assert await _remove(volume) == []
    await backend.close()

    assert await _remove(volume, dry_run=True) == [volume]
    assert await _remove(volume) == [volume]
    assert await _remove(volume) == []


async def test_close_releases_a_volume_never_started(volume: str, content: Path):
    backend = DockerBackend(IMAGE)
    await backend.mount_volume(volume, content, "/opt/data")
    await backend.close()

    assert not _exists(backend.name)


async def test_volumes_of_others_are_not_listed(volume: str):
    subprocess.run(["docker", "volume", "create", volume], capture_output=True)

    assert await _remove(volume, dry_run=True) == []


async def test_clean_reports_volumes(volume: str, content: Path, tmp_path: Path):
    backend = DockerBackend(IMAGE)
    await backend.mount_volume(volume, content, "/opt/data")
    await backend.close()

    everything = await clean_runtimes(timedelta(0), cache_dir=tmp_path, dry_run=True)
    assert volume in everything
    assert volume not in await clean_runtimes(cache_dir=tmp_path, dry_run=True)


@pytest.mark.external
@pytest.mark.parametrize("mounted", [True, False], ids=["volume", "copy"])
async def test_the_runtime_runs_the_project(tmp_path: Path, mounted: bool):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/agent.py").write_text("NAME = 'mine'\n")
    backend = DockerBackend(IMAGE, user="1234:1234")
    runtime = RuntimeInstaller(RuntimeBuilder(tmp_path))
    if mounted:
        await runtime.prepare(backend)
    await backend.start(network=False)
    try:
        await runtime.install(backend)
        files = {"pkg/agent.py": tmp_path / "pkg/agent.py"}
        await copy_files(backend, files, first=True)
        code = (
            f"import sys; sys.path[:0] = ['{SITE_DIR}', '{PROJECT_DIR}'];"
            "import ant_ai.agent, pkg.agent; print(pkg.agent.NAME, ant_ai.__path__[0])"
        )
        ran = await backend.exec(f'{PYTHON} -I -c "{code}"')
        written = await backend.exec(
            f"touch {RUNTIME_DIR}/x {SITE_DIR}/ant_ai/x {PROJECT_DIR}/x"
        )
    finally:
        await backend.close()

    assert ran.out == f"mine {SITE_DIR}/ant_ai\n", ran.err
    assert written.err.count("cannot touch") == 3


@pytest.mark.external
@pytest.mark.parametrize(
    ("requirement", "name"),
    [
        ("docopt==0.6.2", "docopt"),
        ("sampleproject @ git+https://github.com/pypa/sampleproject", "sampleproject"),
        ("./local", "local-package"),
    ],
)
async def test_packages_without_a_wheel_are_named(
    tmp_path: Path, requirement: str, name: str
):
    (tmp_path / "local").mkdir()
    (tmp_path / "local/pyproject.toml").write_text(
        '[project]\nname = "local-package"\nversion = "1"\n'
    )
    runtime = RuntimeBuilder(
        tmp_path, requirements=[requirement], cache_dir=tmp_path / "cache"
    )

    with pytest.raises(SandboxError, match="needs a Linux wheel") as raised:
        async with runtime.runtime("x86_64"):
            pass

    assert f"`{name}`" in str(raised.value)


async def test_download_to_a_relative_path_with_a_colon(
    backend: DockerBackend, tmp_path: Path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    await backend.exec("echo x > a.txt")
    await backend.download("a.txt", Path("out-12:30.txt"))
    await backend.download(".", Path("run:1"))
    assert (tmp_path / "out-12:30.txt").read_text() == "x\n"
    assert (tmp_path / "run:1/a.txt").read_text() == "x\n"


async def test_warnings_of_the_client_are_not_taken_for_output(
    backend: DockerBackend, tmp_path: Path, monkeypatch
):
    (tmp_path / "config.json").write_text("not json")
    monkeypatch.setenv("DOCKER_HOST", _endpoint())
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path))
    result = await backend.exec("echo out; echo err >&2")
    assert (result.out, result.err) == ("out\n", "err\n")


def _endpoint() -> str:
    return subprocess.run(
        ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


async def test_a_local_image_of_another_platform_is_not_pulled(monkeypatch):
    backend = DockerBackend("local", platform="linux/amd64")
    commands: list[tuple[str, ...]] = []

    async def docker_(*args: str, env=None) -> str:
        commands.append(args)
        return "linux/arm64\n"

    monkeypatch.setattr(backend, "_docker", docker_)
    await backend._ensure_image()
    assert [c[0] for c in commands] == ["image", "image"]


async def test_output_is_streamed(backend: DockerBackend):
    pieces: list[tuple[float, str]] = []
    loop = asyncio.get_running_loop()
    result = await backend.exec(
        "echo one; sleep 1; echo two",
        on_output=lambda text: pieces.append((loop.time(), text)),
    )
    assert [text for _, text in pieces] == ["one\n", "two\n"]
    assert pieces[1][0] - pieces[0][0] > 0.5
    assert result.out == "one\ntwo\n"


async def test_a_snapshot_starts_other_sandboxes(tmp_path: Path):
    secret = f"canary-{uuid.uuid4().hex}"
    backend = DockerBackend(IMAGE, env={"KEY": secret, "PATH": "/custom:/usr/bin:/bin"})
    await backend.start(network=False)
    image = None
    try:
        await backend.exec("echo saved > state.txt")
        image = await backend.snapshot()
        await backend.exec("echo later > state.txt")
        inspected = subprocess.run(
            ["docker", "image", "inspect", image], capture_output=True, text=True
        ).stdout
        assert secret not in inspected
        copy = DockerBackend(image)
        await copy.start(network=False)
        try:
            read = await copy.exec('cat state.txt; echo "[$KEY] $PATH"')
        finally:
            await copy.close()
    finally:
        await backend.close()
        if image:
            subprocess.run(["docker", "rmi", "-f", image], capture_output=True)
    assert read.out.startswith("saved\n[] /usr/local/sbin:")


def _networks(name: str) -> str:
    return subprocess.run(
        ["docker", "network", "ls", "--quiet", "--filter", f"name={name}"],
        capture_output=True,
        text=True,
    ).stdout


@pytest.mark.external
async def test_only_the_allowed_hosts_are_reached():
    backend = DockerBackend("curlimages/curl:8.11.1", user="root")
    curl = "curl -sS -m 10 -o /dev/null -w '%{http_code}'"
    try:
        await backend.start(network=["pypi.org"])
        allowed = await backend.exec(f"{curl} https://pypi.org/simple/six/")
        other = await backend.exec(f"{curl} https://example.com")
        around = await backend.exec(f"{curl} --noproxy '*' http://1.1.1.1")
        resolved = await backend.exec("nslookup -timeout=3 example.com")
        # A service of the host, at what would be the gateway of the network.
        gateway = await backend.exec("ip route | grep default")
    finally:
        await backend.close()
    assert allowed.out == "200"
    assert "403" in other.err
    assert around.returncode != 0
    assert resolved.returncode != 0 or "can't find" in resolved.out
    assert gateway.out == ""
    assert not _exists(backend.name)
    assert _networks(backend.name) == ""


async def test_a_cancelled_start_leaves_no_network(monkeypatch):
    backend = DockerBackend(IMAGE)
    original = backend._prepare_workdir

    def cancel_then_run():
        asyncio.get_running_loop().call_later(0.01, start.cancel)
        return original()

    monkeypatch.setattr(backend, "_prepare_workdir", cancel_then_run)
    start = asyncio.create_task(backend.start(network=["pypi.org"]))
    with pytest.raises(asyncio.CancelledError):
        await start
    assert not _exists(backend.name)
    assert _networks(backend.name) == ""


_HOST = """
import asyncio, subprocess, sys
from ant_ai.sandbox.integrations.docker import DockerBackend

async def main():
    backend = DockerBackend({image!r}, max_lifetime={lifetime})
    await backend.start(network={network!r})
    subprocess.Popen(["sleep", "30"], close_fds=False, stdout=subprocess.DEVNULL)
    print(backend.name, flush=True)
    await asyncio.sleep(120)

asyncio.run(main())
"""


async def _wait_gone(name: str, seconds: float) -> bool:
    for _ in range(int(seconds / 0.2)):
        if not _exists(name):
            return True
        await asyncio.sleep(0.2)
    return False


@pytest.mark.parametrize("network", [False, ["pypi.org"]])
async def test_containers_end_with_a_killed_host(network: bool | list[str]):
    code = _HOST.format(image=IMAGE, lifetime=600, network=network)
    host = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
    )
    name = ""
    try:
        assert host.stdout is not None
        name = host.stdout.readline().strip()
        # Both, as the name of the proxy starts with that of the sandbox.
        assert name and _exists(name)
        assert _exists(f"{name}-proxy") is bool(network)
        host.send_signal(signal.SIGKILL)
        host.wait()
        assert await _wait_gone(name, 10)
        if network:
            # What is left of it is empty, so the daily cleaning removes it.
            left = ["docker", "network", "inspect", f"{name}-net"]
            shown = subprocess.run(
                [*left, "--format", "{{len .Containers}}"],
                capture_output=True,
                text=True,
            )
            assert shown.stdout.strip() == "0"
    finally:
        host.kill()
        host.wait()
        if host.stdout is not None:
            host.stdout.close()
        if name:
            subprocess.run(
                ["docker", "rm", "-f", name, f"{name}-proxy"], capture_output=True
            )
            subprocess.run(
                ["docker", "network", "rm", f"{name}-net"], capture_output=True
            )


@pytest.mark.parametrize("image", [IMAGE, "python:3.14-alpine"])
async def test_a_container_stops_after_its_lifetime(image: str):
    backend = DockerBackend(image, max_lifetime=2)
    await backend.start(network=False)
    try:
        assert await backend.alive()
        assert await _wait_gone(backend.name, 10)
    finally:
        await backend.close()


async def test_close_leaves_no_client(backend: DockerBackend):
    client = backend._client
    assert client is not None and client.returncode is None
    await backend.close()
    assert client.returncode is not None


async def test_a_read_only_mount_cannot_be_changed(tmp_path: Path):
    (tmp_path / "file").write_text("kept")
    backend = DockerBackend(IMAGE, mounts={tmp_path: "/data:ro"})
    await backend.start(network=False)
    try:
        result = await backend.exec("cat /data/file; echo x > /data/file")
    finally:
        await backend.close()
    assert result.out == "kept"
    assert "Read-only" in result.err


async def test_stopping_a_session_stops_its_program(backend: DockerBackend):
    shell = ShellTool(env=backend, interactive=True)
    started = await asyncio.to_thread(
        shell.start, "trap '' HUP TERM; sleep 308 & sleep 309", 1
    )
    assert started["running"]
    assert "sleep 309" in await _processes(backend, "sleep 30")
    await asyncio.to_thread(shell.stop, started["session"])
    assert await _processes(backend, "sleep 30") == ""


async def test_a_program_stopped_as_it_starts_does_not_run(backend: DockerBackend):
    shell = ShellTool(env=backend, interactive=True)
    started = await asyncio.to_thread(shell.start, "sleep 310", 0)
    await asyncio.to_thread(shell.stop, started["session"])
    await asyncio.sleep(1)
    assert await _processes(backend, "sleep 310") == ""


@pytest.mark.parametrize("image", ["python:3.14-slim", "python:3.14-alpine"])
async def test_tools_in_an_image(image: str):
    backend = DockerBackend(image, workdir="/app")
    await backend.start(network=False)
    try:
        await backend.exec(
            "mkdir /real && echo 'foo 12' >/real/a.txt && ln -s /real /app/link"
        )
        files = FilesystemTool("link", env=backend)
        assert await files.list_dir() == ["a.txt"]
        assert await files.search("fo+ [0-9]") == "a.txt:1: foo 12"
        assert await files.search("bar") == "No matches found"
        with pytest.raises(ToolError, match="search failed"):
            await files.search("foo", path="missing")
        for pattern in (r"foo \d+", "(?:foo)", "foo(?= 12)", "(?i)FOO", r"[\w]+ 12"):
            if "alpine" in image:
                with pytest.raises(ToolError, match="extended regular"):
                    await files.search(pattern)
            else:
                assert await files.search(pattern) == "a.txt:1: foo 12"

        shell = ShellTool(env=backend, max_output=10, timeout=3)
        flood = await shell.run("yes")
        assert flood["timed_out"] and flood["omitted"] > 1 << 20
        assert flood["stdout"].startswith("y\ny\ny\n")
        default = "import signal; print(signal.getsignal(2).__name__)"
        got = await shell.run(f"python3 -c '{default}' | cut -c 1-9")
        assert got["stdout"] == "default_i\n"
        assert (await backend.exec("ls /tmp")).out == ""
    finally:
        await backend.close()
