from __future__ import annotations

import os
import socket
import tarfile
from pathlib import Path

import pytest

from ant_ai.sandbox.integrations._tied import run_tied
from ant_ai.sandbox.integrations.docker import (
    DockerBackend,
    _env_file,
    _mount,
    _refuse_docker_socket,
)
from ant_ai.sandbox.protocol import (
    ExecResult,
    SandboxBackend,
    SandboxError,
    VolumeBackend,
)


def _options(args: list[str], option: str) -> list[str]:
    return [args[i + 1] for i, arg in enumerate(args) if arg == option]


def test_is_a_backend_that_can_mount_volumes():
    backend = DockerBackend("ubuntu")

    assert isinstance(backend, SandboxBackend)
    assert isinstance(backend, VolumeBackend)


def test_each_backend_is_its_own_container():
    assert DockerBackend("ubuntu").name != DockerBackend("ubuntu").name


def test_run_args_isolate_the_container():
    args = DockerBackend("ubuntu")._run_args(network=False)

    assert {"--rm", "--init"} <= set(args)
    assert _options(args, "--network") == ["none"]
    assert _options(args, "--security-opt") == ["no-new-privileges"]
    assert "NET_RAW" in _options(args, "--cap-drop")
    assert "--privileged" not in args


def test_run_args_leave_the_network_on_when_asked():
    assert "--network" not in DockerBackend("ubuntu")._run_args(network=True)


def test_run_args_carry_the_options():
    args = DockerBackend(
        "ubuntu",
        user="agent",
        platform="linux/amd64",
        cpus=2,
        memory="4g",
        runtime="runsc",
        cap_drop=["ALL"],
    )._run_args(network=False)

    assert _options(args, "--user") == ["agent"]
    assert _options(args, "--platform") == ["linux/amd64"]
    assert _options(args, "--cpus") == ["2"]
    assert _options(args, "--memory") == _options(args, "--memory-swap") == ["4g"]
    assert _options(args, "--runtime") == ["runsc"]
    assert _options(args, "--cap-drop") == ["ALL"]


async def test_an_old_engine_gets_no_allowlist(monkeypatch):
    backend = DockerBackend("ubuntu")
    commands: list[str] = []

    async def docker_(*args: str, env=None) -> str:
        commands.append(args[0])
        return "1.47\n" if args[0] == "version" else ""

    monkeypatch.setattr(backend, "_docker", docker_)
    with pytest.raises(SandboxError, match="Docker Engine 28"):
        await backend.start(network=["pypi.org"])
    assert "run" not in commands


async def test_a_snapshot_needs_a_started_container():
    with pytest.raises(SandboxError, match="not running"):
        await DockerBackend("ubuntu").snapshot()


def test_relative_mounts_are_resolved(tmp_path: Path, monkeypatch):
    (tmp_path / "repo").mkdir()
    monkeypatch.chdir(tmp_path)

    args = DockerBackend("ubuntu", mounts={"./repo": "/workspace"})._run_args(False)

    source = (tmp_path / "repo").resolve()
    assert _options(args, "--mount") == [f"type=bind,source={source},target=/workspace"]


def test_a_mount_can_be_read_only(tmp_path: Path):
    backend = DockerBackend("ubuntu", mounts={tmp_path: "/data:ro"})
    source = tmp_path.resolve()
    assert _options(backend._run_args(False), "--mount") == [
        f"type=bind,source={source},target=/data,readonly"
    ]


def test_mount_quotes_commas():
    assert _mount("bind", "/a,b", "/c") == 'type=bind,"source=/a,b",target=/c'


def test_env_values_are_not_arguments():
    with _env_file({"KEY": "s3cret", "LINES": "one\ntwo"}) as (args, client_env):
        assert not any("s3cret" in arg or "one" in arg for arg in args)
        path = Path(_options(args, "--env-file")[0])
        assert path.read_text() == "KEY=s3cret\n"
        assert path.stat().st_mode & 0o077 == 0
        assert _options(args, "--env") == ["LINES"]
        assert client_env == {"LINES": "one\ntwo"}
    assert not path.exists()


@pytest.fixture
def engine_socket(monkeypatch):
    # Not `tmp_path`: the path of a socket can only be about 100 bytes long.
    directory = Path(os.path.realpath("/tmp")) / f"ant-ai-{os.getpid()}"
    directory.mkdir()
    path = directory / "docker.sock"
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(path))
    monkeypatch.setenv("DOCKER_HOST", f"unix://{path}")
    yield path
    server.close()
    path.unlink()
    directory.rmdir()


def test_the_docker_socket_is_not_mounted(engine_socket: Path):
    for source in (engine_socket, engine_socket.parent):
        with pytest.raises(SandboxError, match="Refusing to mount"):
            DockerBackend("ubuntu", mounts={source: "/mnt"})


def test_the_socket_of_the_engine_in_use_is_not_mounted(
    engine_socket: Path, monkeypatch
):
    monkeypatch.delenv("DOCKER_HOST")
    _refuse_docker_socket(engine_socket.parent)
    with pytest.raises(SandboxError, match="Refusing to mount"):
        _refuse_docker_socket(engine_socket.parent, f"unix://{engine_socket}\n")


def test_a_long_variable_is_not_put_in_the_env_file():
    value = "x" * 70_000
    with _env_file({"LONG": value}) as (args, client_env):
        assert args == ["--env", "LONG"]
        assert client_env == {"LONG": value}


async def test_close_before_start_does_nothing():
    await DockerBackend("ubuntu", executable="no-such-docker").close()


async def test_missing_docker_is_reported():
    with pytest.raises(SandboxError, match="not installed"):
        await DockerBackend("ubuntu", executable="no-such-docker").start(network=False)


async def test_a_container_that_does_not_start_is_reported(tmp_path: Path):
    script = tmp_path / "docker"
    script.write_text("#!/bin/sh\necho 'no such runtime' >&2\nexit 125\n")
    script.chmod(0o755)
    with pytest.raises(SandboxError, match="docker run failed: no such runtime"):
        await run_tied(str(script), "ubuntu")


async def test_a_container_that_hangs_at_the_start_is_given_up(tmp_path: Path):
    script = tmp_path / "docker"
    script.write_text("#!/bin/sh\nexec sleep 60\n")
    script.chmod(0o755)
    with pytest.raises(SandboxError, match="did not start"):
        await run_tied(str(script), "ubuntu", timeout=0.2)


async def test_missing_mount_is_reported(tmp_path: Path):
    backend = DockerBackend("ubuntu", mounts={tmp_path / "nope": "/workspace"})

    with pytest.raises(SandboxError, match="does not exist"):
        await backend.start(network=False)


@pytest.fixture
def fake_docker(tmp_path: Path, monkeypatch) -> DockerBackend:
    """Logs its arguments, and keeps what `docker cp -` receives."""
    script = tmp_path / "docker"
    script.write_text(
        f'#!/bin/sh\necho "$@" >> {tmp_path}/log\n'
        f'[ "$2" != - ] || cat > {tmp_path}/sent.tar\n'
    )
    script.chmod(0o755)
    backend = DockerBackend("ubuntu", executable=str(script))

    async def exec(command: str, **_) -> ExecResult:
        return ExecResult(returncode=1 if command.startswith("test -d") else 0)

    monkeypatch.setattr(backend, "exec", exec)
    return backend


async def test_a_failed_upload_starts_no_copy(fake_docker, tmp_path: Path, monkeypatch):
    async def spawn(*_, **__):
        raise AssertionError("must not start")

    monkeypatch.setattr(fake_docker, "_spawn", spawn)
    with pytest.raises(FileNotFoundError):
        await fake_docker.upload(tmp_path / "typo.txt", "/workspace/x")

    def unreadable(*_, **__):
        raise PermissionError

    monkeypatch.setattr(tarfile.TarFile, "add", unreadable)
    (tmp_path / "a.txt").touch()
    with pytest.raises(PermissionError):
        await fake_docker.upload(tmp_path / "a.txt", "/workspace/x")


async def test_the_target_of_a_link_is_uploaded(fake_docker, tmp_path: Path):
    (tmp_path / "real").mkdir()
    (tmp_path / "real/a.txt").write_text("a")
    (tmp_path / "data").symlink_to("real")
    (tmp_path / "link.txt").symlink_to("real/a.txt")

    await fake_docker.upload(tmp_path / "data", "/workspace/data")
    with tarfile.open(tmp_path / "sent.tar") as tar:
        assert {m.name: m.issym() for m in tar} == {".": False, "./a.txt": False}
    await fake_docker.upload(tmp_path / "link.txt", "/workspace/b.txt")
    with tarfile.open(tmp_path / "sent.tar") as tar:
        assert tar.getmember("b.txt").isreg()


async def test_relative_paths_start_at_the_workdir(fake_docker, tmp_path: Path):
    (tmp_path / "f").touch()

    await fake_docker.upload(tmp_path / "f", "sub/a.txt")
    await fake_docker.download("report.md", tmp_path / "out.md")

    name = fake_docker.name
    assert (tmp_path / "log").read_text().splitlines() == [
        f"cp - {name}:/workspace/sub",
        f"cp --follow-link {name}:/workspace/report.md {tmp_path}/out.md",
    ]


async def test_the_mounted_workdir_is_left_as_it_is(tmp_path: Path, monkeypatch):
    backend = DockerBackend("ubuntu", mounts={tmp_path: "/workspace/"})
    commands: list[str] = []

    async def exec_(command: str, **_) -> ExecResult:
        commands.append(command)
        return ExecResult(stdout="1\n1\n", returncode=0)

    monkeypatch.setattr(backend, "exec", exec_)
    await backend._prepare_workdir()
    assert len(commands) == 1
