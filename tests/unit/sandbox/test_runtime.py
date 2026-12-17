from __future__ import annotations

import asyncio
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from loguru import logger

from ant_ai.sandbox import builder as builder_module, clean_runtimes
from ant_ai.sandbox.builder import RuntimeBuilder, _constraints, _set_interpreter
from ant_ai.sandbox.cache import (
    _building,
    cached,
    older_than,
    record_use,
)
from ant_ai.sandbox.installer import RuntimeInstaller, _check_system, clean_daily
from ant_ai.sandbox.layout import PYTHON
from ant_ai.sandbox.project import _is_secret, files_under
from ant_ai.sandbox.protocol import ExecResult, Network, SandboxError


class SystemBackend:
    """Answers the system check with a fixed output."""

    workdir = "/workspace"

    def __init__(self, output: str) -> None:
        self._output = output

    async def start(self, *, network: Network) -> None: ...

    async def exec(self, command: str, **kwargs) -> ExecResult:
        return ExecResult(stdout=self._output, returncode=0)

    async def upload(self, source: Path, target: str) -> None: ...

    async def download(self, source: str, target: Path) -> None: ...

    async def close(self) -> None: ...


def _files(directory: Path) -> set[str]:
    return {path.as_posix() for path in files_under(directory)}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    for name in [
        "app/agent.py",
        "app/credentials.py",
        "data/prices.csv",
        ".env",
        ".env.local",
        "certs/server.pem",
        "credentials.json",
        "config/aws_secrets.yaml",
        ".ssh/config",
        ".venv/lib/x.py",
        "env310/pyvenv.cfg",
        "env310/lib/y.py",
        "app/__pycache__/agent.pyc",
    ]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    return root


@pytest.mark.parametrize(
    "name",
    [
        ".env", ".env.production", ".envrc", "prod.env", "id_rsa", "id_ed25519.pub",
        "Server.KEY", "cert.pem", ".netrc", ".pypirc", "credentials", "credentials.json",
        "my-service-account.json", "client_secret_1.json", "tokens.txt",
    ],
)  # fmt: skip
def test_secret_files(name: str):
    assert _is_secret(name)


@pytest.mark.parametrize(
    "name",
    [
        "agent.py",
        "tokenizer.py",
        "secrets.py",
        "README.md",
        "pyproject.toml",
        "tokenizer.json",
        "tokenizer_config.json",
    ],  # fmt: skip
)
def test_ordinary_files(name: str):
    assert not _is_secret(name)


def test_project_is_listed_without_secrets(project: Path, tmp_path: Path):
    assert _files(project) == {
        "app/agent.py",
        "app/credentials.py",
        "data/prices.csv",
    }


def test_files_left_out_as_secrets_are_named(tmp_path: Path):
    (tmp_path / "project").mkdir()
    (tmp_path / "project/token_counts.csv").touch()
    logged: list[str] = []
    sink = logger.add(logged.append, level="WARNING")

    files_under(tmp_path / "project")

    logger.remove(sink)
    assert "token_counts.csv" in "".join(logged)


def test_git_ignored_files_are_not_listed(project: Path, tmp_path: Path):
    (project / ".gitignore").write_text("data/\nenv310/\n")
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    subprocess.run(
        ["git", "add", "-f", "app/agent.py", ".env"], cwd=project, check=True
    )

    assert _files(project) == {
        ".gitignore",
        "app/agent.py",
        "app/credentials.py",
    }


def test_links_out_of_the_project_are_not_listed(project: Path, tmp_path: Path):
    (tmp_path / "private.txt").write_text("private")
    (project / "app/outside.py").symlink_to(tmp_path / "private.txt")
    (project / "app/inside.py").symlink_to("agent.py")

    listed = _files(project)
    assert "app/outside.py" not in listed
    assert "app/inside.py" in listed


def test_data_in_a_folder_of_secrets_is_not_listed(tmp_path: Path):
    for name in ["secrets/prod.json", "secrets/__init__.py", "tokenizer/config.json"]:
        (tmp_path / "project" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "project" / name).touch()

    assert _files(tmp_path / "project") == {
        "secrets/__init__.py",
        "tokenizer/config.json",
    }


def test_packages_named_like_secrets_are_listed(tmp_path: Path):
    for name in ["tokenizer/__init__.py", "tokenizer/vocab.py", "tokenizer/tokens.txt"]:
        (tmp_path / "project" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "project" / name).touch()

    assert _files(tmp_path / "project") == {
        "tokenizer/__init__.py",
        "tokenizer/vocab.py",
    }


def _git(directory: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(
        ["git", *identity, "-c", "protocol.file.allow=always", *args],
        cwd=directory,
        check=True,
        capture_output=True,
    )


def test_git_failures_do_not_copy_ignored_files(
    project: Path, tmp_path: Path, monkeypatch
):
    (project / ".gitignore").write_text("data/\n")
    _git(project, "init")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")

    with pytest.raises(SandboxError, match="dubious ownership"):
        files_under(project)


def test_a_directory_git_ignores_is_read_when_named(tmp_path: Path):
    _git(tmp_path, "init")
    (tmp_path / ".gitignore").write_text("data/\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/prices.csv").touch()

    assert _files(tmp_path) == {".gitignore"}
    assert _files(tmp_path / "data") == {"prices.csv"}


def test_without_git_the_directory_is_walked(
    project: Path, tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("PATH", "")

    assert "app/agent.py" in _files(project)


def test_submodules_and_nested_repositories_are_listed(project: Path, tmp_path: Path):
    library = tmp_path / "library"
    library.mkdir()
    (library / "lib.py").touch()
    (library / ".gitignore").write_text("ignored.py\n")
    _git(library, "init")
    _git(library, "add", ".")
    _git(library, "commit", "-m", "x")
    _git(project, "init")
    _git(project, "submodule", "add", str(library), "src/shared")
    _git(project, "submodule", "add", str(library), "src/absent")
    _git(project, "submodule", "deinit", "-f", "src/absent")
    (project / "src/shared/ignored.py").touch()
    (project / "src/shared/.env").touch()
    (project / "nested").mkdir()
    _git(project / "nested", "init")
    (project / "nested/mod.py").touch()

    listed = _files(project)
    assert {f for f in listed if f.startswith(("src/", "nested/"))} == {
        "src/shared/.gitignore",
        "src/shared/lib.py",
        "nested/mod.py",
    }


async def test_system_check_returns_the_architecture():
    found = await _check_system(SystemBackend("x86_64\nruntime-1\nglibc 2.39\n"))
    assert found == ("x86_64", "runtime-1")


@pytest.mark.parametrize("libc", ["musl", "", "glibc 2.17"])
async def test_unsupported_system(libc: str):
    with pytest.raises(SandboxError, match="glibc"):
        await _check_system(SystemBackend(f"x86_64\n\n{libc}\n"))


async def _built(builder: RuntimeBuilder, architecture: str) -> Path:
    async with builder.runtime(architecture) as runtime:
        return runtime


async def test_unsupported_architecture(tmp_path: Path):
    with pytest.raises(SandboxError, match="riscv64"):
        await _built(RuntimeBuilder(tmp_path, cache_dir=tmp_path), "riscv64")


async def test_concurrent_builds_run_once(tmp_path: Path):
    builds = 0

    async def build() -> None:
        nonlocal builds
        async with _building(tmp_path / "built") as staging:
            if staging is not None:
                builds += 1
                await asyncio.sleep(0.05)
                (staging / "file").write_text("content")

    await asyncio.gather(*(build() for _ in range(5)))

    assert builds == 1
    assert (tmp_path / "built/file").read_text() == "content"


async def test_failed_build_leaves_nothing(tmp_path: Path):
    with pytest.raises(RuntimeError):
        async with _building(tmp_path / "built") as staging:
            assert staging is not None
            raise RuntimeError

    assert [p.name for p in tmp_path.iterdir()] == ["built.lock"]


async def test_requirements_change_the_runtime(tmp_path: Path, monkeypatch):
    built: list[str] = []

    async def fake_build(self, staging, architecture, lock, requirements):
        built.append(requirements)

    monkeypatch.setattr(builder_module.RuntimeBuilder, "_build_runtime", fake_build)

    cache = tmp_path / "c"
    plain = await _built(RuntimeBuilder(tmp_path, cache_dir=cache), "x86_64")
    again = await _built(RuntimeBuilder(tmp_path, cache_dir=cache), "x86_64")
    extra = await _built(
        RuntimeBuilder(tmp_path, requirements=["openai"], cache_dir=cache), "x86_64"
    )

    assert plain == again != extra
    assert len(built) == 2
    assert "openai" in built[1].splitlines()


LOCK = """
version = 1
[manifest]
members = ["member", "root"]
[[package]]
name = "member"
source = { editable = "packages/member" }
[[package]]
name = "path-dependency"
source = { editable = "standalone" }
[[package]]
name = "root"
source = { virtual = "." }
"""


@pytest.fixture
def uv_calls(monkeypatch) -> list[str]:
    """The `uv` commands run, which do nothing."""
    commands: list[str] = []

    async def fake_run(*command: str, cwd: Path) -> str:
        commands.append(command[1])
        return ""

    monkeypatch.setattr(builder_module, "run", fake_run)
    return commands


@pytest.mark.parametrize(
    ("directory", "command"),
    [
        (".", "export"),
        ("packages/member", "export"),
        ("packages/member/src", "export"),
        ("standalone", "pip"),
    ],
)
async def test_the_lockfile_is_used_by_its_workspace_only(
    tmp_path: Path, uv_calls: list[str], directory: str, command: str
):
    (tmp_path / "uv.lock").write_text(LOCK)
    for name in [".", "packages/member", "standalone"]:
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / name / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (tmp_path / directory).mkdir(exist_ok=True)

    await RuntimeBuilder(tmp_path / directory)._lock_dependencies()

    assert uv_calls == [command]


@pytest.mark.parametrize(
    ("pyproject", "setup", "commands"),
    [
        ("[tool.ruff]\n", False, []),
        ("[tool.ruff]\n", True, ["pip"]),
        ("[project]\nname = 'x'\n", False, ["pip"]),
        ("[tool.poetry]\n[build-system]\n", False, ["pip"]),
    ],
)
async def test_a_project_without_metadata_has_only_the_given_requirements(
    tmp_path: Path, uv_calls: list[str], pyproject: str, setup: bool, commands
):
    (tmp_path / "pyproject.toml").write_text(pyproject)
    if setup:
        (tmp_path / "setup.py").touch()

    runtime = RuntimeBuilder(tmp_path, requirements=["some-package"])
    await runtime._lock_dependencies()

    assert uv_calls == commands
    assert "some-package" in runtime._requirements().splitlines()


@pytest.mark.parametrize(
    "header",
    [
        "#!/home/me/.venv/bin/python",
        "#!/bin/sh\n'''exec' '/my home/.venv/bin/python' \"$0\" \"$@\"\n' '''",
    ],
)
def test_console_scripts_run_with_the_python_of_the_sandbox(tmp_path: Path, header):
    script, shell, binary = (tmp_path / name for name in ("a", "b", "c"))
    script.write_text(f"{header}\nimport sys\n")
    script.chmod(0o755)
    shell.write_text("#!/bin/sh\necho\n")
    binary.write_bytes(b"\x7fELF")

    _set_interpreter(tmp_path)

    assert script.read_text() == f"#!{PYTHON}\nimport sys\n"
    assert os.access(script, os.X_OK)
    assert shell.read_text() == "#!/bin/sh\necho\n"
    assert binary.read_bytes() == b"\x7fELF"


def test_later_installs_keep_the_locked_versions():
    lock = """
[[packages]]
name = "torch"
version = "2.16.0+cpu"
marker = "sys_platform != 'darwin'"
[[packages]]
name = "six"
version = "1.17.0"
[[packages]]
name = "local"
directory = { path = "packages/local" }
"""
    assert _constraints(lock).splitlines() == [
        "torch==2.16.0+cpu ; sys_platform != 'darwin'",
        "six==1.17.0",
    ]
    assert _constraints("") == ""


KEY = "0123456789abcdef"
OLD = 15 * 24 * 3600


def _entry(cache: Path, name: str, *, age: float = 0) -> Path:
    path = cache / name
    path.mkdir(parents=True)
    (path / "file").write_text("content")
    os.utime(path, (path.stat().st_mtime - age,) * 2)
    return path


async def _clean(cache: Path, max_age: timedelta = timedelta(days=14), **kwargs):
    return await clean_runtimes(
        max_age, cache_dir=cache, executable="no-such-docker", **kwargs
    )


async def test_only_old_runtimes_are_removed(tmp_path: Path):
    _entry(tmp_path, f"runtime-{KEY}", age=OLD)
    _entry(tmp_path, f"package-{KEY}")
    _entry(tmp_path, "something-else", age=OLD)

    assert await _clean(tmp_path, dry_run=True) == [f"runtime-{KEY}"]
    assert (tmp_path / f"runtime-{KEY}").exists()
    assert await _clean(tmp_path) == [f"runtime-{KEY}"]
    assert not (tmp_path / f"runtime-{KEY}").exists()
    assert (tmp_path / f"package-{KEY}").exists()
    assert (tmp_path / "something-else").exists()


async def test_zero_age_removes_everything_unused(tmp_path: Path):
    _entry(tmp_path, f"runtime-{KEY}")

    assert await _clean(tmp_path, timedelta(0)) == [f"runtime-{KEY}"]


async def test_a_runtime_in_use_is_not_removed(tmp_path: Path):
    async def build(staging: Path) -> None:
        # Its staging directory is safe too, while it is being built.
        assert await _clean(tmp_path, timedelta(0)) == []

    async with cached(tmp_path / f"runtime-{KEY}", build) as runtime:
        assert await _clean(tmp_path, timedelta(0)) == []
        assert runtime.exists()


async def test_an_abandoned_build_is_removed(tmp_path: Path):
    _entry(tmp_path, f"runtime-{KEY}-x1_y2z3")

    assert await _clean(tmp_path) == [f"runtime-{KEY}-x1_y2z3"]


async def test_use_makes_a_runtime_recent(tmp_path: Path):
    runtime = _entry(tmp_path, f"runtime-{KEY}", age=OLD)

    async def build(staging: Path) -> None:
        raise AssertionError

    async with cached(runtime, build):
        pass

    assert await _clean(tmp_path) == []


def test_age_of_a_volume(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    unused = older_than(timedelta(days=14))
    now = datetime.now(UTC)

    # With no record of its use, its creation counts.
    assert unused("volume", now - timedelta(days=15))
    assert not unused("volume", now)
    record_use("volume")
    assert not unused("volume", now - timedelta(days=15))


class CountingBackend(SystemBackend):
    """A backend with volumes, whose cleaning fails."""

    cleanings = 0

    async def architecture(self) -> str:
        return "x86_64"

    async def mount_volume(self, name: str, source: Path, target: str) -> None: ...

    async def remove_volumes(self, unused, *, dry_run: bool = False) -> list[str]:
        self.cleanings += 1
        raise SandboxError("no")


async def test_clean_runs_once_a_day_and_never_fails(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _entry(tmp_path / "c", f"runtime-{KEY}", age=OLD)
    backend = CountingBackend("")

    for _ in range(2):
        await clean_daily(tmp_path / "c", backend)
    assert backend.cleanings == 1
    assert not (tmp_path / "c" / f"runtime-{KEY}").exists()

    os.utime(tmp_path / "c/cleaned", (0, 0))
    await clean_daily(tmp_path / "c", backend)
    assert backend.cleanings == 2


@pytest.mark.parametrize("current", [True, False])
async def test_only_an_outdated_runtime_is_copied_again(
    tmp_path: Path, monkeypatch, current: bool
):
    async def build(self, staging, *_):
        pass

    copied: list[Path] = []

    async def copy_runtime(backend, runtime):
        copied.append(runtime)

    async def copy(*_):
        pass

    monkeypatch.setattr(RuntimeBuilder, "_build_runtime", build)
    monkeypatch.setattr("ant_ai.sandbox.installer._copy_runtime", copy_runtime)
    monkeypatch.setattr("ant_ai.sandbox.installer._copy", copy)
    builder = RuntimeBuilder(tmp_path, cache_dir=tmp_path / "c")
    name = await builder.runtime_name("x86_64") if current else "runtime-old"

    await RuntimeInstaller(builder).install(
        SystemBackend(f"x86_64\n{name}\nglibc 2.39\n")
    )

    assert len(copied) == (not current)


async def test_a_copied_runtime_is_mounted_by_later_sandboxes(
    tmp_path: Path, monkeypatch
):
    async def build(self, staging, *_):
        pass

    async def copy(*_):
        pass

    class Volumes(CountingBackend):
        def __init__(self) -> None:
            super().__init__("x86_64\n\nglibc 2.39\n")
            self.mounted: list[str] = []

        async def mount_volume(self, name: str, source: Path, target: str) -> None:
            self.mounted.append(name)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(RuntimeBuilder, "_build_runtime", build)
    monkeypatch.setattr("ant_ai.sandbox.installer._copy", copy)
    monkeypatch.setattr("ant_ai.sandbox.installer._copy_runtime", copy)

    first, second = Volumes(), Volumes()
    installer = RuntimeInstaller(RuntimeBuilder(tmp_path))
    await installer.prepare_ready(first)
    assert not first.mounted
    await installer.install(first)
    await RuntimeInstaller(RuntimeBuilder(tmp_path)).prepare_ready(second)
    assert second.mounted == first.mounted != []
