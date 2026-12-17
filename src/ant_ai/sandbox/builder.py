"""Builds, on the host, what a sandbox needs to run the agent's tools."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import sys
import tomllib
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from importlib.metadata import requires
from pathlib import Path
from typing import Any

from loguru import logger

import ant_ai
from ant_ai.sandbox.cache import cached, default_cache, delete
from ant_ai.sandbox.layout import (
    IMPORT_PATHS_ENV,
    PACKAGE_DIR,
    PYTHON,
    RUNTIME_DIR,
    SITE_DIR,
)
from ant_ai.sandbox.process import run
from ant_ai.sandbox.project import find_project_root
from ant_ai.sandbox.protocol import SandboxError

GLIBC = (2, 28)
"""The oldest glibc the runtime works on."""

_LAYOUT = "4"
# The host's, so that both sides run the same code and bytecode.
_PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"
_ARCHITECTURES = ("x86_64", "aarch64")
_UNUSED: tuple[str, ...] = (
    "python/bin/idle*",
    "python/bin/pip*",
    "python/bin/pydoc*",
    "python/bin/*-config",
    "python/include",
    "python/share",
    "python/lib/lib*",
    "python/lib/itcl*",
    "python/lib/pkgconfig",
    "python/lib/tcl*",
    "python/lib/thread*",
    "python/lib/tk*",
    "python/lib/python3.*/ensurepip",
    "python/lib/python3.*/idlelib",
    "python/lib/python3.*/tkinter",
    "python/lib/python3.*/turtledemo",
    "python/lib/python3.*/site-packages/pip*",
    "site/litellm/proxy/_experimental/out",
    "site/litellm/proxy/swagger",
)
# The second form is for an interpreter whose path is long or has spaces.
_SHEBANG = re.compile(rb"\A#!(?:.*python.*|/bin/sh\n'''exec' .*\n' ''')\n")


class RuntimeBuilder:
    """Python, ant_ai and the dependencies of the user's project, for a sandbox.

    Built on the host with `uv` and cached, so the sandbox needs neither Python
    nor a network. `RuntimeInstaller` puts it in a sandbox.

    Args:
        project: Root of the user's project, whose locked dependencies are
            installed.
        requirements: More packages to install, as `pip` requirements.
        cache_dir: Where built runtimes are kept; the user's cache by default.
    """

    def __init__(
        self,
        project: Path,
        *,
        requirements: Sequence[str] = (),
        cache_dir: Path | None = None,
    ) -> None:
        self.project: Path = project.resolve()
        self.requirements: tuple[str, ...] = tuple(requirements)
        self.cache_dir: Path = cache_dir or default_cache()

    @asynccontextmanager
    async def runtime(self, architecture: str) -> AsyncGenerator[Path]:
        """The runtime for `architecture`, to put at `RUNTIME_DIR`, built if needed
        and safe from removal meanwhile.

        Raises:
            SandboxError: The architecture is not supported, or `uv` failed.
        """
        name, lock, requirements = await self._resolve(architecture)

        async def build(staging: Path) -> None:
            logger.info("sandbox: building the {} runtime", architecture)
            await self._build_runtime(staging, architecture, lock, requirements)

        async with cached(self.cache_dir / name, build) as runtime:
            yield runtime

    async def runtime_name(self, architecture: str) -> str:
        """The name of what `runtime` yields, which changes with its content.

        Raises:
            SandboxError: As `runtime` does.
        """
        name, _, _ = await self._resolve(architecture)
        return name

    async def _resolve(self, architecture: str) -> tuple[str, str, str]:
        """The name of the runtime, its lockfile and its requirements."""
        if architecture not in _ARCHITECTURES:
            raise SandboxError(f"No runtime for the architecture '{architecture}'")
        lock: str = await self._lock_dependencies()
        requirements: str = self._requirements()
        key: str = _digest(_LAYOUT, _PYTHON_VERSION, architecture, lock, requirements)
        return f"runtime-{key}", lock, requirements

    @asynccontextmanager
    async def package(self) -> AsyncGenerator[Path]:
        """A copy of the running ant_ai, so that both sides speak the same protocol."""
        source: Path = Path(next(iter(ant_ai.__path__)))
        files: list[Path] = sorted(
            p
            for p in source.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
        )
        digest: str = await asyncio.to_thread(_digest_files, source, files)

        def copy_files(staging: Path) -> None:
            for file in files:
                copy: Path = staging / file.relative_to(source)
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, copy)

        async def build(staging: Path) -> None:
            await asyncio.to_thread(copy_files, staging)
            await _compile(staging, f"{SITE_DIR}/ant_ai")

        async with cached(self.cache_dir / f"package-{digest}", build) as package:
            yield package

    def _requirements(self) -> str:
        """The packages ant_ai needs and those the user asked for."""
        own = [r for r in requires("ant-ai") or [] if "extra ==" not in r]
        return "\n".join(sorted({*own, *self.requirements})) + "\n"

    async def _lock_dependencies(self) -> str:
        """The project's dependencies as a `pylock.toml`; empty if it declares none.

        Unlike a `requirements.txt`, it says which index each package is from.
        """
        if _is_locked(self.project):
            # Local packages of the project are in its copy.
            return await run(
                "uv", "export", "--frozen", "--format", "pylock.toml", "--no-dev",
                "--no-header", "--no-emit-local", "--no-emit-package", "ant-ai",
                "--quiet",
                cwd=self.project,
            )  # fmt: skip
        if _has_metadata(self.project):
            return await run(
                "uv", "pip", "compile", "--format", "pylock.toml", "--quiet", "--no-header",
                "--no-emit-package", "ant-ai", "--python-version", _PYTHON_VERSION,
                "--universal", str(self.project / "pyproject.toml"),
                cwd=self.project,
            )  # fmt: skip
        return ""

    async def _build_runtime(
        self, staging: Path, architecture: str, lock: str, requirements: str
    ) -> None:
        locked: Path = staging / "pylock.toml"
        locked.write_text(lock, encoding="utf-8")
        constraints: Path = staging / "constraints.txt"
        constraints.write_text(_constraints(lock), encoding="utf-8")
        wanted: Path = staging / "requirements.txt"
        wanted.write_text(requirements, encoding="utf-8")
        site: Path = staging / "site"
        try:
            if lock:
                await self._install_wheels(site, architecture, locked)
            await self._install_wheels(
                site, architecture, wanted, "--constraint", str(constraints)
            )
        except SandboxError as exc:
            raise SandboxError(
                "Could not install the project's dependencies in the sandbox. Each "
                "needs a Linux wheel on its package index; git, local and "
                f"source-only packages do not work. {exc}"
            ) from exc
        installs: Path = staging / "installs"
        await run(
            "uv", "python", "install", "--quiet", "--no-bin", "--no-config",
            "--install-dir", str(installs),
            f"cpython-{_PYTHON_VERSION}-linux-{architecture}-gnu",
            cwd=staging,
        )  # fmt: skip
        python: Path = next(
            p for p in installs.iterdir() if p.is_dir() and not p.is_symlink()
            and p.name.startswith("cpython-")
        )  # fmt: skip
        python.rename(staging / "python")
        shutil.rmtree(installs)
        await asyncio.to_thread(_remove_unused, staging)
        _set_interpreter(site / "bin")
        await _compile(staging, RUNTIME_DIR)
        package: Path = site / "ant_ai"
        if package.exists():
            shutil.rmtree(package)
        package.symlink_to(PACKAGE_DIR)
        # For every process of this Python, such as one a tool starts with
        # `sys.executable`. The image's own Python does not see it.
        (
            staging / f"python/lib/python{_PYTHON_VERSION}/site-packages/ant-ai.pth"
        ).write_text(
            f"import site; site.addsitedir({SITE_DIR!r})\n"
            "import os, sys; sys.path += "
            f"filter(None, os.environ.get({IMPORT_PATHS_ENV!r}, '').split(':'))\n",
            encoding="utf-8",
        )

    async def _install_wheels(
        self, site: Path, architecture: str, requirements: Path, *options: str
    ) -> None:
        await run(
            "uv", "pip", "install", "--quiet", "--target", str(site),
            "--python-platform", f"{architecture}-manylinux_{GLIBC[0]}_{GLIBC[1]}",
            "--python-version", _PYTHON_VERSION, "--only-binary", ":all:",
            "--link-mode", "copy", "--requirements", str(requirements), *options,
            cwd=self.project if self.project.is_dir() else site.parent,
        )  # fmt: skip


def _constraints(lock: str) -> str:
    """The versions of a `pylock.toml`, so that later installs keep them."""
    return "".join(
        f"{p['name']}=={p['version']}"
        + (f" ; {p['marker']}" if "marker" in p else "")
        + "\n"
        for p in tomllib.loads(lock).get("packages", [])
        if "version" in p
    )


def _is_locked(project: Path) -> bool:
    """Whether `uv export` finds a lockfile for `project`: its own or its workspace's."""
    root: Path | None = find_project_root(project)
    if root is None:
        return False
    if (root / "uv.lock").is_file():
        return True
    return any(
        root in _workspace_members(directory / "uv.lock")
        for directory in root.parents
        if (directory / "uv.lock").is_file()
    )


def _workspace_members(lockfile: Path) -> set[Path]:
    lock: dict[str, Any] = _read_toml(lockfile)
    names: list[str] = lock.get("manifest", {}).get("members", [])
    sources: list[dict[str, str]] = [
        p["source"] for p in lock.get("package", []) if p["name"] in names
    ]
    return {
        (lockfile.parent / source[kind]).resolve()
        for source in sources
        for kind in ("editable", "virtual")
        if kind in source
    }


def _has_metadata(project: Path) -> bool:
    """Whether the dependencies of `project` can be read from its `pyproject.toml`."""
    pyproject: Path = project / "pyproject.toml"
    if not pyproject.is_file():
        return False
    if not {"project", "build-system"}.isdisjoint(_read_toml(pyproject)):
        return True
    if (project / "setup.py").is_file():
        return True
    logger.warning(
        "sandbox: {} has no [project] table, so only the packages in "
        "`requirements` are installed",
        pyproject,
    )
    return False


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SandboxError(f"Cannot read {path}: {exc}") from exc


async def _compile(directory: Path, installed_as: str) -> None:
    """Compile the code ahead of time: the sandbox cannot write to it."""
    # Some packages ship templates that are not valid Python: those stay as they are.
    await run(
        sys.executable, "-m", "compileall", "-qq", "-j", "0",
        "--invalidation-mode", "unchecked-hash",
        "-s", str(directory), "-p", installed_as, str(directory),
        cwd=directory, check=False,
    )  # fmt: skip


def _set_interpreter(scripts: Path) -> None:
    """Have the console scripts run with the sandbox's Python, not the host's."""
    for script in scripts.glob("*"):
        with script.open("rb") as file:
            if file.read(2) != b"#!":
                continue
        text: bytes = script.read_bytes()
        script.write_bytes(_SHEBANG.sub(f"#!{PYTHON}\n".encode(), text, count=1))


def _remove_unused(runtime: Path) -> None:
    for pattern in _UNUSED:
        for path in runtime.glob(pattern):
            delete(path)


def _digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def _digest_files(root: Path, files: list[Path]) -> str:
    digest = hashlib.sha256(_LAYOUT.encode())
    for file in files:
        content: bytes = file.read_bytes()
        digest.update(
            f"\0{file.relative_to(root).as_posix()}\0{len(content)}\0".encode()
        )
        digest.update(content)
    return digest.hexdigest()[:16]
