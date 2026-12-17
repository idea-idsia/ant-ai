"""Puts the runtime that `RuntimeBuilder` builds, and the user's code, in a sandbox."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tarfile
import tempfile
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path

from loguru import logger

from ant_ai.sandbox.archive import owned_by
from ant_ai.sandbox.builder import GLIBC, RuntimeBuilder
from ant_ai.sandbox.cache import (
    DEFAULT_MAX_AGE,
    age_of,
    hold_lock,
    record_use,
    remove_unused,
    was_used,
)
from ant_ai.sandbox.layout import (
    PACKAGE_DIR,
    PROJECT_DIR,
    RUNTIME_DIR,
    RUNTIME_NAME,
)
from ant_ai.sandbox.protocol import SandboxBackend, SandboxError, VolumeBackend

_VOLUME_PREFIX = "ant-ai-sandbox-"
_CLEANING_INTERVAL = timedelta(days=1)


class RuntimeInstaller:
    """Puts the runtime of `builder` in sandboxes.

    Call `prepare` before the backend starts and `install` after.
    """

    def __init__(self, builder: RuntimeBuilder) -> None:
        self.builder: RuntimeBuilder = builder
        self._mounted: bool = False

    async def prepare(self, backend: SandboxBackend) -> None:
        """Give the runtime to a backend that can mount it."""
        if isinstance(backend, VolumeBackend):
            architecture: str = await backend.architecture()
            async with self.builder.runtime(architecture) as runtime:
                await self._mount(backend, runtime)
            self._mounted = True

    async def _mount(self, backend: VolumeBackend, runtime: Path) -> None:
        """Fill the volume of `runtime`, if needed, and have `backend` mount it."""
        lock: Path = self.builder.cache_dir / f"volume-{runtime.name}.lock"
        async with hold_lock(lock):
            await backend.mount_volume(_volume(runtime.name), runtime, RUNTIME_DIR)
        record_use(_volume(runtime.name))

    async def prepare_ready(self, backend: SandboxBackend) -> None:
        """Do as `prepare` if the volume was filled before, else nothing."""
        if not isinstance(backend, VolumeBackend):
            return
        try:
            name = await self.builder.runtime_name(await backend.architecture())
            if was_used(_volume(name)) and (self.builder.cache_dir / name).exists():
                await self.prepare(backend)
        except SandboxError as exc:
            # It may never be needed; `install` fails if it is.
            logger.debug("sandbox: the runtime is not mounted: {}", exc)

    async def install(self, backend: SandboxBackend) -> None:
        """Put the runtime in a started sandbox.

        Raises:
            SandboxError: The sandbox's system is not supported, or a copy failed.
        """
        architecture, installed = await _check_system(backend)
        # One that a snapshot holds may be of older dependencies.
        if not self._mounted and installed != await self.builder.runtime_name(
            architecture
        ):
            async with self.builder.runtime(architecture) as runtime:
                if isinstance(backend, VolumeBackend):
                    # Too late to mount it here, but later sandboxes will.
                    await asyncio.gather(
                        _copy_runtime(backend, runtime), self._mount(backend, runtime)
                    )
                else:
                    await _copy_runtime(backend, runtime)
        async with self.builder.package() as package:
            await _copy(backend, package, PACKAGE_DIR)


async def copy_files(
    backend: SandboxBackend, files: Mapping[str, Path], *, first: bool
) -> None:
    """Copy host files to their paths in `PROJECT_DIR`, replacing it the `first` time."""
    with tempfile.TemporaryDirectory(prefix="ant-ai-project-") as staged:
        await asyncio.to_thread(_stage, files, Path(staged))
        await _copy(backend, Path(staged), PROJECT_DIR, replace=first)


def _stage(files: Mapping[str, Path], directory: Path) -> None:
    for name, file in files.items():
        copy = directory / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, copy)


async def clean_daily(cache: Path, backend: SandboxBackend) -> None:
    """Remove what `cache` and the volumes of `backend` hold unused; once a day."""
    stamp: Path = cache / "cleaned"
    try:
        if stamp.exists() and age_of(stamp) < _CLEANING_INTERVAL:
            return
        cache.mkdir(parents=True, exist_ok=True)
        stamp.touch()
        volumes = backend.remove_volumes if isinstance(backend, VolumeBackend) else None
        removed: list[str] = await remove_unused(cache, DEFAULT_MAX_AGE, volumes)
        if removed:
            logger.info("sandbox: removed unused runtimes: {}", ", ".join(removed))
    except Exception as exc:
        logger.warning("sandbox: could not remove old runtimes: {}", exc)


def _volume(runtime: str) -> str:
    return f"{_VOLUME_PREFIX}{runtime}"


async def _copy_runtime(backend: SandboxBackend, runtime: Path) -> None:
    named = f"echo {runtime.name} >{RUNTIME_NAME}"
    if (await backend.exec("command -v tar && command -v gzip")).returncode != 0:
        await _copy(backend, runtime, RUNTIME_DIR)
        await _as_root(backend, named)
        return
    uploaded = "/tmp/ant-ai-runtime.tar.gz"
    archive: Path = runtime.with_name(f"{runtime.name}.tar.gz")
    async with hold_lock(archive.with_suffix(".lock")):
        if not archive.exists():
            await asyncio.to_thread(_pack, runtime, archive)
        os.utime(archive)
    await backend.upload(archive, uploaded)
    await _as_root(
        backend,
        f"rm -rf {RUNTIME_DIR} && mkdir -p {RUNTIME_DIR}"
        f" && tar -xzf {uploaded} -C {RUNTIME_DIR} && rm -f {uploaded}"
        f" && {named}",
    )


async def _copy(
    backend: SandboxBackend, source: Path, target: str, *, replace: bool = True
) -> None:
    """Copy a directory to `target`, writable by root only."""
    # A sandbox started from a snapshot holds an older copy.
    remove = f"rm -rf {target} && " if replace else ""
    await _as_root(backend, f"{remove}mkdir -p {target}")
    await backend.upload(source, target)
    await _as_root(backend, f"chown -R 0:0 {target} && chmod -R u+w,go-w,a+rX {target}")


async def _check_system(backend: SandboxBackend) -> tuple[str, str]:
    """The sandbox's architecture, if the runtime can work on its system, and
    the name of the runtime copied there already, as in a snapshot, or "".
    """
    result = await backend.exec(
        f"uname -m; cat {RUNTIME_NAME} 2>/dev/null || echo;"
        " getconf GNU_LIBC_VERSION 2>/dev/null"
        " || { ls /lib/ld-musl-* >/dev/null 2>&1 && echo musl; }"
        " || ldd --version 2>/dev/null | head -n 1"
    )
    architecture, installed, libc = (result.out.split("\n", 2) + ["", ""])[:3]
    version = re.search(r"(\d+)\.(\d+)\s*$", libc)
    if "musl" in libc or version is None:
        raise SandboxError(
            "The sandbox needs an image with glibc, such as Debian or Ubuntu; "
            f"found {libc.strip() or 'no known C library'}"
        )
    if (int(version[1]), int(version[2])) < GLIBC:
        raise SandboxError(
            f"The sandbox needs glibc {GLIBC[0]}.{GLIBC[1]} or later; found {libc}"
        )
    return architecture.strip(), installed.strip()


async def _as_root(backend: SandboxBackend, command: str) -> None:
    result = await backend.exec(command, user="root")
    if result.returncode != 0:
        raise SandboxError(
            f"Could not install the runtime: {result.err.strip() or result.out}"
        )


def _pack(runtime: Path, archive: Path) -> None:
    """Pack `runtime` for upload, kept in the cache beside it."""
    partial: Path = archive.with_suffix(".partial")
    with tarfile.open(partial, "w:gz", compresslevel=1) as tar:
        tar.add(runtime, arcname=".", filter=owned_by((0, 0), read_only=True))
    partial.replace(archive)
