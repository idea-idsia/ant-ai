"""Keeps the runtimes built for sandboxes, and removes those no longer used."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from loguru import logger

from ant_ai.sandbox.protocol import SandboxError

type RemoveVolumes = Callable[..., Awaitable[list[str]]]
"""`VolumeBackend.remove_volumes`, or one that works alike."""

DEFAULT_MAX_AGE = timedelta(days=14)
"""How long a runtime is kept after its last use."""


async def clean_directories(
    cache: Path, max_age: timedelta, dry_run: bool
) -> list[str]:
    """Remove the runtimes in `cache` not used for `max_age`, and return their names."""
    removed: list[str] = []
    if not cache.is_dir():
        return removed
    for path in sorted(cache.iterdir()):
        entry = re.match(r"((?:runtime|package)-[0-9a-f]{16})(.*)", path.name)
        if entry is None or path.suffix == ".lock":
            continue
        async with _try_lock(cache / f"{entry[1]}.lock") as locked:
            # A staging directory nobody is building was left by a crash.
            abandoned: bool = entry[2].startswith("-") or path.suffix == ".partial"
            if not locked or not path.exists():
                continue
            if not abandoned and age_of(path) < max_age:
                continue
            if not dry_run:
                await asyncio.to_thread(delete, path)
            removed.append(path.name)
    return removed


async def remove_unused(
    cache: Path,
    max_age: timedelta,
    remove_volumes: RemoveVolumes | None,
    *,
    dry_run: bool = False,
) -> list[str]:
    """Remove the runtimes in `cache`, and the volumes, not used for `max_age`."""
    removed: list[str] = await clean_directories(cache, max_age, dry_run)
    if remove_volumes is not None:
        try:
            volumes = await remove_volumes(older_than(max_age), dry_run=dry_run)
        except SandboxError as exc:
            logger.warning("sandbox: could not remove old volumes: {}", exc)
            return removed
        removed += volumes
        if not dry_run:
            for volume in volumes:
                _record(volume).unlink(missing_ok=True)
    return removed


def older_than(max_age: timedelta) -> Callable[[str, datetime], bool]:
    """Whether a volume was last used, or created if its use is not known, `max_age` ago."""

    def unused(name: str, created: datetime) -> bool:
        record: Path = _record(name)
        age = age_of(record) if record.exists() else datetime.now(UTC) - created
        return age >= max_age

    return unused


def record_use(volume: str) -> None:
    record: Path = _record(volume)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.touch()


def was_used(volume: str) -> bool:
    return _record(volume).exists()


def _record(volume: str) -> Path:
    return default_cache() / "volumes" / volume


def age_of(path: Path) -> timedelta:
    modified = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    return datetime.now(UTC) - modified


def delete(path: Path) -> None:
    """Remove a file, link or directory."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


@asynccontextmanager
async def cached(
    target: Path, build: Callable[[Path], Awaitable[None]]
) -> AsyncGenerator[Path]:
    """Yield `target`, built if needed, and keep it from being removed meanwhile."""
    while True:
        async with _building(target) as staging:
            if staging is not None:
                await build(staging)
        async with hold_lock(_lock_of(target), shared=True):
            # Removed between the two locks: build it again.
            if target.exists():
                os.utime(target)
                yield target
                return


@asynccontextmanager
async def _building(target: Path) -> AsyncGenerator[Path | None]:
    """Yield a directory to fill, then moved to `target`; None if `target` exists."""
    if target.exists():
        yield None
        return
    async with hold_lock(_lock_of(target)):
        if target.exists():
            yield None
            return
        staging = Path(tempfile.mkdtemp(prefix=f"{target.name}-", dir=target.parent))
        try:
            yield staging
            staging.chmod(0o755)
            staging.rename(target)
        finally:
            await asyncio.to_thread(shutil.rmtree, staging, ignore_errors=True)


def _lock_of(target: Path) -> Path:
    return target.with_name(f"{target.name}.lock")


@asynccontextmanager
async def hold_lock(path: Path, *, shared: bool = False) -> AsyncGenerator[None]:
    """Hold a lock on `path`, between tasks and, on POSIX, processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        async with _try_lock(path, shared=shared) as locked:
            if locked:
                yield
                return
        await asyncio.sleep(0.1)


@asynccontextmanager
async def _try_lock(path: Path, *, shared: bool = False) -> AsyncGenerator[bool]:
    """Lock `path` if it is free, and yield whether it was."""
    if os.name != "posix":
        yield True
        return
    import fcntl

    with open(path, "a") as file:
        try:
            fcntl.flock(
                file, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB
            )
        except BlockingIOError:
            yield False
        else:
            yield True


def default_cache() -> Path:
    base: str | None = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "ant-ai" / "sandbox"
