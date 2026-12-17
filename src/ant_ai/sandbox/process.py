"""Runs the commands of the host, such as `docker` and `uv`."""

from __future__ import annotations

import asyncio
import os
from asyncio.subprocess import DEVNULL, PIPE, Process
from contextlib import suppress
from typing import TYPE_CHECKING

from ant_ai.core._sync import finish
from ant_ai.sandbox.protocol import SandboxError

if TYPE_CHECKING:
    from pathlib import Path


async def spawn(
    *command: str,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stdin: bool = False,
) -> Process:
    """Start `command`, with `env` added to the environment.

    Raises:
        SandboxError: The program is not installed.
    """
    try:
        return await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            stdin=PIPE if stdin else DEVNULL,
            stdout=PIPE,
            stderr=PIPE,
            env={**os.environ, **env} if env else None,
            # A Ctrl-C in the terminal must not reach it before the cleanup.
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise SandboxError(
            f"The sandbox needs '{command[0]}', which is not installed"
        ) from exc


async def run(
    *command: str,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> str:
    """Run `command` and return its output. If cancelled, stop it first.

    Raises:
        SandboxError: It is not installed or, with `check`, it failed.
    """
    process: Process = await spawn(*command, cwd=cwd, env=env)
    try:
        stdout, stderr = await process.communicate()
    except asyncio.CancelledError:
        with suppress(ProcessLookupError):
            process.terminate()
        await finish(process.wait())
        raise
    if check:
        require_success(process, " ".join(command[:2]), stderr)
    return stdout.decode(errors="replace")


def require_success(process: Process, action: str, stderr: bytes) -> None:
    """Raise a `SandboxError` if `process` failed."""
    if process.returncode != 0:
        message: str = stderr.decode(errors="replace").strip()
        raise SandboxError(f"{action} failed: {message}")


async def kill(process: Process) -> None:
    """Kill `process` and wait for it, even if the caller is cancelled meanwhile."""
    with suppress(ProcessLookupError):
        process.kill()
    await finish(process.wait())
