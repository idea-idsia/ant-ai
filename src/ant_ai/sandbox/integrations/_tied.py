"""Containers that end with this process, however it ends."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from loguru import logger

from ant_ai.sandbox.process import kill, run, spawn
from ant_ai.sandbox.protocol import SandboxError

if TYPE_CHECKING:
    from asyncio.subprocess import Process

READY = "ready"
_REMOVAL_TIMEOUT = 10.0


async def run_tied(
    executable: str,
    *args: str,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> Process:
    """Start a container with `docker run`, whose main process must print `READY`,
    then end once its input does: only this process holds the other end.

    Args:
        executable: The `docker` command.
        args: The arguments of `docker run`.
        env: Variables added to the environment of the `docker` client.
        timeout: Seconds to wait for `READY`.

    Returns:
        The `docker` client, to kill after removing the container.

    Raises:
        SandboxError: The container did not start.
    """
    client: Process = await spawn(
        executable, "run", "--interactive", "--attach", "stdin", "--attach", "stdout",
        *args, env=env, stdin=True,
    )  # fmt: skip
    try:
        async with asyncio.timeout(timeout):
            line: bytes = await client.stdout.readline() if client.stdout else b""
            if line.strip() == READY.encode():
                return client
            _, stderr = await client.communicate()
    except TimeoutError as exc:
        await kill(client)
        raise SandboxError(f"docker run did not start in {timeout:.0f} s") from exc
    except BaseException:
        await kill(client)
        raise
    raise SandboxError(f"docker run failed: {stderr.decode(errors='replace').strip()}")


async def remove_container(executable: str, name: str) -> None:
    """Remove a container, if it is still there, and wait until it is gone."""
    try:
        await run(executable, "rm", "--force", "--volumes", name)
        return
    except SandboxError as exc:
        error = exc
    if "No such container" in str(error):
        return
    if "already in progress" not in str(error):
        logger.warning("sandbox: could not remove {}: {}", name, error)
        return
    # Docker began to remove it by itself when it ended.
    listed = ("ps", "--all", "--quiet", "--filter", f"name=^{name}$")
    try:
        async with asyncio.timeout(_REMOVAL_TIMEOUT):
            while (await run(executable, *listed)).strip():
                await asyncio.sleep(0.05)
    except (SandboxError, TimeoutError) as exc:
        logger.warning("sandbox: {} is still being removed: {!r}", name, exc)
