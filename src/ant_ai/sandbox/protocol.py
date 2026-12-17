from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from ant_ai.environment.protocol import Environment, ExecResult
from ant_ai.tools.tool import ToolUnavailableError

__all__ = [
    "ExecResult",
    "Network",
    "SandboxBackend",
    "SandboxError",
    "SandboxUnavailableError",
    "SnapshotBackend",
    "VolumeBackend",
]

type Network = bool | Sequence[str]
"""All of the network, none, or only these hosts; `*.` stands for any subdomain."""


class SandboxError(Exception):
    """A sandbox could not be started, set up or saved.

    Raised by a tool, it reaches the model like any other error.
    """


class SandboxUnavailableError(SandboxError, ToolUnavailableError):
    """The environment is gone: removed, its engine not answering, or its worker
    dead. It ends the agent's run, and says nothing about the agent."""


@runtime_checkable
class SandboxBackend(Environment, Protocol):
    """One isolated environment, such as a container, with a lifetime.

    Implement it to run agents in an environment of your own or to wrap an
    existing sandbox library; `ShellEnvironment` gives the file operations from
    `exec`. An instance is one environment: it is started and closed once.
    `exec` raises `SandboxUnavailableError` only when the environment is gone.
    """

    async def start(self, *, network: Network) -> None:
        """Start the environment.

        Raises:
            SandboxError: It could not start, or the backend cannot guarantee
                that the environment reaches no more than `network`.
        """
        ...

    async def upload(self, source: Path, target: str) -> None:
        """Copy a host file, or the contents of a host directory, to `target`."""
        ...

    async def download(self, source: str, target: Path) -> None:
        """Copy a file, or the contents of a directory, out to the host path `target`.

        What it copies is untrusted, and may hold links to other host paths.
        """
        ...

    async def close(self) -> None:
        """Stop and remove the environment; does nothing if it is not running."""
        ...


@runtime_checkable
class SnapshotBackend(Protocol):
    """A backend that can save the state of its environment."""

    async def snapshot(self, name: str | None = None) -> str:
        """Save the files of the environment; see `Sandbox.snapshot`."""
        ...


@runtime_checkable
class VolumeBackend(Protocol):
    """A backend that can mount a host directory read-only, kept between sandboxes.

    `RuntimeInstaller` uses it when a backend has these methods, instead of copying the
    runtime into every sandbox.
    """

    async def architecture(self) -> str:
        """The architecture of the sandbox to start, as `uname -m` names it."""
        ...

    async def mount_volume(self, name: str, source: Path, target: str) -> None:
        """Have `start` mount the content of `source` at `target`; `name` identifies it."""
        ...

    async def remove_volumes(
        self, unused: Callable[[str, datetime], bool], *, dry_run: bool = False
    ) -> list[str]:
        """Remove the volumes no sandbox uses and `unused(name, created)` is true for."""
        ...
