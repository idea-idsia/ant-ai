"""Where tools run commands and keep files: this machine, a container, a remote host."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

from pydantic import BaseModel

type Command = str | Sequence[str]
"""A command for `sh -c`, or a program and its arguments, run without a shell."""

DEFAULT_MAX_OUTPUT = 256 << 20
"""The most bytes of each output stream that `exec` returns by default."""


class ExecResult(BaseModel):
    """The outcome of a command.

    Output longer than `max_output` keeps its start and end; the bytes left out
    of the middle are counted in `stdout_omitted` and `stderr_omitted`.
    """

    stdout: bytes = b""
    stderr: bytes = b""
    returncode: int | None = None
    """The exit status; None when the command was killed at its timeout."""
    timed_out: bool = False
    stdout_omitted: int = 0
    stderr_omitted: int = 0

    @property
    def out(self) -> str:
        """`stdout` as text, invalid UTF-8 replaced."""
        return self.stdout.decode(errors="replace")

    @property
    def err(self) -> str:
        """`stderr` as text, invalid UTF-8 replaced."""
        return self.stderr.decode(errors="replace")

    @property
    def ok(self) -> bool:
        """Whether the command exited with status 0."""
        return self.returncode == 0


@runtime_checkable
class Environment(Protocol):
    """Where commands run and files live, for tools that act on it.

    Relative paths, and `cwd`, start at `workdir`. Subclass `ShellEnvironment` to
    write only `workdir` and `exec`.
    """

    @property
    def workdir(self) -> str:
        """Absolute path of the directory commands work in."""
        ...

    async def exec(
        self,
        command: Command,
        *,
        stdin: bytes | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        user: str | None = None,
        timeout: float | None = None,
        max_output: int | None = None,
        on_output: Callable[[str], None] | None = None,
    ) -> ExecResult:
        """Run `command` and return its result, also when it fails or times out.

        A program it leaves in the background may hold the call, up to `timeout`,
        unless its output goes elsewhere: `server >log 2>&1 &`.

        Args:
            command: A command for `sh -c`, or a program and its arguments.
            stdin: What the command reads; nothing if None.
            cwd: Directory to run in, from `workdir`; `workdir` itself if None.
            env: Variables added to the environment's own.
            user: User to run as; the environment's default if None.
            timeout: Seconds after which the command and what it started are
                killed; the result then has `timed_out` and the output so far.
            max_output: The most bytes kept of each stream, half from its start and
                half from its end; `DEFAULT_MAX_OUTPUT` if None.
            on_output: Called with each piece of output, of stdout or stderr, as
                it arrives; by an environment that cannot stream, once at the end.

        Raises:
            SandboxUnavailableError: The environment itself is gone.
        """
        ...

    async def read_file(self, path: str) -> bytes:
        """The content of the file at `path`.

        Raises:
            FileNotFoundError: There is no such file.
            OSError: It cannot be read.
        """
        ...

    async def write_file(self, path: str, data: bytes) -> None:
        """Write `data` to `path`, creating its directories.

        Raises:
            OSError: It cannot be written.
        """
        ...

    async def pack(
        self,
        path: str = ".",
        *,
        exclude: Sequence[str] = (),
        exclude_caches: bool = True,
    ) -> bytes:
        """The directory `path` as an uncompressed tar of its contents.

        Args:
            path: The directory.
            exclude: Patterns of `tar --exclude`, such as `*.pyc` or `./build`.
            exclude_caches: Leave out the directories holding a `CACHEDIR.TAG`.

        Raises:
            OSError: It cannot be packed.
        """
        ...

    async def unpack(self, path: str, data: bytes) -> None:
        """Replace what the directory `path` holds with the tar `data`.

        Raises:
            OSError: It cannot be unpacked.
        """
        ...

    async def alive(self) -> bool:
        """Whether the environment still runs commands."""
        ...


class TerminalCommand(NamedTuple):
    """Programs to run on this machine for one in a terminal of an environment."""

    start: list[str]
    """Runs the program, under a terminal."""
    stop: list[str] | None = None
    """Kills the program, where killing `start` is not enough."""


@runtime_checkable
class TerminalEnvironment(Protocol):
    """An environment whose programs can run in a terminal on this machine."""

    def terminal_command(self, command: str, cwd: str) -> TerminalCommand:
        """What to run here to have `command` run in `cwd`, under a terminal."""
        ...
