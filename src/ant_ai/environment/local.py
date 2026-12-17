"""Commands and files on this machine."""

from __future__ import annotations

import asyncio
import fnmatch
import io
import os
import shutil
import signal
import sys
import tarfile
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from ant_ai.environment._output import Capture, collect
from ant_ai.environment.protocol import (
    DEFAULT_MAX_OUTPUT,
    Command,
    ExecResult,
    TerminalCommand,
)

WORKSPACE_ENV = "ANT_AI_WORKSPACE"
"""Variable with the sandbox's working directory, which a sandbox sets."""

# Output that processes left in the background still write, once the command
# has exited, is read for this long.
_DRAIN_SECONDS = 0.2


def default_workspace() -> str:
    """The sandbox's working directory (`ANT_AI_WORKSPACE`), else the current one."""
    return os.getenv(WORKSPACE_ENV) or os.getcwd()


class LocalEnvironment:
    """Subprocesses and files on this machine, from the directory `root`.

    It is the default environment of the builtin tools: in a sandbox's worker, it
    is the sandbox. A command returns when it exits, even if it left processes
    running in the background.

    Args:
        root: The working directory; the sandbox's (`ANT_AI_WORKSPACE`) by
            default, else the current one.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self._root: Path = Path(
            root if root is not None else default_workspace()
        ).absolute()

    @property
    def workdir(self) -> str:
        return str(self._root)

    def __repr__(self) -> str:
        return f"LocalEnvironment({self.workdir!r})"

    def _path(self, path: str) -> Path:
        return Path(self.workdir, path)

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
        """See `Environment.exec`.

        Raises:
            ValueError: `user` is given: it cannot run as another user.
            FileNotFoundError: `cwd`, or the program, does not exist.
        """
        if user is not None:
            raise ValueError("LocalEnvironment cannot run commands as another user")
        directory = self._path(cwd or ".")
        given = PIPE if stdin is not None else DEVNULL
        variables = {**os.environ, **env} if env else None
        # A group of its own, to kill what it starts; the session stays, so a
        # sandbox's worker still finds what it leaves in the background.
        group = 0 if sys.platform != "win32" else None
        if isinstance(command, str):
            process = await asyncio.create_subprocess_shell(
                command, cwd=directory, stdin=given, stdout=PIPE, stderr=PIPE,
                env=variables, process_group=group,
            )  # fmt: skip
        else:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=directory, stdin=given, stdout=PIPE, stderr=PIPE,
                env=variables, process_group=group,
            )  # fmt: skip
        limit = DEFAULT_MAX_OUTPUT if max_output is None else max_output
        out, err = Capture(limit), Capture(limit)
        reading = asyncio.gather(
            collect(process.stdout, out, on_output),
            collect(process.stderr, err, on_output),
        )
        timed_out = False
        try:
            try:
                async with asyncio.timeout(timeout):
                    if stdin is not None and process.stdin is not None:
                        with suppress(BrokenPipeError, ConnectionResetError):
                            process.stdin.write(stdin)
                            await process.stdin.drain()
                        process.stdin.close()
                    await _exited(process)
            except TimeoutError:
                timed_out = True
                _kill(process)
                await _exited(process)
            # What it left in the background may keep the pipes open.
            await asyncio.wait({reading}, timeout=_DRAIN_SECONDS)
        except BaseException:
            _kill(process)
            raise
        finally:
            reading.cancel()
            with suppress(asyncio.CancelledError):
                await reading
        return ExecResult(
            stdout=out.value,
            stderr=err.value,
            returncode=None if timed_out else process.returncode,
            timed_out=timed_out,
            stdout_omitted=out.omitted,
            stderr_omitted=err.omitted,
        )

    async def read_file(self, path: str) -> bytes:
        return await asyncio.to_thread(self._path(path).read_bytes)

    async def write_file(self, path: str, data: bytes) -> None:
        target = self._path(path)

        def write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        await asyncio.to_thread(write)

    async def pack(
        self,
        path: str = ".",
        *,
        exclude: Sequence[str] = (),
        exclude_caches: bool = True,
    ) -> bytes:
        root = self._path(path)

        def skipped(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
            name = info.name
            if any(
                fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name.removeprefix("./"), p)
                for p in exclude
            ):
                return None
            if (
                exclude_caches
                and info.isdir()
                and (root / name / "CACHEDIR.TAG").is_file()
            ):
                return None
            return info

        def pack() -> bytes:
            if not root.is_dir():
                raise NotADirectoryError(f"Not a directory: {root}")
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w") as tar:
                for entry in sorted(root.iterdir()):
                    tar.add(entry, arcname=f"./{entry.name}", filter=skipped)
            return buffer.getvalue()

        return await asyncio.to_thread(pack)

    async def unpack(self, path: str, data: bytes) -> None:
        root = self._path(path)

        def unpack() -> None:
            root.mkdir(parents=True, exist_ok=True)
            for entry in root.iterdir():
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                tar.extractall(root, filter="data")

        await asyncio.to_thread(unpack)

    async def alive(self) -> bool:
        return True

    def terminal_command(self, command: str, cwd: str) -> TerminalCommand:
        """See `TerminalEnvironment`.

        Raises:
            FileNotFoundError: `cwd` does not exist.
        """
        directory = self._path(cwd)
        if not directory.is_dir():
            raise FileNotFoundError(f"No such directory: {directory}")
        script = 'cd -- "$1" && exec sh -c "$2"'
        return TerminalCommand(["sh", "-c", script, "sh", str(directory), command])


def _kill(process: Process) -> None:
    """Kill every process of a command, not only its shell."""
    with suppress(ProcessLookupError, PermissionError):
        if sys.platform == "win32":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)


async def _exited(process: asyncio.subprocess.Process) -> None:
    """Wait for `process` to end; `wait()` also waits for its pipes to close."""
    delay = 0.001
    while process.returncode is None:
        await asyncio.sleep(delay)
        delay = min(delay * 2, 0.05)
