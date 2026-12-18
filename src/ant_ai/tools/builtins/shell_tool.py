from __future__ import annotations

import asyncio
import os
import re
import signal
import sys
from asyncio.subprocess import DEVNULL, PIPE, Process
from contextlib import suppress
from re import Pattern
from typing import Any

from pydantic import Field

from ant_ai.tools.tool import Tool, ToolError, truncate

# `;`, `&&`, `||`, `|`, `|&`, newline and `&`, but not the `&` of redirections like `2>&1`.
_COMMAND_SEPARATOR: Pattern[str] = re.compile(r"&&|\|\||\|&?|;|\n|(?<![<>])&(?!>)")
_COMMAND_SUBSTITUTION: Pattern[str] = re.compile(r"\$\(|`|<\(|>\(")
# Output that programs left in the background still write, once the command has
# exited, is read for this long.
_DRAIN_SECONDS = 0.2
# Of an output, only this many bytes from its start and its end are kept in memory.
_CAPTURE_BYTES = 1 << 20


class ShellTool(Tool):
    """
    Execute shell commands in the agent workspace.

    Example:
        ```python
        from ant_ai.agent import Agent
        from ant_ai.tools.builtins.shell_tool import ShellTool

        shell = ShellTool(
            cwd="/path/to/project",
            timeout=30,
            blocked_commands=["rm\\s+-rf\\b", "shutdown", "reboot"],
        )
        agent = Agent(tools=[shell], ...)
        ```

        The agent can now call:

            - ShellTool_run(command="python3 main.py")
            - ShellTool_run(command="pytest tests/ -q")

    Notes:
        Commands are filtered before execution against `allowed_commands` (allowlist)
        and `blocked_commands` (denylist), both expressed as regex patterns.
        With an allowlist, a chained command (`;`, `&&`, `||`, `|`, `&`, newline) runs
        only if every command in the chain matches a pattern, and command
        substitution (`$(...)`, backticks) is refused. Each command must match a
        pattern from its start (`re.match`): end the pattern with `\\b` (e.g.
        `ls\\b`) so that it does not also allow longer names (`lsof`).
        A refused command raises `ToolError`, which the agent sees as an error.
        `run` returns when the command's shell exits: programs it starts with
        `&` keep running. A timeout, or a cancelled call, kills the command and
        what it started; a timeout returns the output so far with `timed_out`.
    """

    cwd: str = Field(
        default=".", description="Directory the commands run in; the current one."
    )
    timeout: int = Field(default=60, description="Seconds a command may run.")
    max_output_chars: int | None = Field(
        default=10_000,
        ge=1,
        description="The most characters of each of stdout and stderr that reach "
        "the model, half from the start and half from the end. None for no limit.",
    )
    allowed_commands: list[str] | None = None
    blocked_commands: list[str] | None = None

    async def run(self, command: str) -> dict:
        """Execute a shell command in the workspace. Prefer running scripts by filename (e.g. `python3 hello.py`) over passing file contents inline. Long output keeps its start and end.

        Args:
            command: The shell command to execute.

        Returns:
            A dict with keys: stdout, stderr, returncode (null if it timed out), timed_out.
        """
        violation: str | None = self._policy_violation(command)
        if violation is not None:
            raise ToolError(violation)
        try:
            process: Process = await asyncio.create_subprocess_shell(
                command,
                cwd=self.cwd,
                stdin=DEVNULL,
                stdout=PIPE,
                stderr=PIPE,
                # A group of its own, to kill what it starts.
                process_group=0 if sys.platform != "win32" else None,
            )
        except FileNotFoundError as exc:
            raise ToolError(f"Working directory not found: {self.cwd}") from exc
        out, err = _Capture(_CAPTURE_BYTES), _Capture(_CAPTURE_BYTES)
        reading = asyncio.gather(
            _collect(process.stdout, out), _collect(process.stderr, err)
        )
        timed_out = False
        try:
            try:
                async with asyncio.timeout(self.timeout):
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
        return {
            "stdout": out.text(),
            "stderr": err.text(),
            "returncode": None if timed_out else process.returncode,
            "timed_out": timed_out,
        }

    def process_output(self, output: Any, name: str, args: dict[str, Any]) -> Any:
        """Keep the start and the end of a long stdout and stderr, where a failing command says why."""
        if self.max_output_chars is None or not isinstance(output, dict):
            return super().process_output(output, name, args)
        hint = "filter the output, e.g. with `grep`, `head` or `tail`"
        return output | {
            stream: truncate(output[stream], self.max_output_chars, hint=hint)
            for stream in ("stdout", "stderr")
            if isinstance(output.get(stream), str)
        }

    def _policy_violation(self, command: str) -> str | None:
        """Return why `command` is refused by the allow/block lists, or None if it may run."""
        if self.allowed_commands and not _is_allowed(command, self.allowed_commands):
            return "Command not allowed by policy"
        if self.blocked_commands and _any_pattern(self.blocked_commands).search(
            command
        ):
            return "Command is blocked by policy"
        return None


class _Capture:
    """Keeps the first and last `limit // 2` bytes added, and counts the rest."""

    def __init__(self, limit: int) -> None:
        self._head_limit: int = limit // 2
        self._tail_limit: int = limit - self._head_limit
        self._head = bytearray()
        self._tail = bytearray()
        self._total: int = 0

    def add(self, chunk: bytes) -> None:
        self._total += len(chunk)
        room: int = self._head_limit - len(self._head)
        if room > 0:
            self._head += chunk[:room]
            chunk = chunk[room:]
        if chunk and self._tail_limit:
            self._tail += chunk
            if len(self._tail) > self._tail_limit:
                del self._tail[: len(self._tail) - self._tail_limit]

    @property
    def omitted(self) -> int:
        return self._total - len(self._head) - len(self._tail)

    def text(self) -> str:
        """The output kept, with a line where bytes were left out."""
        head: str = self._head.decode(errors="replace")
        tail: str = self._tail.decode(errors="replace")
        if not self.omitted:
            return head + tail
        return f"{head}\n[… {self.omitted:,} bytes left out …]\n{tail}"


async def _collect(stream: asyncio.StreamReader | None, capture: _Capture) -> None:
    """Read `stream` to its end into `capture`."""
    if stream is None:
        return
    while chunk := await stream.read(1 << 16):
        capture.add(chunk)


def _kill(process: Process) -> None:
    """Kill every process of a command, not only its shell."""
    with suppress(ProcessLookupError, PermissionError):
        if sys.platform == "win32":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)


async def _exited(process: Process) -> None:
    """Wait for `process` to end; `wait()` also waits for its pipes to close."""
    delay: float = 0.001
    while process.returncode is None:
        await asyncio.sleep(delay)
        delay = min(delay * 2, 0.05)


def _any_pattern(patterns: list[str]) -> Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


def _is_allowed(command: str, patterns: list[str]) -> bool:
    """Whether every command in the chain matches a pattern, with no command substitution."""
    allowed: Pattern[str] = _any_pattern(patterns)
    parts: list[str] = [
        p.strip() for p in _COMMAND_SEPARATOR.split(command) if p.strip()
    ]
    return (
        not _COMMAND_SUBSTITUTION.search(command)
        and bool(parts)
        and all(allowed.match(part) for part in parts)
    )
