from __future__ import annotations

import asyncio
import re
import sys
import uuid
from contextlib import suppress
from re import Pattern

from pydantic import Field, PrivateAttr

from ant_ai.core._sync import finish
from ant_ai.core.types import InvocationContext
from ant_ai.environment.local import LocalEnvironment
from ant_ai.environment.protocol import Environment, ExecResult
from ant_ai.tools.builtins._terminal import Terminal
from ant_ai.tools.tool import Tool, ToolError, is_cancelled

_MAX_WAIT = 120.0
# About the most that the output of one command takes on disk, for each stream.
_MAX_FILE = 64 << 20
# `;`, `&&`, `||`, `|`, `|&`, newline and `&`, but not the `&` of redirections like `2>&1`.
_COMMAND_SEPARATOR: Pattern[str] = re.compile(r"&&|\|\||\|&?|;|\n|(?<![<>])&(?!>)")
_COMMAND_SUBSTITUTION: Pattern[str] = re.compile(r"\$\(|`|<\(|>\(")

# The command writes to files, not to the pipes of `exec`: programs it leaves in
# the background would keep those open, and the call would wait for them.
# A loop beside it empties a file that grows over `$4` bytes, after it has kept its
# first and last `$3` bytes in `.head` and `.tail`, and its size in `.cut`.
_RUN = """mkdir -p -m 700 -- "$1" && : >"$1/out" && : >"$1/err" || exit 125
(
  cd -- "$1" || exit
  ended=
  trap 'ended=1' TERM
  while [ -z "$ended" ]; do
    for name in out err; do
      size=$(($(wc -c <$name)))
      [ "$size" -gt "$4" ] || continue
      [ -e $name.head ] || head -c "$3" $name >$name.head
      tail -c "$3" $name >$name.new && mv $name.new $name.tail
      echo "$size" >>$name.cut
      : >$name
    done
    [ -z "$ended" ] || break
    { sleep 0.2 || sleep 1; } &
    wait $!
  done
) </dev/null >/dev/null 2>&1 &
watcher=$!
sh -c "$2" </dev/null >>"$1/out" 2>>"$1/err"
status=$?
{ kill "$watcher"; wait "$watcher"; } 2>/dev/null
echo "$status" >"$1/rc"
"""
# Prints `<status or -> <bytes of stdout> <bytes of stderr>`, then the start and
# end of each, `$2` bytes at most, and removes the run's directory.
_READ = """cd -- "$1" 2>/dev/null || exit 125
limit=$2 half=$(($2 / 2))
total() {
  sum=$(($(wc -c <"$1")))
  if [ -e "$1.cut" ]; then
    while read -r size; do sum=$((sum + size)); done <"$1.cut"
  fi
  echo "$sum"
}
emit() {
  if [ -e "$1.cut" ]; then
    head -c "$half" "$1.head"; cat "$1.tail" "$1" | tail -c "$((limit - half))"
  elif [ "$(wc -c <"$1")" -le "$limit" ]; then cat "$1"
  else head -c "$half" "$1"; tail -c "$((limit - half))" "$1"; fi
}
printf '%s %s %s\\n' "$(cat rc 2>/dev/null || echo -)" "$(total out)" "$(total err)"
emit out
emit err
cd / && rm -rf -- "$1"
"""


class ShellTool(Tool):
    """
    Execute shell commands in an environment: this machine by default, or a sandbox.

    Example:
        ```python
        from ant_ai.agent import Agent
        from ant_ai.sandbox import Sandbox
        from ant_ai.tools.builtins.shell_tool import ShellTool

        shell = ShellTool(
            timeout=30,
            blocked_commands=["rm\\s+-rf\\b", "shutdown", "reboot"],
        )
        agent = Agent(tools=[shell], ...)

        async with Sandbox("python:3.14") as sandbox:
            await sandbox.agent(agent).ainvoke(state)
        ```

        The agent can now call:

            - ShellTool_run(command="python3 main.py")
            - ShellTool_run(command="pytest tests/ -q", timeout=600)

        With `interactive=True` it can also start programs that stay open between
        calls, such as an interpreter, a debugger or a server, and type into them:

            - ShellTool_start(command="python3 -i")
            - ShellTool_send(session="1", text="print(1 + 1)\\n")
            - ShellTool_stop(session="1")

    Notes:
        Commands are filtered before execution against `allowed_commands` (allowlist)
        and `blocked_commands` (denylist), both expressed as regex patterns.
        With an allowlist, a chained command (`;`, `&&`, `||`, `|`, `&`, newline) runs
        only if every command in the chain matches a pattern, and command
        substitution (`$(...)`, backticks) is refused. Each command must match a
        pattern from its start (`re.match`): end the pattern with `\\b` (e.g.
        `ls\\b`) so that it does not also allow longer names (`lsof`).
        `start` follows both lists. Typed text is only searched for
        `blocked_commands`, so an allowed interpreter can run anything.
        A refused command raises `ToolError`, which the agent sees as an error.
        `run` returns when the command's shell exits: programs it starts with
        `&` keep running. A timeout returns the output so far with `timed_out`.
    """

    env: Environment = Field(
        default_factory=LocalEnvironment,
        exclude=True,
        description="Where the commands run: this machine by default, or a sandbox.",
    )
    cwd: str = Field(
        default=".",
        description="Directory the commands run in, from the environment's working "
        "directory; on this machine, the current one, or in a sandbox's worker its "
        "workspace.",
    )
    timeout: int = Field(
        default=60, description="Seconds a command may run by default."
    )
    max_timeout: int = Field(
        default=900, description="The most seconds the model may ask a command to run."
    )
    max_output: int = Field(
        default=10_000,
        description="The most bytes of each output returned to the model, half from "
        "its start and half from its end.",
    )
    allowed_commands: list[str] | None = None
    blocked_commands: list[str] | None = None
    interactive: bool = Field(
        default=False,
        description="Add the tools `start`, `send` and `stop`, for programs that "
        "stay open between calls. Needs a Unix system.",
    )
    max_sessions: int = Field(
        default=8, description="The most programs one conversation may keep open."
    )
    # By conversation, as one tool serves every conversation of its agent.
    _sessions: dict[str | None, dict[str, Terminal]] = PrivateAttr(default_factory=dict)
    _started: dict[str | None, int] = PrivateAttr(default_factory=dict)

    def _runs_on_host(self) -> bool:
        # Bound to a sandbox, it acts on it from here.
        return not isinstance(self.env, LocalEnvironment)

    def _bind_to(self, env: Environment, *, terminal: bool) -> Tool | None:
        # Not a subclass, which may do more than act through its `env`.
        if (
            type(self) is not ShellTool
            or "env" in self.model_fields_set
            or (self.interactive and not terminal)
        ):
            return None
        return ShellTool.model_validate({**dict(self), "env": env})

    def _expand_namespace(self) -> list[Tool]:
        tools = super()._expand_namespace()
        if self.interactive:
            return tools
        added = {f"{self.name}_{method}" for method in ("start", "send", "stop")}
        return [tool for tool in tools if tool.name not in added]

    async def run(self, command: str, timeout: int | None = None) -> dict:
        """Execute a shell command in the workspace. Prefer running scripts by filename (e.g. `python3 hello.py`) over passing file contents inline. Long output keeps its start and end.

        Args:
            command: The shell command to execute.
            timeout: Seconds before the command is killed; give more for a long build or test run.

        Returns:
            A dict with keys: stdout, stderr, returncode (null if it timed out), timed_out, omitted (bytes left out of the middle of the output).
        """
        violation: str | None = self._policy_violation(command)
        if violation is not None:
            raise ToolError(violation)
        if timeout is not None and timeout < 1:
            raise ToolError("timeout must be 1 or more")
        seconds: int = min(timeout or self.timeout, self.max_timeout)
        try:
            result: ExecResult = await self._execute(command, seconds)
        except FileNotFoundError as exc:
            raise ToolError(f"Working directory not found: {self.cwd}") from exc
        return {
            "stdout": _text(result.stdout, result.stdout_omitted),
            "stderr": _text(result.stderr, result.stderr_omitted),
            "returncode": result.returncode,
            "timed_out": result.timed_out,
            "omitted": result.stdout_omitted + result.stderr_omitted,
        }

    async def _execute(self, command: str, timeout: int) -> ExecResult:
        """Run `command`, returning when its shell exits, cut to `max_output`."""
        if sys.platform == "win32" and isinstance(self.env, LocalEnvironment):
            return await self.env.exec(
                command, cwd=self.cwd, timeout=timeout, max_output=self.max_output
            )
        run_dir = f"/tmp/ant-ai-run-{uuid.uuid4().hex}"
        keep, most = str(self.max_output), str(max(_MAX_FILE, self.max_output))
        try:
            ran = await self.env.exec(
                ["sh", "-c", _RUN, "sh", run_dir, command, keep, most],
                cwd=self.cwd,
                timeout=timeout,
            )
            read = await self.env.exec(
                ["sh", "-c", _READ, "sh", run_dir, keep],
                max_output=2 * self.max_output + 1024,
            )
        except Exception, asyncio.CancelledError:
            with suppress(Exception):
                await finish(self.env.exec(["rm", "-rf", "--", run_dir], timeout=30))
            raise
        header, _, body = read.stdout.partition(b"\n")
        fields = header.decode(errors="replace").split()
        if not read.ok or len(fields) != 3:
            raise ToolError(f"Could not run the command: {ran.err or read.err}")
        status, sizes = fields[0], [int(size) for size in fields[1:]]
        kept = [min(size, self.max_output) for size in sizes]
        return ExecResult(
            stdout=body[: kept[0]],
            stderr=body[kept[0] : kept[0] + kept[1]],
            returncode=None if ran.timed_out or status == "-" else int(status),
            timed_out=ran.timed_out,
            stdout_omitted=sizes[0] - kept[0],
            stderr_omitted=sizes[1] - kept[1],
        )

    def start(
        self, command: str, wait: float = 10, ctx: InvocationContext | None = None
    ) -> dict:
        """Start a program that stays open between calls, such as `python3 -i` or a server. For a command that just ends, use `run`.

        Returns what it has printed once it exits, pauses, or `wait` is over. If it is still running, use its `session` to type into it or to read more.

        Args:
            command: The shell command to start.
            wait: The most seconds to wait for output.

        Returns:
            A dict with keys: session, output, running, returncode.
        """
        violation = self._policy_violation(command)
        if violation is not None:
            raise ToolError(violation)
        conversation = _conversation(ctx)
        sessions = self._sessions.setdefault(conversation, {})
        if len(sessions) >= self.max_sessions:
            raise ToolError(f"Too many sessions: stop one of {', '.join(sessions)}")
        terminal_command = getattr(self.env, "terminal_command", None)
        if terminal_command is None:
            raise ToolError(
                f"{type(self.env).__name__} cannot run programs in a terminal"
            )
        try:
            terminal = Terminal(terminal_command(command, self.cwd))
        except FileNotFoundError as exc:
            raise ToolError(f"Working directory not found: {self.cwd}") from exc
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        # Numbered, so that the same work gives the same results.
        name = str(self._started.get(conversation, 0) + 1)
        self._started[conversation] = int(name)
        sessions[name] = terminal
        result = self._read(sessions, name, wait)
        if is_cancelled() and name in sessions:
            # Nobody will learn its name.
            sessions.pop(name).kill()
        return result

    def send(
        self,
        session: str,
        text: str = "",
        wait: float = 10,
        ctx: InvocationContext | None = None,
    ) -> dict:
        """Type into a running program and return what it printed since the last call.

        Args:
            session: The session, from `start`.
            text: What to type. End it with a newline to press Enter; `\\u0003` is Ctrl-C and `\\u0004` is Ctrl-D. Leave it empty to only read.
            wait: The most seconds to wait for output.

        Returns:
            A dict with keys: session, output, running, returncode.
        """
        sessions = self._sessions.get(_conversation(ctx), {})
        terminal = _session(sessions, session)
        if self._is_blocked(text):
            raise ToolError("Input is blocked by policy")
        terminal.write(text)
        return self._read(sessions, session, wait)

    def stop(self, session: str, ctx: InvocationContext | None = None) -> str:
        """Kill the program of a session.

        Args:
            session: The session, from `start`.
        """
        sessions = self._sessions.get(_conversation(ctx), {})
        _session(sessions, session).kill()
        sessions.pop(session, None)
        return f"Stopped {session}"

    def _read(self, sessions: dict[str, Terminal], name: str, wait: float) -> dict:
        output, returncode = _session(sessions, name).read(min(wait, _MAX_WAIT))
        if returncode is not None:
            sessions.pop(name, None)
        return {
            "session": name,
            "output": output,
            "running": returncode is None,
            "returncode": returncode,
        }

    def _policy_violation(self, command: str) -> str | None:
        """Return why `command` is refused by the allow/block lists, or None if it may run."""
        if self.allowed_commands and not _is_allowed(command, self.allowed_commands):
            return "Command not allowed by policy"
        if self._is_blocked(command):
            return "Command is blocked by policy"
        return None

    def _is_blocked(self, text: str) -> bool:
        return bool(
            self.blocked_commands and _any_pattern(self.blocked_commands).search(text)
        )


def _conversation(ctx: InvocationContext | None) -> str | None:
    return ctx.session_id if ctx is not None else None


def _session(sessions: dict[str, Terminal], name: str) -> Terminal:
    try:
        return sessions[name]
    except KeyError:
        known = ", ".join(sessions) or "none"
        raise ToolError(f"No session '{name}'; running: {known}") from None


def _text(output: bytes, omitted: int) -> str:
    """`output` as text, with a line where `omitted` bytes were left out."""
    if not omitted:
        return output.decode(errors="replace")
    half = len(output) // 2
    head, tail = output[:half], output[half:]
    return (
        f"{head.decode(errors='replace')}\n[… {omitted:,} bytes left out …]\n"
        f"{tail.decode(errors='replace')}"
    )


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
