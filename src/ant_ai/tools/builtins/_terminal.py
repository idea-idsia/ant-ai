"""Programs that keep running in a terminal between calls of a tool."""

from __future__ import annotations

import atexit
import codecs
import os
import select
import signal
import subprocess
import threading
import time
import weakref
from contextlib import suppress

from ant_ai.environment.protocol import TerminalCommand
from ant_ai.tools.tool import ToolError, is_cancelled

_CHUNK = 1 << 16
_PAUSE = 0.1
# A program that has printed and then stays quiet this long is likely waiting.
_QUIET = 0.4
_MAX_UNREAD = 100_000
_WRITE_SECONDS = 10.0
_STOP_SECONDS = 15.0
# The shell opens the terminal itself: that makes it the one Ctrl-C works on.
_LAUNCH = 'exec <"$1" >"$1" 2>&1; shift; exec "$@"'

# Each runs in a session of its own, which nothing else stops when we exit.
_running: weakref.WeakSet[Terminal] = weakref.WeakSet()


@atexit.register
def _kill_running() -> None:
    for terminal in list(_running):
        terminal.kill()


class Terminal:
    """A program in a terminal of its own; a thread collects what it prints.

    Args:
        command: How to start and stop the program, from a `TerminalEnvironment`.
    """

    def __init__(self, command: TerminalCommand) -> None:
        # Not at the top: they do not exist on Windows.
        import pty
        import termios

        self._stop: list[str] | None = command.stop
        self._terminal, inside = pty.openpty()
        try:
            modes = termios.tcgetattr(inside)
            modes[1] &= ~termios.ONLCR
            modes[3] &= ~termios.ECHO
            termios.tcsetattr(inside, termios.TCSANOW, modes)
            os.set_blocking(self._terminal, False)
            self._process = subprocess.Popen(
                ["sh", "-c", _LAUNCH, "sh", os.ttyname(inside), *command.start],
                env={**os.environ, "TERM": "dumb"},
                stdin=inside,
                stdout=inside,
                stderr=inside,
                start_new_session=True,
            )
        except BaseException:
            os.close(self._terminal)
            raise
        finally:
            os.close(inside)
        self._changed = threading.Condition()
        self._unread: str = ""
        self._dropped: bool = False
        self._last_output: float = 0.0
        self._ended: bool = False
        self._killed = threading.Event()
        _running.add(self)
        threading.Thread(target=self._collect, daemon=True).start()

    def _collect(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while not self._killed.is_set():
            if not select.select([self._terminal], [], [], _PAUSE)[0]:
                # A program it left in the background may hold the terminal.
                if self._process.poll() is not None:
                    # It may have printed since `select` gave up.
                    while data := self._read_now():
                        self._add(decoder.decode(data))
                    break
                continue
            try:
                data = os.read(self._terminal, _CHUNK)
            except BlockingIOError:
                continue
            except OSError:  # how Linux reports that no program uses it
                data = b""
            if not data:
                while self._process.poll() is None and not self._killed.wait(_PAUSE):
                    pass
                break
            self._add(decoder.decode(data))
        with self._changed:
            if rest := decoder.decode(b"", final=True):
                self._add(rest)
            self._ended = True
            # Closing it makes the system hang up on whatever still uses it.
            os.close(self._terminal)
            self._changed.notify_all()

    def _read_now(self) -> bytes:
        """What is ready to read, without waiting; empty when nothing is."""
        try:
            return os.read(self._terminal, _CHUNK)
        except OSError:  # nothing more, or no program uses it
            return b""

    def _add(self, text: str) -> None:
        with self._changed:
            unread = self._unread + text
            self._dropped = self._dropped or len(unread) > _MAX_UNREAD
            self._unread = unread[-_MAX_UNREAD:]
            self._last_output = time.monotonic()
            self._changed.notify_all()

    def read(self, wait: float) -> tuple[str, int | None]:
        """What it printed since the last call, and its exit status if it ended."""
        deadline = time.monotonic() + wait
        with self._changed:
            while not self._ended and not is_cancelled():
                now = time.monotonic()
                quiet = self._unread and now - self._last_output >= _QUIET
                if quiet or now >= deadline:
                    break
                self._changed.wait(min(_PAUSE, deadline - now))
            output, self._unread = self._unread, ""
            if self._dropped:
                output = f"[earlier output dropped]\n{output}"
                self._dropped = False
            ended = self._ended
        return output, self._process.wait() if ended else None

    def write(self, text: str) -> None:
        """Type `text`.

        Raises:
            ToolError: The program does not read it.
        """
        data = text.encode()
        deadline = time.monotonic() + _WRITE_SECONDS
        while data:
            # Under the lock, as the other thread closes the terminal.
            with self._changed:
                if self._ended:
                    return
                try:
                    data = data[os.write(self._terminal, data) :]
                    continue
                except BlockingIOError:
                    pass
                except OSError:
                    return
            if time.monotonic() > deadline:
                raise ToolError("The program is not reading its input")
            time.sleep(0.02)

    def kill(self) -> None:
        """Kill the program and what runs in the foreground of its terminal."""
        if self._stop is not None and self._process.poll() is None:
            with suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    self._stop,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=_STOP_SECONDS,
                )
        with self._changed:
            groups = {self._process.pid}
            if not self._ended:
                with suppress(OSError):
                    groups.add(os.tcgetpgrp(self._terminal))
        for group in groups:
            if group > 0:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(group, signal.SIGKILL)
        self._killed.set()
        self._process.wait()
        _running.discard(self)
