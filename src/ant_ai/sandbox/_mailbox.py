"""The script the host runs in the sandbox, with the runtime's own Python.

    _mailbox.py run DIR PROJECT           serve the tools of DIR's request
    _mailbox.py poll FILE OFFSET SECONDS  wait for complete lines past OFFSET
    _mailbox.py close DIR SECONDS         stop the run of DIR and remove it

Only the standard library is imported here: `poll` runs at every exchange.
"""

import os
import shutil
import signal
import sys
import time
from pathlib import Path

MAX_LINE = 32 * 1024 * 1024
MAX_POLL = 4 * 1024 * 1024
TOO_LONG = 3
"""Exit status of `poll` when a line is longer than `MAX_LINE`."""

PID_FILE = "worker.pid"


def run(run_dir: Path, project: Path) -> None:
    """Become the leader of a process group of its own, then run the worker."""
    if os.getpgrp() != os.getpid():
        os.setsid()
    # Fails when `close` has already taken the directory away.
    (run_dir / PID_FILE).write_text(str(os.getpid()))
    from ant_ai.sandbox.tool_server import main

    main(run_dir, project)


def poll(path: Path, offset: int, timeout: float) -> int:
    """Print the next offset, then the complete lines of `path` past `offset`."""
    deadline = time.monotonic() + timeout
    pause = 0.002
    while not (lines := _read_lines(path, offset)):
        if lines is None:
            return TOO_LONG
        left = deadline - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(pause, left))
        pause = min(pause * 1.5, 0.01)
    sys.stdout.buffer.write(b"%d\n" % (offset + len(lines)) + lines)
    sys.stdout.buffer.flush()
    return 0


def _read_lines(path: Path, offset: int) -> bytes | None:
    """The complete lines past `offset`, about `MAX_POLL` at most; None if one is too long."""
    try:
        with path.open("rb") as file:
            file.seek(offset)
            data = file.read(MAX_POLL)
            if b"\n" not in data:
                data += file.readline(MAX_LINE - len(data) + 1)
    except FileNotFoundError:
        return b""
    end = data.rfind(b"\n") + 1
    return None if not end and len(data) > MAX_LINE else data[:end]


def close(run_dir: Path, grace: float) -> None:
    """Stop the worker and everything it started, then remove `run_dir`."""
    # Moved first, so that a worker still starting cannot write its PID file
    # unseen: it fails instead.
    closed = run_dir.with_name(f"{run_dir.name}.closed")
    try:
        run_dir.rename(closed)
    except FileNotFoundError:
        return
    try:
        leader = int((closed / PID_FILE).read_text())
    except FileNotFoundError, ValueError:
        leader = 0
    if leader > 1:
        # Taken first: once the worker is gone, they no longer descend from it.
        sessions = _sessions(leader)
        deadline = time.monotonic() + grace
        alive = _signal(sessions, signal.SIGTERM)
        while alive and time.monotonic() < deadline:
            time.sleep(0.02)
            alive = _signal(sessions, 0)
        if alive:
            _signal(sessions, signal.SIGKILL)
    shutil.rmtree(closed, ignore_errors=True)


def _signal(sessions: set[int], number: int) -> bool:
    """Signal the process groups of `sessions`; False if none is left to receive it."""
    reached = False
    for group in _groups(sessions):
        try:
            os.killpg(group, number)
            reached = True
        except ProcessLookupError, PermissionError:
            continue
    return reached


def _sessions(leader: int) -> set[int]:
    """The session of `leader` and those its descendants began, as a terminal does."""
    processes = _processes()
    sessions = {leader}
    descendants = {leader}
    found = True
    while found:
        found = False
        for pid, (parent, _, session) in processes.items():
            if parent in descendants and pid not in descendants:
                descendants.add(pid)
                sessions.add(session)
                found = True
    return sessions


def _groups(sessions: set[int]) -> set[int]:
    """The process groups of `sessions`: tools may start some of their own."""
    groups = set(sessions)
    for _, group, session in _processes().values():
        if session in sessions:
            groups.add(group)
    return groups


def _processes() -> dict[int, tuple[int, int, int]]:
    """The parent, process group and session of each process."""
    processes = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            # The name of the program, in parentheses, may hold spaces.
            fields = stat.read_text().rpartition(")")[2].split()
            parent, group, session = (int(field) for field in fields[1:4])
            processes[int(stat.parent.name)] = (parent, group, session)
        except OSError, ValueError:
            continue
    return processes


if __name__ == "__main__":
    command, target, *rest = sys.argv[1:]
    if command == "run":
        run(Path(target), Path(rest[0]))
    elif command == "poll":
        sys.exit(poll(Path(target), int(rest[0]), float(rest[1])))
    elif command == "close":
        close(Path(target), float(rest[0]))
