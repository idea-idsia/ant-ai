from __future__ import annotations

import asyncio
import re
from asyncio import Task
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from loguru import logger
from pydantic import ValidationError

from ant_ai.environment.local import WORKSPACE_ENV
from ant_ai.sandbox._mailbox import TOO_LONG
from ant_ai.sandbox.layout import (
    PROJECT_DIR,
    PYTHON,
    SITE_DIR,
)
from ant_ai.sandbox.messages import (
    INBOX,
    OUTBOX,
    REQUEST,
    worker_message,
)
from ant_ai.sandbox.protocol import SandboxError

if TYPE_CHECKING:
    from ant_ai.environment.protocol import ExecResult
    from ant_ai.sandbox.messages import (
        HostMessage,
        OutcomeMessage,
        ServeRequest,
    )
    from ant_ai.sandbox.protocol import SandboxBackend

_MAILBOX = f"{SITE_DIR}/ant_ai/sandbox/_mailbox.py"
_POLL_SECONDS = 20.0
_KILL_AFTER = 2.0
_STDERR_TAIL = 4000
_KILLED = 137


class WorkerStoppedError(SandboxError):
    """The worker ended, though the sandbox may well be fine."""


class Channel:
    """The worker in a sandbox, and the messages exchanged with it.

    Everything goes through `SandboxBackend.exec`, so it works with any backend.

    Args:
        backend: The started sandbox, with the runtime installed.
    """

    def __init__(self, backend: SandboxBackend) -> None:
        self._backend: SandboxBackend = backend
        self._dir: str | None = None
        self._worker: Task[ExecResult] | None = None
        self._offset: int = 0
        self._pending: list[bytes] = []
        self._writing = asyncio.Lock()
        self._write_failure: SandboxError | None = None
        self._closing: Task[None] | None = None

    async def open(self, request: ServeRequest) -> None:
        """Start the worker on `request`."""
        created = await self._exec(
            "run_dir=$(mktemp -d /tmp/ant-ai-XXXXXXXX) && "
            f'cat >"$run_dir/{REQUEST}" && echo "$run_dir"',
            stdin=request.model_dump_json().encode(),
        )
        run_dir = created.out.strip()
        if created.returncode or not re.fullmatch(r"/tmp/ant-ai-\w+", run_dir):
            raise SandboxError(f"Cannot create a run directory: {created.err}")
        self._dir = run_dir
        log = f"{run_dir}/worker.log"
        self._worker = asyncio.create_task(
            self._exec(
                # Last, so that the programs of the image come first.
                f'PATH="$PATH:{SITE_DIR}/bin" '
                f"{PYTHON} -I {_MAILBOX} run {run_dir} {PROJECT_DIR} >{log} 2>&1; "
                f"status=$?; tail -c {_STDERR_TAIL} {log} >&2; exit $status",
                env={
                    WORKSPACE_ENV: self._backend.workdir,
                    # Importing LiteLLM downloads its price list otherwise.
                    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                    # And loads a `.env` into the environment the tools inherit.
                    "LITELLM_MODE": "PRODUCTION",
                },
            )
        )

    async def messages(self) -> AsyncIterator[OutcomeMessage]:
        """Yield what the worker sends.

        Raises:
            WorkerStoppedError: The worker ended.
            SandboxError: It sent something invalid, or nothing can be read.
        """
        while True:
            exited, lines = await self._next_lines()
            for line in lines:
                try:
                    message = worker_message.validate_json(line)
                except ValidationError as exc:
                    raise SandboxError("Invalid message from the sandbox") from exc
                yield message
            if exited is not None and not lines:
                killed = " (killed, perhaps for lack of memory)"
                raise WorkerStoppedError(
                    f"The worker stopped with status {exited.returncode}"
                    f"{killed if exited.returncode == _KILLED else ''}: "
                    f"{exited.err[-_STDERR_TAIL:].strip()}"
                )

    async def send(self, message: HostMessage) -> None:
        """Deliver `message`; those sent while another is on its way go together.

        Raises:
            SandboxError: It may not have arrived, and no later one will.
        """
        self._pending.append(message.model_dump_json().encode() + b"\n")
        # Shielded: a cancelled sender must not leave half a line behind.
        await asyncio.shield(self._flush())

    async def close(self) -> None:
        """Stop the worker and every process it started. Safe to call twice."""
        if self._closing is None:
            self._closing = asyncio.create_task(self._close())
        await asyncio.shield(self._closing)

    async def _close(self) -> None:
        if self._dir is not None:
            try:
                await self._exec(
                    f"{PYTHON} -I -S {_MAILBOX} close {self._dir} {_KILL_AFTER}"
                )
            except Exception as exc:
                logger.warning("sandbox: could not stop the worker: {}", exc)
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)

    async def _next_lines(self) -> tuple[ExecResult | None, list[str]]:
        """Wait for lines of the outbox; also return the worker's result if it exited."""
        if self._worker is None:
            raise SandboxError("The channel is not open")
        if not self._worker.done():
            polling = asyncio.create_task(self._poll(_POLL_SECONDS))
            try:
                await asyncio.wait(
                    {polling, self._worker}, return_when=asyncio.FIRST_COMPLETED
                )
                if polling.done():
                    return None, polling.result()
            finally:
                if not polling.done():
                    polling.cancel()
                    await asyncio.gather(polling, return_exceptions=True)
        # What it wrote before exiting is still to be read.
        return self._worker.result(), await self._poll(0)

    async def _poll(self, seconds: float) -> list[str]:
        result = await self._exec(
            f"{PYTHON} -I -S {_MAILBOX} poll {self._dir}/{OUTBOX} {self._offset} {seconds}"
        )
        if result.returncode == TOO_LONG:
            raise SandboxError("A message from the sandbox is too long")
        # Not `splitlines`: JSON strings may hold other line separators.
        offset, *lines = result.out.split("\n")
        if result.returncode or not offset.isdecimal():
            raise SandboxError(f"Cannot read from the sandbox: {result.err}")
        self._offset = int(offset)
        return [line for line in lines if line]

    async def _flush(self) -> None:
        async with self._writing:
            # Part of a line may have arrived, so nothing can follow it.
            if self._write_failure is not None:
                raise self._write_failure
            if not self._pending:
                return
            data = b"".join(self._pending)
            self._pending.clear()
            try:
                await self._append(INBOX, data)
            except Exception as exc:
                self._write_failure = (
                    exc
                    if isinstance(exc, SandboxError)
                    else SandboxError(f"Cannot write to the sandbox: {exc}")
                )
                raise self._write_failure from exc.__cause__

    async def _append(self, name: str, data: bytes) -> None:
        result = await self._exec(f"cat >>{self._dir}/{name}", stdin=data)
        if result.returncode:
            raise SandboxError(f"Cannot write to the sandbox: {result.err}")

    async def _exec(
        self,
        command: str,
        env: dict[str, str] | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        result = await self._backend.exec(command, env=env, stdin=stdin)
        if result.timed_out:
            raise SandboxError(f"A command of the sandbox timed out: {command}")
        return result
