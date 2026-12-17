"""Calls tools that run in a worker in the sandbox."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.sandbox.channel import Channel, WorkerStoppedError
from ant_ai.sandbox.context import context_module, encode_context
from ant_ai.sandbox.messages import (
    CallMessage,
    CancelMessage,
    DefineMessage,
    ServeRequest,
)
from ant_ai.sandbox.protocol import SandboxError, SandboxUnavailableError
from ant_ai.tools.tool import Tool, ToolError, current_tool_call

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from ant_ai.core.types import InvocationContext
    from ant_ai.sandbox.messages import HostMessage, OutcomeMessage
    from ant_ai.sandbox.protocol import SandboxBackend
    from ant_ai.sandbox.shipping import Shipment
    from ant_ai.sandbox.sources import Sources

type CallTool = Callable[
    [str, str, tuple[Any, ...], dict[str, Any], InvocationContext | None],
    Awaitable[Any],
]
"""Runs the tool of a key and a name, with these arguments and context."""


class RemoteTool(Tool):
    """A tool the model sees as another one, which runs in a sandbox."""


def remote_tool(tool: Tool, key: str, call: CallTool) -> Tool:
    """A tool the model sees as `tool`, which runs with `call`."""
    name: str = tool.name or ""
    wants_context: bool = tool.wants_context

    async def run(*args: Any, **kwargs: Any) -> Any:
        ctx = kwargs.pop("ctx", None) if wants_context else None
        try:
            return await call(key, name, args, kwargs, ctx)
        except SandboxError as exc:
            raise SandboxUnavailableError(str(exc)) from exc

    # Not a copy of `tool`, whose class may run it its own way.
    remote = RemoteTool(
        name=name, description=tool.description, parameters=tool.parameters
    )
    remote._func = run
    remote._wants_ctx = wants_context
    return remote


@dataclass(frozen=True, eq=False)
class _Definition:
    """Tools sent to the worker together."""

    names: str
    shipment: Shipment


class ToolClient:
    """Runs tools in one process in the sandbox.

    The process starts at the first call and keeps running, so the tools keep
    what they hold in memory. If it dies, the calls it was running fail and the
    next one starts another, with the tools as they were sent.

    Args:
        backend: The started sandbox.
        install: Puts the runtime in the sandbox.
        copy_sources: Copies the files of `sources` that the sandbox lacks.
        sources: The files the tools import.
        models: Whether tools may call models from there.
    """

    def __init__(
        self,
        backend: SandboxBackend,
        install: Callable[[], Awaitable[None]],
        copy_sources: Callable[[], Awaitable[None]],
        sources: Sources,
        *,
        models: bool,
    ) -> None:
        self._backend: SandboxBackend = backend
        self._install: Callable[[], Awaitable[None]] = install
        self._copy_sources: Callable[[], Awaitable[None]] = copy_sources
        self._sources: Sources = sources
        self._models: bool = models
        self._definitions: dict[str, _Definition] = {}
        self._starting: asyncio.Task[_Worker] | None = None
        self._closed: bool = False

    def define(self, tools: Mapping[str, Tool], shipment: Shipment) -> None:
        """Have the tools of `shipment` found by their keys."""
        names = ", ".join(tool.name or key for key, tool in tools.items())
        self._definitions |= dict.fromkeys(tools, _Definition(names, shipment))

    async def call(
        self,
        key: str,
        name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: InvocationContext | None,
    ) -> Any:
        """Run a tool in the sandbox and return its result.

        Raises:
            ToolError: The tool failed, or its process stopped.
            SandboxError: The tool could not be run.
        """
        try:
            context = None if ctx is None else encode_context(ctx)
        except ValueError as exc:
            raise SandboxError(str(exc)) from exc
        if ctx is not None:
            self._sources.add_modules(dict([context_module(ctx)]))
        message = CallMessage(
            id=uuid.uuid4().hex,
            key=key,
            tool=name,
            args=list(args),
            kwargs=kwargs,
            ctx=context,
            paths=self._sources.paths,
            call=current_tool_call.get(),
        )
        worker = await self._worker()
        await worker.define(self._definitions[key], self._sources, self._copy_sources)
        try:
            return _result(await worker.ask(message))
        except WorkerStoppedError as exc:
            if self._closed or not await self._backend.alive():
                raise
            raise ToolError(
                f"{exc}\nAll tools that run in this process lost what they kept in "
                "memory; it starts again at the next call."
            ) from exc

    async def _worker(self) -> _Worker:
        """The running process, started if there is none."""
        if self._closed:
            raise SandboxError("The sandbox is closed")
        starting = self._starting
        if starting is None or (
            starting.done()
            and (
                starting.cancelled()
                or starting.exception() is not None
                or starting.result().stopped
            )
        ):
            starting = self._starting = asyncio.create_task(self._start(starting))
        # Shielded: the other calls wait for the same start.
        try:
            return await asyncio.shield(starting)
        except asyncio.CancelledError:
            if not self._closed:
                raise
            # `close` cancelled the start, not this call.
            raise SandboxError("The sandbox is closed") from None

    async def _start(self, previous: asyncio.Task[_Worker] | None) -> _Worker:
        if previous and not previous.cancelled() and previous.exception() is None:
            # Stops the programs that the dead process left.
            await previous.result().close()
        await self._install()
        worker = _Worker(Channel(self._backend))
        try:
            await worker.open(ServeRequest(models=self._models))
        except BaseException as exc:
            await worker.close()
            if isinstance(exc, SandboxError) or not isinstance(exc, Exception):
                raise
            raise SandboxError(f"Cannot start the tools in the sandbox: {exc}") from exc
        return worker

    async def close(self) -> None:
        """Stop the process and fail the calls still running."""
        self._closed = True
        if self._starting is None:
            return
        self._starting.cancel()
        [worker] = await asyncio.gather(self._starting, return_exceptions=True)
        if isinstance(worker, _Worker):
            await worker.close()


class _Worker:
    """One process in the sandbox, and the answers awaited from it."""

    def __init__(self, channel: Channel) -> None:
        self._channel: Channel = channel
        self._reading: asyncio.Task[None] | None = None
        self._waiting: dict[str, asyncio.Future[OutcomeMessage]] = {}
        self._defining: dict[_Definition, asyncio.Task[None]] = {}
        self._failure: SandboxError | None = None

    @property
    def stopped(self) -> bool:
        """Whether the process ended, and another can take its place."""
        return isinstance(self._failure, WorkerStoppedError)

    async def open(self, request: ServeRequest) -> None:
        await self._channel.open(request)
        self._reading = asyncio.create_task(self._read())

    async def define(
        self,
        definition: _Definition,
        sources: Sources,
        copy_sources: Callable[[], Awaitable[None]],
    ) -> None:
        """Have the process know the tools of `definition`, sent once.

        Raises:
            SandboxError: It cannot load them.
        """
        # Also waits for a copy that another call started.
        await copy_sources()
        sending = self._defining.get(definition)
        if sending is None or (
            sending.done() and (sending.cancelled() or sending.exception())
        ):
            sending = asyncio.create_task(self._define(definition, sources.paths))
            self._defining[definition] = sending
        await asyncio.shield(sending)

    async def _define(self, definition: _Definition, paths: list[str]) -> None:
        shipment = definition.shipment
        message = DefineMessage(
            id=uuid.uuid4().hex,
            tools=base64.b64encode(shipment.data).decode(),
            main=shipment.main,
            paths=paths,
        )
        outcome = await self.ask(message)
        if outcome.error is not None:
            raise SandboxError(
                f"Cannot load {definition.names} in the sandbox, which has only what "
                "they import from your code and the project's dependencies: name "
                "other files in `include` and packages in `requirements`. "
                f"{outcome.error}"
            )

    async def ask(self, message: CallMessage | DefineMessage) -> OutcomeMessage:
        """Send `message` and wait for its outcome.

        Raises:
            SandboxError: There will be none.
        """
        if self._failure is not None:
            raise self._failure
        outcome: asyncio.Future[OutcomeMessage] = (
            asyncio.get_running_loop().create_future()
        )
        # It may fail while `send` does, and is not awaited then.
        outcome.add_done_callback(lambda done: done.cancelled() or done.exception())
        self._waiting[message.id] = outcome
        try:
            await self._send(message)
            return await outcome
        except asyncio.CancelledError:
            if self._failure is None:
                with suppress(SandboxError):
                    await self._send(CancelMessage(id=message.id))
            raise
        finally:
            self._waiting.pop(message.id, None)

    async def close(self) -> None:
        self._fail(SandboxError("The sandbox is closed"))
        if self._reading is not None:
            self._reading.cancel()
            await asyncio.gather(self._reading, return_exceptions=True)
        await self._channel.close()

    async def _send(self, message: HostMessage) -> None:
        try:
            await self._channel.send(message)
        except SandboxError as exc:
            self._fail(exc)
            raise

    async def _read(self) -> None:
        try:
            async for message in self._channel.messages():
                waiting = self._waiting.get(message.id)
                if waiting is not None and not waiting.done():
                    waiting.set_result(message)
        except SandboxError as exc:
            self._fail(exc)
        except Exception as exc:
            self._fail(SandboxError(f"Lost the tools in the sandbox: {exc}"))

    def _fail(self, failure: SandboxError) -> None:
        if self._failure is None:
            self._failure = failure
        for waiting in self._waiting.values():
            if not waiting.done():
                waiting.set_exception(self._failure)


def _result(outcome: OutcomeMessage) -> Any:
    if outcome.unavailable:
        raise SandboxError(outcome.error)
    if outcome.error is not None:
        raise ToolError(outcome.error)
    if outcome.question is not None:
        return ClarificationNeededOutput(question=outcome.question)
    try:
        return json.loads(outcome.value or "")
    except ValueError as exc:
        raise SandboxError("Invalid result from the sandbox") from exc
