"""Runs tools inside the sandbox, for an agent loop on the host."""

from __future__ import annotations

import asyncio
import base64
import importlib
import inspect
import json
import os
import sys
import traceback
from contextlib import suppress
from importlib.machinery import PathFinder
from importlib.util import LazyLoader
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.llm.protocol import ChatLLM
from ant_ai.sandbox._mailbox import MAX_LINE
from ant_ai.sandbox.context import decode_context
from ant_ai.sandbox.layout import IMPORT_PATHS_ENV
from ant_ai.sandbox.messages import (
    INBOX,
    OUTBOX,
    REQUEST,
    CallMessage,
    DefineMessage,
    OutcomeMessage,
    ServeRequest,
    host_message,
)
from ant_ai.sandbox.shipping import unship
from ant_ai.tools.tool import ToolUnavailableError, current_tool_call

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from importlib.machinery import ModuleSpec
    from io import FileIO
    from pathlib import Path
    from types import ModuleType

    from ant_ai.sandbox.messages import HostMessage
    from ant_ai.tools.tool import Tool

_PAUSE = 0.005


class _LazySDKs:
    """Has the SDKs of models load when first used, not when imported.

    The module of an agent imports the one of its model, which only the host uses.
    """

    @staticmethod
    def find_spec(
        name: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if name not in ("litellm", "openai"):
            return None
        spec = PathFinder.find_spec(name, path, target)
        if spec and spec.loader:
            spec.loader = LazyLoader(spec.loader)
        return spec


class ToolServer:
    """The tools that the host has sent.

    Args:
        project: Directory of the files they import.
        models: Whether they may call models.
    """

    def __init__(self, project: Path, *, models: bool) -> None:
        self._project: Path = project
        self._models: bool = models
        self._tools: dict[str, dict[str, Tool]] = {}
        sys.meta_path.insert(0, _LazySDKs)
        if not models:
            refuse_calls(ChatLLM)

    def define(self, message: DefineMessage) -> None:
        """Load tools, with the files they import now in the project."""
        self._import_from(message.paths)
        # The files may be newer than the last look in their directory.
        importlib.invalidate_caches()
        data = base64.b64decode(message.tools)
        # Their modules may create models, though not call them. One created by a
        # tool would often fail for want of a key, before any call.
        if not self._models:
            _patch(ChatLLM, __new__=lambda cls, *_, **__: object.__new__(cls))
        try:
            tools = unship(data, message.main)
        finally:
            if not self._models:
                _patch(ChatLLM, __new__=_refuse_model)
        for key, tool in tools.items():
            methods = tool._expand_namespace() if tool.is_namespace else [tool]
            self._tools[key] = {method.name or "": method for method in methods}

    def _import_from(self, paths: list[str]) -> None:
        directories = [str(self._project / path) for path in paths]
        new = [path for path in directories if path not in sys.path]
        if not new:
            return
        sys.path[:0] = new
        # For the Python processes that tools start.
        known = filter(None, os.environ.get(IMPORT_PATHS_ENV, "").split(":"))
        os.environ[IMPORT_PATHS_ENV] = ":".join([*new, *known])

    async def call(self, message: CallMessage) -> Any:
        tool = self._tools[message.key][message.tool]
        current_tool_call.set(message.call)
        kwargs = dict(message.kwargs)
        if tool.wants_context:
            self._import_from(message.paths)
            kwargs["ctx"] = decode_context(message.ctx) if message.ctx else None
        return await tool.ainvoke(*message.args, **kwargs)


def refuse_calls(cls: type) -> None:
    """Make model calls on `cls`, and on any subclass whenever defined, end the run."""
    own = inspect.getattr_static(cls, "__getattribute__")

    def get(self: Any, name: str) -> Any:
        if name in ("invoke", "ainvoke", "stream"):
            return _refuse_model
        return own(self, name)

    _patch(cls, __getattribute__=get)


def _patch(cls: type, **methods: Callable[..., Any]) -> None:
    # Not assignments, which type checkers hold to the replaced signatures.
    for name, method in methods.items():
        setattr(cls, name, method)


def _refuse_model(*_: Any, **__: Any) -> Any:
    raise ToolUnavailableError(
        "This tool uses a model, which the sandbox cannot reach: name the tool in "
        "`host_tools`, or give the sandbox network access"
    )


def _encode(result: Any) -> str:
    """The result as JSON; the model reads the same text as from the result itself."""
    if isinstance(result, BaseModel):
        result = result.model_dump_json()
    elif not isinstance(result, (dict, list, str, int, float, type(None))):
        result = str(result)
    return json.dumps(result)


async def _call(server: ToolServer, message: CallMessage) -> OutcomeMessage:
    try:
        result = await server.call(message)
        if isinstance(result, ClarificationNeededOutput):
            return OutcomeMessage(id=message.id, question=result.question)
        return OutcomeMessage(id=message.id, value=_encode(result))
    except BaseException as exc:
        task = asyncio.current_task()
        if isinstance(exc, asyncio.CancelledError) and task and task.cancelling():
            raise
        return OutcomeMessage(
            id=message.id,
            error=str(exc) or type(exc).__name__,
            unavailable=isinstance(exc, ToolUnavailableError),
        )


def _define(server: ToolServer, message: DefineMessage) -> OutcomeMessage:
    try:
        server.define(message)
    except (Exception, SystemExit) as exc:
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        return OutcomeMessage(id=message.id, error=error)
    return OutcomeMessage(id=message.id)


def _line(message: OutcomeMessage) -> bytes:
    return message.model_dump_json().encode() + b"\n"


def _outcome_line(outcome: OutcomeMessage) -> bytes:
    try:
        line = _line(outcome)
    except ValueError:
        return _line(OutcomeMessage(id=outcome.id, error="The result is not text"))
    if len(line) > MAX_LINE:
        return _line(OutcomeMessage(id=outcome.id, error="The result is too long"))
    return line


def _write(outbox: FileIO, line: bytes) -> None:
    """Write all of `line`, or end the process: the host would wait for it forever."""
    try:
        while line:
            line = line[outbox.write(line) :]
    except OSError:
        with suppress(OSError):
            traceback.print_exc()
        # Not `sys.exit`, which waits for the tools still running in threads.
        os._exit(1)


async def _messages(inbox: Path) -> AsyncIterator[HostMessage]:
    while not inbox.exists():
        await asyncio.sleep(_PAUSE)
    partial = b""
    # Kept open: a read past the end returns what was appended since.
    with inbox.open("rb") as file:
        while True:
            data = file.read()
            if not data:
                await asyncio.sleep(_PAUSE)
                continue
            *lines, partial = (partial + data).split(b"\n")
            for line in lines:
                yield host_message.validate_json(line)


async def _serve(request: ServeRequest, run_dir: Path, project: Path) -> None:
    server = ToolServer(project, models=request.models)
    calls: dict[str, asyncio.Task[None]] = {}
    with (run_dir / OUTBOX).open("ab", buffering=0) as outbox:

        async def answer(message: CallMessage) -> None:
            try:
                _write(outbox, _outcome_line(await _call(server, message)))
            finally:
                del calls[message.id]

        async for message in _messages(run_dir / INBOX):
            if isinstance(message, DefineMessage):
                _write(outbox, _outcome_line(_define(server, message)))
            elif isinstance(message, CallMessage):
                calls[message.id] = asyncio.create_task(answer(message))
            elif message.id in calls:
                calls[message.id].cancel()


def main(run_dir: Path, project: Path) -> None:
    """Run the tool calls that the host sends, until it stops the process.

    It runs in the sandbox's workdir, as every command does: tools find their
    relative paths there.
    """
    request = ServeRequest.model_validate_json((run_dir / REQUEST).read_bytes())
    asyncio.run(_serve(request, run_dir, project))
