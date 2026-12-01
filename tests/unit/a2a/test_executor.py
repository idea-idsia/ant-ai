from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from a2a.auth.user import User
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueueLegacy
from a2a.types import (
    InternalError,
    InvalidParamsError,
    Message as A2AMessage,
    Part,
    Role,
    TaskState,
    TaskStatusUpdateEvent,
)

from ant_ai.a2a.server.executor import A2AExecutor
from ant_ai.core.types import InvocationContext
from ant_ai.llm import ContextWindowExceededError


def _request(metadata: dict | None = None, *, message: bool = True) -> MagicMock:
    context = MagicMock()
    context.message = (
        A2AMessage(message_id="m-1", role=Role.ROLE_USER, parts=[Part(text="hi")])
        if message
        else None
    )
    context.current_task = None
    context.metadata = metadata or {}
    context.call_context = ServerCallContext()
    context.related_tasks = []
    context.get_user_input.return_value = "hi"
    return context


def _executor(stream, **kwargs) -> A2AExecutor:
    workflow = MagicMock()
    workflow.stream = stream
    return A2AExecutor(agent=MagicMock(), workflow=workflow, **kwargs)


def _failing(exc: BaseException) -> A2AExecutor:
    async def stream(*, agent, ctx, state):
        raise exc
        yield

    return _executor(stream)


class TaggedContext(InvocationContext):
    tags: list[str] | None = None
    tenant: str = ""


@pytest.mark.parametrize(
    ("context_class", "metadata", "fields"),
    [
        (
            InvocationContext,
            {"user_id": "u-42", "llm_settings": {"temperature": 0}, "traceparent": "x"},
            {"user_id": "u-42", "llm_settings": {"temperature": 0}},
        ),
        (
            TaggedContext,
            {"user_id": "u-42", "tags": ["team:a"], "tenant": "acme"},
            {"user_id": "u-42", "tags": ["team:a"], "tenant": "acme"},
        ),
    ],
    ids=["default-context", "custom-context-class"],
)
async def test_the_run_context_is_built_from_request_metadata(
    context_class, metadata, fields
):
    seen: list[InvocationContext] = []

    async def stream(*, agent, ctx, state):
        seen.append(ctx)
        return
        yield

    executor = _executor(stream, context_class=context_class)
    await executor.execute(_request(metadata), EventQueueLegacy())

    (ctx,) = seen
    assert type(ctx) is context_class
    assert ctx.session_id
    assert {k: getattr(ctx, k) for k in fields} == fields


class _AgentA(User):
    is_authenticated = True
    user_name = "agent-a"


async def test_an_authenticated_caller_keeps_the_user_id_it_forwards():
    """Auth decides who may call; `user_id` is whose behalf the caller acts on,
    e.g. a colony agent forwarding its end user."""
    seen: list[InvocationContext] = []

    async def stream(*, agent, ctx, state):
        seen.append(ctx)
        return
        yield

    request = _request({"user_id": "alice"})
    request.call_context = ServerCallContext(user=_AgentA())
    await _executor(stream).execute(request, EventQueueLegacy())

    assert [ctx.user_id for ctx in seen] == ["alice"]


async def test_execute_without_a_message_is_refused():
    with pytest.raises(Exception, match="No message provided"):
        await _failing(RuntimeError()).execute(
            _request(message=False), EventQueueLegacy()
        )


async def test_cancel_publishes_the_canceled_status():
    queue = EventQueueLegacy()
    context = MagicMock()
    context.current_task.id = "task-1"
    context.current_task.context_id = "ctx-1"

    await _failing(RuntimeError()).cancel(context, queue)

    raw = await queue.dequeue_event()
    assert isinstance(raw, TaskStatusUpdateEvent)
    assert raw.status.state == TaskState.TASK_STATE_CANCELED


async def test_cancel_without_a_task_is_refused():
    context = MagicMock()
    context.current_task = None
    with pytest.raises(Exception, match="No task to cancel"):
        await _failing(RuntimeError()).cancel(context, EventQueueLegacy())


async def test_a_cancelled_run_is_not_reported_as_a_crash():
    with pytest.raises(asyncio.CancelledError):
        await _failing(asyncio.CancelledError()).execute(_request(), EventQueueLegacy())


@pytest.mark.parametrize(
    ("raised", "expected", "message"),
    [
        (
            InternalError("This conversation is too long."),
            InternalError,
            "This conversation is too long.",
        ),
        (InvalidParamsError("bad tenant"), InvalidParamsError, "bad tenant"),
        (RuntimeError("secret path /etc/x"), InternalError, "Internal error"),
    ],
    ids=["a2a-error-unchanged", "invalid-params-unchanged", "other-hidden"],
)
async def test_what_the_caller_hears_when_a_run_fails(raised, expected, message):
    with pytest.raises(expected) as info:
        await _failing(raised).execute(_request(), EventQueueLegacy())
    assert info.value.message == message


async def test_context_window_overflow_reaches_the_caller_with_its_message():
    with pytest.raises(InternalError) as info:
        await _failing(ContextWindowExceededError("m")).execute(
            _request(), EventQueueLegacy()
        )
    assert "context window" in info.value.message
    assert isinstance(info.value.__cause__, ContextWindowExceededError)
