from __future__ import annotations

from contextlib import aclosing
from unittest.mock import AsyncMock, patch

import pytest
from a2a.client.errors import A2AClientError
from a2a.types import (
    Artifact,
    CancelTaskRequest,
    Message,
    Part,
    Role,
    StreamResponse,
    Task,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from httpx import Timeout

from ant_ai.a2a.client import A2AClient, AgentClientError, AgentTaskFailedError
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.client.connection import A2AConnection
from ant_ai.a2a.client.tool import A2AAgentTool
from ant_ai.a2a.protocol import A2AMetadata
from ant_ai.core.events import (
    ClarificationNeededEvent,
    FinalAnswerEvent,
    ToolResultEvent,
    UpdateEvent,
)


def _client() -> A2AClient:
    return A2AClient(config=A2AConfig(endpoint="http://127.0.0.1:1/"))


async def test_cancel_task_sends_request_and_returns_task():
    canceled = Task(
        id="task-1",
        context_id="ctx-1",
        status=TaskStatus(state=TaskState.TASK_STATE_CANCELED),
    )
    sdk_client = AsyncMock()
    sdk_client.cancel_task.return_value = canceled

    with patch.object(A2AConnection, "open", return_value=sdk_client):
        result = await _client().cancel_task("task-1")

    assert result is canceled
    (request,), _ = sdk_client.cancel_task.call_args
    assert isinstance(request, CancelTaskRequest)
    assert request.id == "task-1"


async def test_cancel_task_wraps_transport_errors():
    """Same error contract as `send_message`: transport failures become
    `AgentClientError`."""
    sdk_client = AsyncMock()
    sdk_client.cancel_task.side_effect = A2AClientError(
        "Network communication error: boom"
    )

    with (
        patch.object(A2AConnection, "open", return_value=sdk_client),
        pytest.raises(AgentClientError, match="boom"),
    ):
        await _client().cancel_task("task-1")


# -- send_message: what a whole task answers with ------------------------------------


def _agent_message(message_id: str, event) -> Message:
    msg = Message(
        role=Role.ROLE_AGENT, message_id=message_id, parts=[Part(text=event.content)]
    )
    msg.metadata.update(A2AMetadata(event=event).model_dump())
    return msg


def _finished_task() -> Task:
    """A task as a non-streaming call returns it: the answer is in its history, its
    metadata is only the last status update."""
    task = Task(
        id="task-1",
        context_id="ctx-1",
        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED),
    )
    task.history.append(
        Message(role=Role.ROLE_USER, message_id="u", parts=[Part(text="100 EUR?")])
    )
    task.history.append(
        _agent_message("m1", ToolResultEvent(content="100 EUR = 94 CHF"))
    )
    task.history.append(_agent_message("m2", FinalAnswerEvent(content="It is 94 CHF.")))
    task.metadata.update(
        A2AMetadata(event=UpdateEvent(content="Completed action 'answer'")).model_dump()
    )
    return task


async def _events(*chunks: StreamResponse) -> list:
    async def stream(_request):
        for chunk in chunks:
            yield chunk

    sdk_client = AsyncMock()
    sdk_client.send_message = stream
    with patch.object(A2AConnection, "open", return_value=sdk_client):
        return [ev async for ev in _client().send_message("100 EUR?")]


async def test_a_finished_task_answers_with_its_agent_messages():
    events = await _events(StreamResponse(task=_finished_task()))
    assert [type(e) for e in events] == [ToolResultEvent, FinalAnswerEvent]
    assert events[-1].content == "It is 94 CHF."
    assert (events[-1].task_id, events[-1].session_id) == ("task-1", "ctx-1")


async def test_a_task_after_streamed_messages_does_not_repeat_them():
    streamed = TaskStatusUpdateEvent(
        task_id="task-1",
        context_id="ctx-1",
        status=TaskStatus(
            state=TaskState.TASK_STATE_WORKING,
            message=_agent_message("m2", FinalAnswerEvent(content="It is 94 CHF.")),
        ),
    )
    streamed.metadata.update(
        A2AMetadata(event=FinalAnswerEvent(content="It is 94 CHF.")).model_dump()
    )
    events = await _events(
        StreamResponse(status_update=streamed), StreamResponse(task=_finished_task())
    )
    assert [type(e) for e in events] == [FinalAnswerEvent, ToolResultEvent]


async def test_a_peer_without_event_metadata_still_gives_its_answer():
    task = Task(
        id="task-1",
        context_id="ctx-1",
        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED),
    )
    task.history.append(
        Message(role=Role.ROLE_AGENT, message_id="a", parts=[Part(text="94 CHF")])
    )
    (event,) = await _events(StreamResponse(task=task))
    assert isinstance(event, FinalAnswerEvent) and event.content == "94 CHF"


async def test_an_ant_ai_task_without_an_answer_gets_no_made_up_one():
    task = Task(
        id="task-1",
        context_id="ctx-1",
        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED),
    )
    task.history.append(
        _agent_message("m1", ToolResultEvent(content="100 EUR = 94 CHF"))
    )
    events = await _events(StreamResponse(task=task))
    assert [type(e) for e in events] == [ToolResultEvent]


def _status(state, message: Message | None = None) -> StreamResponse:
    return StreamResponse(
        status_update=TaskStatusUpdateEvent(
            task_id="task-1",
            context_id="ctx-1",
            status=TaskStatus(state=state, message=message),
        )
    )


def _plain_artifact(text: str, *, append: bool) -> StreamResponse:
    return StreamResponse(
        artifact_update=TaskArtifactUpdateEvent(
            task_id="task-1",
            context_id="ctx-1",
            artifact=Artifact(artifact_id="a1", parts=[Part(text=text)]),
            append=append,
        )
    )


def _plain_message(text: str) -> Message:
    return Message(role=Role.ROLE_AGENT, message_id="p", parts=[Part(text=text)])


@pytest.mark.parametrize(
    "chunks",
    [
        [
            _status(TaskState.TASK_STATE_WORKING),
            _plain_artifact("94 ", append=False),
            _plain_artifact("CHF", append=True),
            _status(TaskState.TASK_STATE_COMPLETED),
        ],
        [
            _status(TaskState.TASK_STATE_WORKING),
            _status(TaskState.TASK_STATE_COMPLETED, _plain_message("94 CHF")),
        ],
        [StreamResponse(message=_plain_message("94 CHF"))],
    ],
    ids=["artifacts", "status-message", "message"],
)
async def test_a_streaming_peer_without_event_metadata_still_gives_its_answer(chunks):
    events = await _events(*chunks)
    answers = [e for e in events if isinstance(e, FinalAnswerEvent)]
    assert [a.content for a in answers] == ["94 CHF"]


async def test_a_plain_peers_progress_is_not_its_answer():
    events = await _events(
        _status(TaskState.TASK_STATE_WORKING, _plain_message("Searching flights...")),
        _status(TaskState.TASK_STATE_COMPLETED),
    )
    assert not [e for e in events if isinstance(e, FinalAnswerEvent)]


def _plain_task(state, text: str) -> StreamResponse:
    return StreamResponse(
        task=Task(
            id="task-1",
            context_id="ctx-1",
            status=TaskStatus(state=state, message=_plain_message(text)),
        )
    )


@pytest.mark.parametrize(
    "chunk",
    [
        _status(TaskState.TASK_STATE_INPUT_REQUIRED, _plain_message("Which city?")),
        _plain_task(TaskState.TASK_STATE_INPUT_REQUIRED, "Which city?"),
    ],
    ids=["streaming", "whole-task"],
)
async def test_a_plain_peers_question_is_a_clarification(chunk):
    (event,) = await _events(chunk)
    assert isinstance(event, ClarificationNeededEvent)
    assert (event.content, event.task_id) == ("Which city?", "task-1")


@pytest.mark.parametrize(
    "chunk",
    [
        _status(TaskState.TASK_STATE_FAILED, _plain_message("No such city")),
        _plain_task(TaskState.TASK_STATE_REJECTED, "No such city"),
    ],
    ids=["streaming-failed", "whole-task-rejected"],
)
async def test_a_failed_task_raises_with_its_reason(chunk):
    with pytest.raises(AgentTaskFailedError, match=r"\w+: No such city$"):
        await _events(chunk)


async def test_an_ant_ai_stream_without_an_answer_gets_no_made_up_one():
    working = TaskStatusUpdateEvent(
        task_id="task-1",
        context_id="ctx-1",
        status=TaskStatus(
            state=TaskState.TASK_STATE_WORKING,
            message=_agent_message("m1", ToolResultEvent(content="100 EUR = 94 CHF")),
        ),
    )
    working.metadata.update(working.status.message.metadata)
    events = await _events(
        StreamResponse(status_update=working), _status(TaskState.TASK_STATE_COMPLETED)
    )
    assert [type(e) for e in events] == [ToolResultEvent]


async def test_a_status_after_an_ant_ai_task_is_not_its_answer():
    task = Task(
        id="task-1",
        context_id="ctx-1",
        status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
    )
    task.history.append(
        _agent_message("m1", ToolResultEvent(content="100 EUR = 94 CHF"))
    )
    events = await _events(
        StreamResponse(task=task),
        _status(TaskState.TASK_STATE_COMPLETED, _plain_message("Done.")),
    )
    assert [type(e) for e in events] == [ToolResultEvent]


async def test_stopping_early_closes_the_request():
    closed: list[bool] = []

    async def stream(_request):
        try:
            yield StreamResponse(message=_plain_message("94 CHF"))
            yield StreamResponse(message=_plain_message("more"))
        finally:
            closed.append(True)

    sdk_client = AsyncMock()
    sdk_client.send_message = stream
    with patch.object(A2AConnection, "open", return_value=sdk_client):
        async with aclosing(_client().send_message("100 EUR?")) as events:
            async for _ in events:
                break
    assert closed == [True]


# -- configuration and connection failures -------------------------------------


@pytest.mark.parametrize(
    ("timeout", "expected"),
    [
        (5, Timeout(5.0)),
        (2.5, Timeout(2.5)),
        ((1, 2, 3, 4), Timeout((1, 2, 3, 4))),
        (
            {"connect": 1, "read": None, "write": 2, "pool": 3},
            Timeout(1, read=None, write=2, pool=3),
        ),
        (Timeout(7), Timeout(7)),
    ],
    ids=["int", "float", "tuple", "dict", "timeout"],
)
def test_config_accepts_every_timeout_form(timeout, expected):
    assert A2AConfig(endpoint="http://x/", timeout=timeout).timeout == expected


def test_config_refuses_an_unknown_timeout():
    with pytest.raises(TypeError, match="Invalid timeout value: 'soon'"):
        A2AConfig(endpoint="http://x/", timeout="soon")


@pytest.mark.parametrize(
    "connect",
    [
        lambda config: A2AClient(config=config).get_agent_card(),
        lambda config: A2AAgentTool.connect(config),
    ],
    ids=["client", "agent-tool"],
)
async def test_an_unreachable_agent_is_reported_as_a_client_error(connect):
    config = A2AConfig(endpoint="http://127.0.0.1:1/", timeout=2)
    with pytest.raises(AgentClientError, match="Failed to resolve AgentCard"):
        await connect(config)
