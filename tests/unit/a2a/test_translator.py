from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from a2a.types import Artifact, Part, TaskArtifactUpdateEvent

from ant_ai.a2a.server.translator import A2AToHVEvent, HVEventToA2A
from ant_ai.core.events import (
    ContentDeltaEvent,
    FinalAnswerEvent,
    ReasoningEvent,
    ToolCallingEvent,
)
from ant_ai.core.message import ToolCall, ToolFunction


def _artifact_event(
    *,
    artifact_id: str = "art-1",
    text: str = "hello",
    event_metadata: dict | None = None,
    append: bool = True,
    last_chunk: bool = False,
) -> TaskArtifactUpdateEvent:
    artifact = Artifact(
        artifact_id=artifact_id, parts=[Part(text=text)] if text else []
    )
    if event_metadata is not None:
        artifact.metadata.update({"event": event_metadata})
    return TaskArtifactUpdateEvent(
        task_id="task-1",
        context_id="ctx-1",
        artifact=artifact,
        append=append,
        last_chunk=last_chunk,
    )


def test_artifact_with_event_metadata_reconstructs_any_event():
    raw = _artifact_event(
        event_metadata={"kind": "final_answer", "content": "hi there"},
    )
    event = A2AToHVEvent().translate(raw)
    assert isinstance(event, FinalAnswerEvent)
    assert event.content == "hi there"
    assert event.task_id == "task-1"
    assert event.session_id == "ctx-1"


def test_artifact_without_metadata_reconstructs_content_delta():
    raw = _artifact_event(artifact_id="stream-42", text="tok")
    event = A2AToHVEvent().translate(raw)
    assert isinstance(event, ContentDeltaEvent)
    assert event.delta == "tok"
    assert event.stream_id == "stream-42"
    assert event.task_id == "task-1"
    assert event.session_id == "ctx-1"


def test_empty_artifact_returns_none():
    raw = _artifact_event(text="")
    event = A2AToHVEvent().translate(raw)
    assert event is None


def _mock_updater() -> AsyncMock:
    updater = AsyncMock()
    updater.new_agent_message = lambda parts: AsyncMock(metadata={}, parts=parts)
    return updater


def _tool_calls(n: int) -> tuple[ToolCall, ...]:
    return tuple(
        ToolCall(id=f"tc-{i}", function=ToolFunction(name="echo", arguments="{}"))
        for i in range(n)
    )


def _artifacts(updater) -> list[tuple]:
    return [
        (c.kwargs["artifact_id"], c.kwargs["append"], c.kwargs.get("last_chunk"))
        for c in updater.add_artifact.call_args_list
    ]


@pytest.mark.parametrize(
    ("events", "artifacts"),
    [
        (
            [
                ContentDeltaEvent(delta="Hel", stream_id="s1", is_first=True),
                ContentDeltaEvent(delta="lo", stream_id="s1"),
            ],
            [("s1:content", False, None), ("s1:content", True, None)],
        ),
        (
            [
                ContentDeltaEvent(
                    target_kind="tool_calling",
                    delta="{}",
                    stream_id="s1",
                    is_first=True,
                    tool_call_index=0,
                )
            ],
            [("s1:tool:0", False, None)],
        ),
        (
            [
                ContentDeltaEvent(
                    target_kind="reasoning", delta="hm", stream_id="s1", is_first=True
                )
            ],
            [("s1:reasoning", False, None)],
        ),
    ],
    ids=["content", "tool-call", "reasoning"],
)
async def test_deltas_stream_into_one_artifact_per_target(events, artifacts):
    updater = _mock_updater()
    translator = HVEventToA2A(stream_artifacts=True)

    for event in events:
        await translator.apply(event, updater)

    assert _artifacts(updater) == artifacts


async def test_deltas_are_dropped_when_artifact_streaming_is_off():
    updater = _mock_updater()

    await HVEventToA2A(stream_artifacts=False).apply(
        ContentDeltaEvent(delta="tok", stream_id="s1", is_first=True), updater
    )

    updater.add_artifact.assert_not_called()


@pytest.mark.parametrize(
    ("event", "closed"),
    [
        (FinalAnswerEvent(content="done", stream_id="s1"), ["s1:content"]),
        (ReasoningEvent(content="hm", stream_id="s1"), ["s1:reasoning"]),
        (
            ToolCallingEvent(
                content="Let me check.", stream_id="s1", tool_calls=_tool_calls(2)
            ),
            ["s1:content", "s1:tool:0", "s1:tool:1"],
        ),
        (
            ToolCallingEvent(content="", stream_id="s1", tool_calls=_tool_calls(1)),
            ["s1:tool:0"],
        ),
        (FinalAnswerEvent(content="done"), []),
    ],
    ids=[
        "final-answer",
        "reasoning",
        "narrated-tool-calls",
        "silent-tool-call",
        "not-streamed",
    ],
)
async def test_a_whole_message_closes_the_artifacts_its_deltas_opened(event, closed):
    updater = _mock_updater()

    await HVEventToA2A(stream_artifacts=True).apply(event, updater)

    assert _artifacts(updater) == [(a, True, True) for a in closed]
    updater.update_status.assert_called_once()


async def test_clarification_survives_a2a_round_trip():
    """A ClarificationNeededEvent goes out as an input-required status update
    carrying the event in its metadata, and translates back on the far side
    with its text intact."""
    from a2a.server.events import EventQueueLegacy
    from a2a.server.tasks import TaskUpdater
    from a2a.types import TaskState, TaskStatusUpdateEvent

    from ant_ai.core.events import ClarificationNeededEvent

    queue = EventQueueLegacy()
    updater = TaskUpdater(queue, "task-1", "ctx-1")
    event = ClarificationNeededEvent(
        content="Which folder?", metadata={"tool_call_id": "c-1", "name": "fs"}
    )

    await HVEventToA2A(stream_artifacts=False).apply(event=event, updater=updater)

    raw = await queue.dequeue_event()
    assert isinstance(raw, TaskStatusUpdateEvent)
    assert raw.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    assert raw.status.message.parts[0].text == "Which folder?"

    back = A2AToHVEvent().translate(raw)
    assert isinstance(back, ClarificationNeededEvent)
    assert back.content == "Which folder?"
    assert back.metadata == {"tool_call_id": "c-1", "name": "fs"}
    assert back.task_id == "task-1"
    assert back.session_id == "ctx-1"
