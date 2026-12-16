from __future__ import annotations

from typing import Any

from a2a.server.tasks import TaskUpdater
from a2a.types import Part, TaskState

from ant_ai.a2a.protocol import A2AMetadata
from ant_ai.core.events import (
    AnyEvent,
    BaseEvent,
    ClarificationNeededEvent,
    CompletedEvent,
    ContentDeltaEvent,
    FinalAnswerEvent,
    HandoffEvent,
    MaxStepsReachedEvent,
    ReasoningEvent,
    StartEvent,
    ToolCallingEvent,
    ToolResultEvent,
    UpdateEvent,
)

type AgentMessageEvent = (
    ToolCallingEvent | ToolResultEvent | FinalAnswerEvent | ReasoningEvent
)


class EventToA2A:
    """Applies ant-ai events to an A2A task through its `TaskUpdater`.

    Instantiated once per A2AExecutor and shared across every concurrent task
    it serves, so this class must stay stateless: `is_first`/`stream_id`
    uniqueness comes from the emitting `LLMStep` (a fresh id per generation),
    never from per-artifact bookkeeping kept here.
    """

    def __init__(self, *, stream_artifacts: bool = True) -> None:
        """
        Args:
            stream_artifacts: Whether to translate ContentDeltaEvent into A2A
                TaskArtifactUpdateEvent chunks via `add_artifact`. When False,
                deltas are dropped and only the terminal whole-event message
                is sent. The terminal message is always sent either way, so
                this is purely additive for peers that read artifacts.
        """
        self._stream_artifacts = stream_artifacts

    async def apply(self, event: BaseEvent, updater: TaskUpdater) -> None:
        """Propagate `event` to the task `updater` writes to.

        Raises:
            ValueError: If the event has no A2A counterpart.
        """
        match event:
            case StartEvent():
                await updater.start_work()
            case UpdateEvent():
                await updater.update_status(
                    state=TaskState.TASK_STATE_WORKING, metadata=_metadata(event)
                )
            case MaxStepsReachedEvent() | HandoffEvent():
                # A message, so a whole (non-streaming) task still carries it.
                await _status_message(event, updater, TaskState.TASK_STATE_WORKING)
            case (
                ToolCallingEvent()
                | ToolResultEvent()
                | FinalAnswerEvent()
                | (ReasoningEvent())
            ):
                await self._agent_message(event, updater)
            case ContentDeltaEvent():
                await self._content_delta(event, updater)
            case ClarificationNeededEvent():
                await _status_message(
                    event, updater, TaskState.TASK_STATE_INPUT_REQUIRED
                )
            case CompletedEvent() if event.answer is not None:
                # A message, so a whole task still carries an answer no
                # `FinalAnswerEvent` gave.
                await _status_message(
                    event, updater, TaskState.TASK_STATE_COMPLETED, event.answer
                )
            case CompletedEvent():
                await updater.update_status(
                    state=TaskState.TASK_STATE_COMPLETED, metadata=_metadata(event)
                )
            case _:
                raise ValueError(
                    f"No handler registered for event type: {type(event).__name__}"
                )

    async def _agent_message(
        self, event: AgentMessageEvent, updater: TaskUpdater
    ) -> None:
        await _status_message(event, updater, TaskState.TASK_STATE_WORKING)

        stream_id = getattr(event, "stream_id", None)
        if not self._stream_artifacts or not stream_id:
            return

        artifact_ids: list[str] = []
        if isinstance(event, ReasoningEvent):
            artifact_ids.append(f"{stream_id}:reasoning")
        else:
            if event.content:
                artifact_ids.append(f"{stream_id}:content")
            tool_calls = getattr(event, "tool_calls", None) or []
            artifact_ids += [f"{stream_id}:tool:{i}" for i in range(len(tool_calls))]

        for artifact_id in artifact_ids:
            await updater.add_artifact(
                parts=[], artifact_id=artifact_id, append=True, last_chunk=True
            )

    async def _content_delta(
        self, event: ContentDeltaEvent, updater: TaskUpdater
    ) -> None:
        if not self._stream_artifacts:
            return
        artifact_id = (
            f"{event.stream_id}:tool:{event.tool_call_index}"
            if event.tool_call_index is not None
            else f"{event.stream_id}:{event.target_kind}"
        )
        await updater.add_artifact(
            parts=[Part(text=event.delta)],
            artifact_id=artifact_id,
            append=not event.is_first,
            metadata=_metadata(event),
        )


async def _status_message(
    event: AgentMessageEvent
    | ClarificationNeededEvent
    | MaxStepsReachedEvent
    | HandoffEvent
    | CompletedEvent,
    updater: TaskUpdater,
    state: TaskState,
    text: str | None = None,
) -> None:
    """A status update carrying `event` as an agent message (`text`, the
    event's content by default), in both the message's and the update's metadata."""
    metadata: dict[str, Any] = _metadata(event)
    msg = updater.new_agent_message(
        parts=[Part(text=event.content if text is None else text)]
    )
    msg.metadata.update(metadata)
    await updater.update_status(state=state, message=msg, metadata=metadata)


def _metadata(event: AnyEvent) -> dict[str, Any]:
    return A2AMetadata(event=event).model_dump()
