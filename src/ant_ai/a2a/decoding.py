"""How ant-ai events and messages are read back out of A2A: the client's answers and the server's history."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from a2a.helpers import get_message_text, get_text_parts
from a2a.types import (
    Message as A2AMessage,
    Role,
    Task,
    TaskArtifactUpdateEvent,
    TaskStatusUpdateEvent,
)
from pydantic import TypeAdapter, ValidationError

from ant_ai.a2a.protocol import EVENT_KEY, LEGACY_EVENT_KEY, metadata_value
from ant_ai.core.events import (
    AnyEvent,
    BaseEvent,
    CompletedEvent,
    ContentDeltaEvent,
    attach_reasoning,
    event_to_message,
)
from ant_ai.core.message import AnyMessage, Message

_any_event_adapter: TypeAdapter[AnyEvent] = TypeAdapter(AnyEvent)


def carries_event(metadata: Any) -> bool:
    """Whether A2A `metadata` holds an ant-ai event."""
    return metadata_value(metadata, EVENT_KEY, LEGACY_EVENT_KEY) is not None


class A2AToEvent:
    """Reads the ant-ai events back out of A2A messages, updates and tasks."""

    def translate(self, raw: Any) -> BaseEvent | None:
        """The event `raw` carries, or None when it carries none."""
        match raw:
            case Task():
                return _metadata_event(raw.metadata, raw.id, raw.context_id)
            case A2AMessage() if raw.role != Role.ROLE_AGENT:
                return None
            case A2AMessage() | TaskStatusUpdateEvent():
                return _metadata_event(raw.metadata, raw.task_id, raw.context_id)
            case TaskArtifactUpdateEvent():
                return _artifact_event(raw)
            case _:
                return None

    def task_events(
        self, task: Task, *, seen: set[str] | None = None
    ) -> list[BaseEvent]:
        """The events of a whole task, one per agent message, in order.

        A non-streaming call answers with the finished `Task` only: its agent's
        events (tool calls, results, the final answer, a question) are the
        messages in its history and its status, not its own metadata, which
        holds just the last status update (e.g. "Completed action ..."). The
        user's messages are skipped, and so are those whose ids are in `seen`
        (already received while streaming); the ids returned are added to it.

        Args:
            task: The task as the server returned it.
            seen: Message ids already translated, to skip.

        Returns:
            The events, oldest first.
        """
        events: list[BaseEvent] = []
        for msg in task_messages(task):
            if msg.role != Role.ROLE_AGENT:
                continue
            if seen is not None:
                if msg.message_id in seen:
                    continue
                seen.add(msg.message_id)
            event: BaseEvent | None = self.translate(msg)
            if event is None:
                continue
            event.task_id = event.task_id or task.id
            event.session_id = event.session_id or task.context_id
            events.append(event)
        return events

    def has_events(self, task: Task) -> bool:
        """Whether any of the task's messages carries ant-ai event metadata."""
        return any(self.translate(m) is not None for m in task_messages(task))

    @staticmethod
    def task_text(task: Task) -> str:
        """The text a task answered with, for a peer that sends no event metadata:
        its artifacts' text, else its last agent message's."""
        text = "".join(t for a in task.artifacts for t in get_text_parts(a.parts))
        if text:
            return text
        agent = [m for m in task_messages(task) if m.role == Role.ROLE_AGENT]
        return get_message_text(agent[-1]) if agent else ""

    def to_history_messages(self, raw: Iterable[A2AMessage]) -> list[AnyMessage]:
        """Convert A2A history messages to the appropriate internal message types.

        Uses embedded event metadata when available to reconstruct structured
        messages (ToolCallMessage, ToolCallResultMessage). Falls back to plain
        text when no metadata is present. Leaves out non-conversation events
        (UpdateEvent, etc.) that carry no LLM context; a ReasoningEvent becomes
        the reasoning of the reply it led to.
        """
        events = ((msg, self.translate(msg)) for msg in raw)
        return attach_reasoning(
            (event, self._history_message(msg, event)) for msg, event in events
        )

    @staticmethod
    def _history_message(raw: A2AMessage, event: BaseEvent | None) -> AnyMessage | None:
        if event is None:
            text = get_message_text(raw)
            if raw.role != Role.ROLE_AGENT:
                return Message(role="user", content=text)
            return Message(role="assistant", content=text) if text else None
        if isinstance(event, CompletedEvent) and event.answer is not None:
            # The server sends an answer here only when no final answer gave it.
            return Message(role="assistant", content=event.answer)
        return event_to_message(event)


def _artifact_event(raw: TaskArtifactUpdateEvent) -> BaseEvent | None:
    artifact = raw.artifact
    event: BaseEvent | None = _metadata_event(
        artifact.metadata, raw.task_id, raw.context_id
    )
    if event is not None:
        return event
    text = "".join(get_text_parts(artifact.parts))
    if not text:
        return None
    # No structured `event` metadata key, e.g. a spec-compliant peer that
    # isn't this codebase — best-effort reconstruction as a content delta.
    return ContentDeltaEvent(
        delta=text,
        stream_id=artifact.artifact_id,
        task_id=raw.task_id,
        session_id=raw.context_id,
    )


def _metadata_event(metadata: Any, task_id: str, session_id: str) -> BaseEvent | None:
    """The ant-ai event stored in A2A `metadata` under the extension's event key, if any."""
    event = metadata_value(metadata, EVENT_KEY, LEGACY_EVENT_KEY)
    if not event or not isinstance(event, dict):
        return None
    event["task_id"] = task_id
    event["session_id"] = session_id
    try:
        return _any_event_adapter.validate_python(event)
    except ValidationError:
        return None


def task_messages(task: Task) -> list[A2AMessage]:
    """A task's history followed by its status message, if it has one and the
    history does not hold it already."""
    messages: list[A2AMessage] = list(task.history)
    status: A2AMessage = task.status.message
    if task.status.HasField("message") and all(
        m.message_id != status.message_id for m in messages
    ):
        messages.append(status)
    return messages
