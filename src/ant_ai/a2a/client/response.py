from __future__ import annotations

from a2a.helpers import get_message_text, get_text_parts
from a2a.types import Message, Role, StreamResponse, TaskState
from a2a.types.a2a_pb2 import (
    Task,
    TaskArtifactUpdateEvent,
    TaskStatus,
    TaskStatusUpdateEvent,
)

from ant_ai.a2a.client.connection import AgentTaskFailedError
from ant_ai.a2a.protocol import A2AToEvent, carries_event
from ant_ai.core.events import BaseEvent, ClarificationNeededEvent, FinalAnswerEvent

type _Update = Message | TaskStatusUpdateEvent | TaskArtifactUpdateEvent

_FAILED: frozenset[TaskState] = frozenset(
    {TaskState.TASK_STATE_FAILED, TaskState.TASK_STATE_REJECTED}
)


class ResponseReader:
    """Turns the responses to one sent message into events, each agent message once.

    Raises `AgentTaskFailedError` when the task ends failed or rejected.
    """

    def __init__(self) -> None:
        self._translator: A2AToEvent = A2AToEvent()
        # Agent messages already received, by id: a task sent later in a
        # stream repeats them in its history.
        self._seen: set[str] = set()
        self._answered: bool = False
        # Whether the peer sends ant-ai event metadata; until it does, its
        # artifacts' text, by id, may be its answer.
        self._extended: bool = False
        self._artifacts: dict[str, str] = {}

    def read(self, chunk: StreamResponse) -> list[BaseEvent]:
        """The events a response carries that were not received before."""
        if chunk.HasField("task"):
            # A whole task (all a non-streaming call gets): its events are
            # its agent messages, not its metadata (the last status update).
            events: list[BaseEvent] = self._task_events(chunk.task)
        else:
            events = self._update_events(chunk)
        self._answered = self._answered or any(
            isinstance(ev, FinalAnswerEvent) for ev in events
        )
        return events

    def _update_events(self, chunk: StreamResponse) -> list[BaseEvent]:
        raw: _Update | None = self._update(chunk)
        if raw is None:
            return []
        if isinstance(raw, TaskStatusUpdateEvent):
            _raise_if_failed(raw.status)
        ev: BaseEvent | None = self._translator.translate(raw)
        events: list[BaseEvent] = [ev] if ev is not None else []
        if not self._extended:
            # A plain artifact still translates, to a best-effort delta.
            self._extended = ev is not None and (
                not isinstance(raw, TaskArtifactUpdateEvent)
                or carries_event(raw.artifact.metadata)
            )
        return events if self._extended else events + self._plain_events(raw)

    def _update(self, chunk: StreamResponse) -> _Update | None:
        if chunk.HasField("status_update"):
            status: TaskStatusUpdateEvent = chunk.status_update
            if status.status.HasField("message"):
                self._seen.add(status.status.message.message_id)
            return status
        if chunk.HasField("message"):
            self._seen.add(chunk.message.message_id)
            return chunk.message
        if chunk.HasField("artifact_update"):
            return chunk.artifact_update
        return None

    def _plain_events(self, raw: _Update) -> list[BaseEvent]:
        """The events of a peer that sends no ant-ai event metadata: its answer
        (its artifacts' text, else its final message's) once its task completes,
        or its question when it waits on input."""
        match raw:
            case TaskArtifactUpdateEvent():
                text = "".join(get_text_parts(raw.artifact.parts))
                prior = self._artifacts.get(raw.artifact.artifact_id, "")
                self._artifacts[raw.artifact.artifact_id] = (
                    prior + text if raw.append else text
                )
                return []
            case Message() if raw.role == Role.ROLE_AGENT:
                # A message alone is the peer's whole reply.
                return self._answer(get_message_text(raw), raw.task_id, raw.context_id)
            case TaskStatusUpdateEvent():
                text: str = _status_text(raw.status)
                match raw.status.state:
                    case TaskState.TASK_STATE_COMPLETED:
                        return self._answer(text, raw.task_id, raw.context_id)
                    case TaskState.TASK_STATE_INPUT_REQUIRED:
                        return [
                            ClarificationNeededEvent(
                                content=text,
                                task_id=raw.task_id,
                                session_id=raw.context_id,
                            )
                        ]
                return []
            case _:
                return []

    def _answer(self, reply: str, task_id: str, context_id: str) -> list[BaseEvent]:
        if self._answered:
            return []
        text: str = "".join(self._artifacts.values()) or reply
        if not text:
            return []
        return [FinalAnswerEvent(content=text, task_id=task_id, session_id=context_id)]

    def _task_events(self, task: Task) -> list[BaseEvent]:
        """A task's events not yet received, plus, for a peer that sends no ant-ai
        event metadata, its answer as a final answer or its question."""
        _raise_if_failed(task.status)
        events: list[BaseEvent] = self._translator.task_events(task, seen=self._seen)
        if self._translator.has_events(task):
            self._extended = True
            return events
        match task.status.state:
            case TaskState.TASK_STATE_COMPLETED if (
                not self._extended
                and not self._answered
                and not any(isinstance(e, FinalAnswerEvent) for e in events)
            ):
                text: str = self._translator.task_text(task)
                if text:
                    events.append(
                        FinalAnswerEvent(
                            content=text, task_id=task.id, session_id=task.context_id
                        )
                    )
            case TaskState.TASK_STATE_INPUT_REQUIRED:
                events.append(
                    ClarificationNeededEvent(
                        content=_status_text(task.status),
                        task_id=task.id,
                        session_id=task.context_id,
                    )
                )
        return events


def _status_text(status: TaskStatus) -> str:
    if not status.HasField("message") or status.message.role != Role.ROLE_AGENT:
        return ""
    return get_message_text(status.message)


def _raise_if_failed(status: TaskStatus) -> None:
    if status.state in _FAILED:
        reason: str = _status_text(status)
        state: str = TaskState.Name(status.state).removeprefix("TASK_STATE_").lower()
        raise AgentTaskFailedError(
            f"Agent task {state}" + (f": {reason}" if reason else "")
        )
