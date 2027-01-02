from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import Token

from a2a.server.tasks import TaskUpdater

from ant_ai.a2a.protocol import current_session_id
from ant_ai.a2a.server.compression import (
    CheckpointWriter,
    persist_context_usage,
)
from ant_ai.a2a.server.observability import observe_workflow
from ant_ai.core.events import (
    BaseEvent,
    ClarificationNeededEvent,
    CompletedEvent,
    FinalAnswerEvent,
)
from ant_ai.core.types import State

type EventSink = Callable[[BaseEvent, TaskUpdater], Awaitable[None]]


async def forward_events(
    events: AsyncIterator[BaseEvent],
    *,
    session_id: str,
    state: State,
    checkpoints: CheckpointWriter,
    updater: TaskUpdater,
    apply: EventSink,
) -> None:
    """Apply a workflow's events to its A2A task, with `session_id` as the ambient session.

    A run that asked a question keeps its task `input-required`: its questions
    are applied last, once the run is over, so no later update sets the task
    back to working, and its `CompletedEvent` is not applied, so the answer
    continues the task. A run's `answer` is dropped when the last final answer
    already said it.
    """
    token: Token[str] = current_session_id.set(session_id)
    questions: list[ClarificationNeededEvent] = []
    last_answer: str | None = None
    try:
        async for event in observe_workflow(events):
            # Before `event`, the first one the compressed conversation lacks.
            await checkpoints.write()
            if isinstance(event, ClarificationNeededEvent):
                questions.append(event)
                continue
            if isinstance(event, FinalAnswerEvent):
                last_answer = event.content
            if isinstance(event, CompletedEvent):
                await persist_context_usage(state, updater)
                if questions:
                    continue
                if event.answer is not None and event.answer == last_answer:
                    event = event.model_copy(update={"answer": None})
            await apply(event, updater)
        for question in questions:
            await apply(question, updater)
    except Exception:
        # A canceled run is left out: its canceled status carries the checkpoint.
        await checkpoints.write()
        raise
    finally:
        current_session_id.reset(token)
