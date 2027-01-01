from __future__ import annotations

from typing import Any

from a2a.server.tasks import TaskUpdater
from a2a.types import Message as A2AMessage, Part, Role, Task, TaskState
from pydantic import TypeAdapter, ValidationError

from ant_ai.a2a.decoding import task_messages
from ant_ai.a2a.protocol import (
    CHECKPOINT_KEY,
    CONTEXT_USAGE_KEY,
    LEGACY_CHECKPOINT_KEY,
    metadata_value,
)
from ant_ai.core.message import AnyMessage, BaseMessage
from ant_ai.core.types import ContextUsage, State
from ant_ai.observer import obs

_messages_adapter: TypeAdapter[list[AnyMessage]] = TypeAdapter(list[AnyMessage])


# A run that was stopped may leave a checkpoint that lacks the tasks served
# alongside it, so the whole history is used instead.
_STOPPED: frozenset[TaskState] = frozenset(
    {TaskState.TASK_STATE_CANCELED, TaskState.TASK_STATE_FAILED}
)


def _get_checkpoint_data(msg: Any) -> dict[str, Any] | list[Any] | None:
    """The checkpoint an agent message carries; callers cannot write one."""
    if msg.role != Role.ROLE_AGENT:
        return None
    cp = metadata_value(msg.metadata, CHECKPOINT_KEY, LEGACY_CHECKPOINT_KEY)
    return cp if isinstance(cp, (dict, list)) else None


async def split_at_checkpoint(
    tasks: list[Task],
) -> tuple[list[AnyMessage], list[A2AMessage]]:
    """The latest compressed conversation in `tasks`, and the messages that follow it.

    Without a checkpoint, nothing and all the messages. A checkpoint that does
    not validate is skipped and reported.
    """
    compressed: list[AnyMessage] = []
    later: list[A2AMessage] = []
    for task in tasks:
        task_start: int = len(later)
        for msg in task_messages(task):
            cp = _get_checkpoint_data(msg)
            if not cp or task.status.state in _STOPPED:
                later.append(msg)
                continue
            try:
                compressed = _messages_adapter.validate_python(
                    cp.get("messages") if isinstance(cp, dict) else cp
                )
            except ValidationError as exc:
                await obs.event(
                    "a2a.checkpoint.invalid", task_id=task.id, error=str(exc)
                )
                continue
            # A list, as 1.19 and earlier wrote at the end of a task, does not
            # hold the message being answered: the whole task follows it.
            later = later[task_start:] if isinstance(cp, list) else []
            task_start = 0
    return compressed, later


def is_checkpoint_message(msg: Any) -> bool:
    """Return True if an A2A message is a synthetic compression checkpoint."""
    return bool(_get_checkpoint_data(msg))


def has_checkpoint(task: Task) -> bool:
    """Whether later turns continue from a compression checkpoint of `task`."""
    return task.status.state not in _STOPPED and any(
        is_checkpoint_message(m) for m in task.history
    )


async def persist_compression_checkpoint(
    compressed: list[BaseMessage], updater: TaskUpdater
) -> None:
    """Add the conversation, as just compressed, to the task as a synthetic agent message.

    Later turns continue from it and the messages the task gets after it.
    """
    msg = updater.new_agent_message(parts=[Part(text="")])
    msg.metadata.update(
        {CHECKPOINT_KEY: {"messages": [m.model_dump(mode="json") for m in compressed]}}
    )
    await updater.update_status(state=TaskState.TASK_STATE_WORKING, message=msg)


async def persist_context_usage(state: State, updater: TaskUpdater) -> None:
    """Keep the tokens the model reported for the conversation in the task's metadata."""
    if state.context_usage is None:
        return
    await updater.update_status(
        state=TaskState.TASK_STATE_WORKING,
        metadata={CONTEXT_USAGE_KEY: state.context_usage.model_dump(mode="json")},
    )


def find_context_usage(
    tasks: list[Task], history: list[BaseMessage]
) -> ContextUsage | None:
    """The latest usage kept in `tasks` that was reported for the start of `history`."""
    for task in reversed(tasks):
        data = metadata_value(task.metadata, CONTEXT_USAGE_KEY)
        if data is None:
            continue
        try:
            usage = ContextUsage.model_validate(data)
        except ValidationError:
            continue
        if usage.covers(history):
            return usage
    return None
