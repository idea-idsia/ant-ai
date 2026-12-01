from __future__ import annotations

from typing import Any

from a2a.server.tasks import TaskUpdater
from a2a.types import Part, Role, Task, TaskState
from pydantic import TypeAdapter, ValidationError

from ant_ai.a2a.protocol import (
    CHECKPOINT_KEY,
    LEGACY_CHECKPOINT_KEY,
    metadata_value,
)
from ant_ai.core.message import (
    AnyMessage,
    Message,
    ToolCallMessage,
    ToolCallResultMessage,
)
from ant_ai.core.types import State
from ant_ai.observer import obs

_any_message_adapter: TypeAdapter[AnyMessage] = TypeAdapter(AnyMessage)


def _get_checkpoint_data(msg: Any) -> list[Any] | None:
    """The checkpoint an agent message carries; callers cannot write one."""
    if msg.role != Role.ROLE_AGENT:
        return None
    cp = metadata_value(msg.metadata, CHECKPOINT_KEY, LEGACY_CHECKPOINT_KEY)
    return cp if isinstance(cp, list) else None


async def find_compression_checkpoint(
    related_tasks: list[Task],
) -> tuple[list[AnyMessage] | None, int]:
    """Return (baseline_messages, task_index) for the most-recent compression checkpoint.

    Scans all tasks in chronological order, keeping the last checkpoint found.
    Returns (None, 0) when no checkpoint exists in the chain. A checkpoint
    that no longer validates is skipped and reported.
    """
    result: list[AnyMessage] | None = None
    idx = 0
    for i, task in enumerate(related_tasks):
        for msg in task.history or []:
            cp = _get_checkpoint_data(msg)
            if cp:
                try:
                    result: list[Message | ToolCallMessage | ToolCallResultMessage] = [
                        _any_message_adapter.validate_python(m) for m in cp
                    ]
                    idx = i
                except ValidationError as exc:
                    await obs.event(
                        "a2a.checkpoint.invalid", task_id=task.id, error=str(exc)
                    )
    return result, idx


def is_checkpoint_message(msg: Any) -> bool:
    """Return True if an A2A message is a synthetic compression checkpoint."""
    return bool(_get_checkpoint_data(msg))


async def persist_compression_checkpoint(state: State, updater: TaskUpdater) -> None:
    """Persist the compression baseline into the current A2A task history.

    Called just before the task is finalised. Writes a synthetic agent message
    with empty text and checkpoint metadata so future turns can restore the
    compressed baseline without replaying the full BFS history.
    Does nothing when compression did not fire this turn.
    """
    baseline = state.compression_context
    if baseline is None:
        return
    data = [m.model_dump(mode="json") for m in baseline]
    msg = updater.new_agent_message(parts=[Part(text="")])
    msg.metadata.update({CHECKPOINT_KEY: data})
    await updater.update_status(state=TaskState.TASK_STATE_WORKING, message=msg)
