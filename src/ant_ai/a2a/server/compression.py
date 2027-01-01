from __future__ import annotations

from typing import Any

from a2a.server.tasks import TaskUpdater
from a2a.types import Message as A2AMessage, Part, Role, Task, TaskState
from pydantic import BaseModel, Field, ValidationError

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


class Checkpoint(BaseModel):
    """The conversation of a run as it was compressed, kept on the run's task."""

    messages: list[AnyMessage]
    tasks: dict[str, str] | None = Field(
        description="The tasks the run started from, by id, with the id of the last message it saw of each. None when not known, as in the checkpoints of 1.19 and earlier, which stand for every task before theirs.",
    )

    def sums_up(self, task: Task) -> bool:
        """Whether the run saw `task` as it is now, so nothing of it is missing here."""
        return bool(self.tasks) and self.tasks.get(task.id) == _last_message_id(task)


def _last_message_id(task: Task) -> str:
    messages: list[A2AMessage] = task_messages(task)
    return messages[-1].message_id if messages else ""


def _checkpoint_data(msg: Any) -> dict[str, Any] | list[Any] | None:
    """The checkpoint an agent message carries; callers cannot write one."""
    if msg.role != Role.ROLE_AGENT:
        return None
    cp = metadata_value(msg.metadata, CHECKPOINT_KEY, LEGACY_CHECKPOINT_KEY)
    return cp if isinstance(cp, (dict, list)) else None


def _parse_checkpoint(msg: Any) -> Checkpoint | ValidationError | None:
    data = _checkpoint_data(msg)
    if not data:
        return None
    try:
        return Checkpoint.model_validate(
            data if isinstance(data, dict) else {"messages": data, "tasks": None}
        )
    except ValidationError as exc:
        return exc


def latest_checkpoint(task: Task) -> Checkpoint | None:
    """The last valid checkpoint of `task`, from which later turns continue."""
    for msg in reversed(task_messages(task)):
        cp = _parse_checkpoint(msg)
        if isinstance(cp, Checkpoint):
            return cp
    return None


def seen_tasks(tasks: list[Task]) -> dict[str, str]:
    """What a run that starts from `tasks` sees, as `Checkpoint.tasks` keeps it:
    these tasks and those their checkpoints sum up."""
    seen: dict[str, str] = {}
    for task in tasks:
        cp = latest_checkpoint(task)
        if cp is not None and cp.tasks:
            seen.update(cp.tasks)
    return seen | {task.id: _last_message_id(task) for task in tasks}


async def split_at_checkpoint(
    tasks: list[Task],
) -> list[tuple[list[AnyMessage], list[A2AMessage]]]:
    """For each of `tasks`, its latest compressed conversation and the messages that follow it.

    Without a checkpoint, nothing and all its messages. A checkpoint that does
    not validate is skipped and reported.
    """
    parts: list[tuple[list[AnyMessage], list[A2AMessage]]] = []
    for task in tasks:
        compressed: list[AnyMessage] = []
        later: list[A2AMessage] = []
        for msg in task_messages(task):
            cp = _parse_checkpoint(msg)
            if cp is None:
                later.append(msg)
            elif isinstance(cp, ValidationError):
                await obs.event(
                    "a2a.checkpoint.invalid", task_id=task.id, error=str(cp)
                )
            else:
                compressed = cp.messages
                if cp.tasks is None:
                    # Written at the end of the task, without the message being
                    # answered: the whole task follows it.
                    parts.clear()
                else:
                    later = []
        parts.append((compressed, later))
    return parts


def is_checkpoint_message(msg: Any) -> bool:
    """Return True if an A2A message is a synthetic compression checkpoint."""
    return bool(_checkpoint_data(msg))


class CheckpointWriter:
    """Adds the conversation of a run to its task each time the run compresses it.

    Later turns continue from it, the messages the task gets after it, and the
    tasks that are not in `seen`, the ones the run started from.
    """

    def __init__(
        self, state: State, seen: dict[str, str], updater: TaskUpdater
    ) -> None:
        """Initialize the writer.

        Args:
            state: The state of the run.
            seen: The tasks the run started from, as `seen_tasks` gives them.
            updater: The updater of the run's task.
        """
        self._state: State = state
        self._seen: dict[str, str] = seen
        self._updater: TaskUpdater = updater
        self._written: list[BaseMessage] | None = None

    def take(self) -> A2AMessage | None:
        """The checkpoint, a synthetic agent message, if the run compressed since the last one."""
        compressed = self._state.compression_context
        if compressed is None or compressed is self._written:
            return None
        self._written = compressed
        msg = self._updater.new_agent_message(parts=[Part(text="")])
        messages = [m.model_dump(mode="json") for m in compressed]
        msg.metadata.update(
            {CHECKPOINT_KEY: {"messages": messages, "tasks": self._seen}}
        )
        return msg

    async def write(self) -> None:
        """Add the checkpoint to the task, if `take` gives one."""
        if (msg := self.take()) is not None:
            await self._updater.update_status(
                state=TaskState.TASK_STATE_WORKING, message=msg
            )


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
