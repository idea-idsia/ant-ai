from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    Message,
    Part,
    Role,
    SendMessageRequest,
    Task,
    TaskState,
    TaskStatus,
)
from google.protobuf.timestamp_pb2 import Timestamp

from ant_ai.a2a.protocol import CHECKPOINT_KEY
from ant_ai.a2a.server.context_builder import HistoryRequestContextBuilder
from ant_ai.core.message import Message as UserMessage
from ant_ai.observer import obs


class SpySink:
    def __init__(self):
        self.events: list[tuple[str, dict]] = []

    async def event(self, name: str, **fields) -> None:
        self.events.append((name, fields))

    async def exception(self, name: str, error: Exception, **fields) -> None:
        pass

    @asynccontextmanager
    async def span(self, name: str, **attrs):
        yield


@pytest.fixture
def spy_sink():
    spy = SpySink()
    obs.configure(spy)
    yield spy
    obs.configure(None)


def _task(task_id: str, context_id: str = "ctx-1") -> Task:
    return Task(
        id=task_id,
        context_id=context_id,
        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED),
    )


def _turn(task_id: str, references: list[str]) -> Task:
    """A finished task whose user message referenced `references`."""
    task = _task(task_id)
    task.history.append(
        Message(
            message_id=f"m-{task_id}",
            role=Role.ROLE_USER,
            parts=[Part(text=task_id)],
            context_id=task.context_id,
            task_id=task_id,
            reference_task_ids=references,
        )
    )
    return task


async def _collect(turns: list[Task], initial_ids: list[str]) -> list[str]:
    store = InMemoryTaskStore()
    ctx = MagicMock()
    for turn in turns:
        await store.save(turn, context=ctx)
    builder = HistoryRequestContextBuilder(task_store=store)
    tasks = await builder.collect_all_referenced_tasks(
        context=ctx, task_store=store, initial_ids=initial_ids
    )
    return [t.id for t in tasks]


async def test_unresolved_reference_is_reported_and_dropped(spy_sink: SpySink):
    """A referenced task id the store cannot return is reported via obs, and the
    resolvable ones are still returned unchanged."""
    store = InMemoryTaskStore()
    ctx = MagicMock()
    await store.save(_task("t-1"), context=ctx)

    builder = HistoryRequestContextBuilder(task_store=store)
    tasks = await builder.collect_all_referenced_tasks(
        context=ctx, task_store=store, initial_ids=["t-1", "t-missing"]
    )

    assert [t.id for t in tasks] == ["t-1"]
    unresolved = [
        f for n, f in spy_sink.events if n == "a2a.referenced_task.unresolved"
    ]
    assert unresolved == [{"task_id": "t-missing"}]


async def test_all_references_resolved_reports_nothing(spy_sink: SpySink):
    store = InMemoryTaskStore()
    ctx = MagicMock()
    await store.save(_task("t-1"), context=ctx)
    await store.save(_task("t-2"), context=ctx)

    builder = HistoryRequestContextBuilder(task_store=store)
    tasks = await builder.collect_all_referenced_tasks(
        context=ctx, task_store=store, initial_ids=["t-1", "t-2"]
    )

    assert {t.id for t in tasks} == {"t-1", "t-2"}
    assert "a2a.referenced_task.unresolved" not in [n for n, _ in spy_sink.events]


async def test_unresolved_reference_without_sink_does_not_raise():
    obs.configure(None)
    store = InMemoryTaskStore()
    ctx = MagicMock()

    builder = HistoryRequestContextBuilder(task_store=store)
    tasks = await builder.collect_all_referenced_tasks(
        context=ctx, task_store=store, initial_ids=["t-missing"]
    )

    assert tasks == []


# Every turn references all the turns before it, as a client does that sends the
# whole conversation's earlier tasks with each message.
_EVERY_EARLIER_TURN = [
    _turn("t-1", []),
    _turn("t-2", ["t-1"]),
    _turn("t-3", ["t-1", "t-2"]),
]


@pytest.mark.parametrize(
    ("initial_ids", "expected"),
    [
        (["t-1", "t-2", "t-3"], ["t-1", "t-2", "t-3"]),
        (["t-3", "t-2", "t-1"], ["t-1", "t-2", "t-3"]),
        (["t-1", "t-2"], ["t-1", "t-2"]),
        (["t-2", "t-3"], ["t-1", "t-2", "t-3"]),
        (["t-3"], ["t-1", "t-2", "t-3"]),
    ],
)
async def test_tasks_come_back_in_conversation_order(
    initial_ids: list[str], expected: list[str]
):
    """However the earlier turns are referenced, they come back oldest first."""
    assert await _collect(_EVERY_EARLIER_TURN, initial_ids) == expected


async def test_chain_of_single_references_comes_back_in_conversation_order():
    turns = [_turn("t-1", []), _turn("t-2", ["t-1"]), _turn("t-3", ["t-2"])]

    assert await _collect(turns, ["t-3"]) == ["t-1", "t-2", "t-3"]


async def test_unrelated_tasks_keep_the_order_they_were_referenced_in():
    turns = [_turn("t-a", []), _turn("t-b", [])]

    assert await _collect(turns, ["t-b", "t-a"]) == ["t-b", "t-a"]


async def test_a_task_referencing_itself_is_returned_once():
    turns = [_turn("t-1", ["t-1"]), _turn("t-2", ["t-1", "t-2"])]

    assert await _collect(turns, ["t-2"]) == ["t-1", "t-2"]


async def test_a_long_chain_comes_back_in_order():
    turns = [_turn("t-0", [])] + [
        _turn(f"t-{i}", [f"t-{i - 1}"]) for i in range(1, 1500)
    ]

    collected = await _collect(turns, ["t-1499"])

    assert collected == [f"t-{i}" for i in range(1500)]


async def test_unrelated_references_keep_the_caller_order():
    turns = [_turn("t-a", []), _turn("t-b", []), _turn("t-merge", ["t-b", "t-a"])]

    assert await _collect(turns, ["t-merge", "t-a", "t-b"]) == [
        "t-a",
        "t-b",
        "t-merge",
    ]


async def test_references_of_an_earlier_task_come_before_a_later_task():
    turns = [_turn("t-x", []), _turn("t-a", ["t-x"]), _turn("t-b", [])]

    assert await _collect(turns, ["t-a", "t-b"]) == ["t-x", "t-a", "t-b"]


async def test_tasks_referencing_each_other_are_all_kept():
    turns = [_turn("t-1", ["t-2"]), _turn("t-2", ["t-1"]), _turn("t-3", ["t-2"])]

    assert await _collect(turns, ["t-3"]) == ["t-1", "t-2", "t-3"]


# --- the conversation of a context ---------------------------------------------


SUMMARY = [UserMessage(role="user", content="S").model_dump(mode="json")]


def _in_context(
    task_id: str,
    updated: int,
    *,
    context_id: str = "ctx-1",
    state: TaskState = TaskState.TASK_STATE_COMPLETED,
    references: list[str] | None = None,
    sums_up: list[str] | None = None,
    checkpoint: list | dict | None = None,
) -> Task:
    """A task of `context_id`, last updated at second `updated`.

    With `sums_up`, it holds a compression checkpoint of a run that started
    from these tasks.
    """
    task = _turn(task_id, references or [])
    task.context_id = context_id
    task.status.state = state
    task.status.timestamp.CopyFrom(Timestamp(seconds=updated))
    if sums_up is not None:
        checkpoint = {"messages": SUMMARY, "tasks": {t: f"m-{t}" for t in sums_up}}
    if checkpoint is not None:
        cp = Message(message_id=f"cp-{task_id}", role=Role.ROLE_AGENT)
        cp.metadata.update({CHECKPOINT_KEY: checkpoint})
        task.history.append(cp)
    return task


async def _related(
    tasks: list[Task],
    *,
    context_id: str = "ctx-1",
    task_id: str | None = None,
    references: list[str] | None = None,
) -> list[str]:
    """The ids of the tasks a new message in `context_id` is given as history."""
    store = InMemoryTaskStore()
    ctx = MagicMock()
    for task in tasks:
        await store.save(task, context=ctx)
    message = Message(
        message_id="new",
        role=Role.ROLE_USER,
        parts=[Part(text="new")],
        context_id=context_id,
        reference_task_ids=references or [],
    )
    request = await HistoryRequestContextBuilder(task_store=store).build(
        context=ctx,
        params=SendMessageRequest(message=message),
        task_id=task_id,
        context_id=context_id,
    )
    return [t.id for t in request.related_tasks]


async def test_the_earlier_tasks_of_the_context_come_oldest_first():
    tasks = [_in_context("t-2", 2), _in_context("t-1", 1), _in_context("t-3", 3)]

    assert await _related(tasks) == ["t-1", "t-2", "t-3"]


async def test_other_contexts_are_left_out():
    tasks = [_in_context("t-1", 1), _in_context("t-other", 2, context_id="ctx-2")]

    assert await _related(tasks) == ["t-1"]


async def test_without_a_context_nothing_is_listed():
    assert await _related([_in_context("t-1", 1)], context_id="") == []


@pytest.mark.parametrize(
    "state",
    [
        TaskState.TASK_STATE_COMPLETED,
        TaskState.TASK_STATE_FAILED,
        TaskState.TASK_STATE_CANCELED,
        TaskState.TASK_STATE_REJECTED,
        TaskState.TASK_STATE_INPUT_REQUIRED,
        TaskState.TASK_STATE_AUTH_REQUIRED,
    ],
)
async def test_a_task_that_stopped_running_is_part_of_the_conversation(state):
    assert await _related([_in_context("t-1", 1, state=state)]) == ["t-1"]


@pytest.mark.parametrize(
    "state", [TaskState.TASK_STATE_SUBMITTED, TaskState.TASK_STATE_WORKING]
)
async def test_a_task_still_running_in_the_context_is_left_out(state):
    tasks = [_in_context("t-1", 1), _in_context("t-running", 2, state=state)]

    assert await _related(tasks) == ["t-1"]


async def test_the_task_of_the_request_is_not_its_own_history():
    tasks = [
        _in_context("t-1", 1),
        _in_context("t-own", 2, state=TaskState.TASK_STATE_INPUT_REQUIRED),
    ]

    assert await _related(tasks, task_id="t-own") == ["t-1"]


@pytest.mark.parametrize(
    "checkpoint",
    [
        {"messages": SUMMARY, "tasks": {f"t-{i}": f"m-t-{i}" for i in range(118)}},
        SUMMARY,
    ],
    ids=["current", "1.19-and-earlier"],
)
async def test_the_tasks_before_a_checkpoint_are_not_loaded(checkpoint, monkeypatch):
    pages = []
    list_tasks = InMemoryTaskStore.list

    async def counted(self, params, context):
        pages.append(params.page_token)
        return await list_tasks(self, params, context)

    monkeypatch.setattr(InMemoryTaskStore, "list", counted)
    tasks = [_in_context(f"t-{i}", i) for i in range(118)]
    tasks += [_in_context("t-cp", 118, checkpoint=checkpoint), _in_context("t-n", 119)]

    assert await _related(tasks) == ["t-cp", "t-n"]
    assert len(pages) == 1


@pytest.mark.parametrize(
    "state",
    [
        TaskState.TASK_STATE_COMPLETED,
        TaskState.TASK_STATE_CANCELED,
        TaskState.TASK_STATE_FAILED,
    ],
)
async def test_a_task_served_alongside_the_compressing_one_is_kept(state):
    tasks = [
        _in_context("t-1", 1),
        _in_context("t-2", 2),
        _in_context("t-alongside", 3),
        _in_context("t-cp", 4, state=state, sums_up=["t-1", "t-2"]),
    ]

    assert await _related(tasks) == ["t-alongside", "t-cp"]


async def test_checkpoints_of_runs_served_alongside_each_other_are_both_kept():
    tasks = [
        _in_context("t-1", 1),
        _in_context("t-2", 2, sums_up=["t-1"]),
        _in_context("t-3", 3, sums_up=["t-1"]),
    ]

    assert await _related(tasks) == ["t-2", "t-3"]


async def test_a_task_answered_after_it_was_summed_up_is_kept():
    answered = _in_context("t-asked", 4)
    answered.history.append(Message(message_id="answer", role=Role.ROLE_USER))
    tasks = [
        _in_context("t-1", 1),
        _in_context("t-cp", 3, sums_up=["t-1", "t-asked"]),
        answered,
    ]

    assert await _related(tasks) == ["t-cp", "t-asked"]


async def test_the_answer_to_a_compressed_task_sees_the_tasks_sent_meanwhile():
    tasks = [
        _in_context("t-1", 1),
        _in_context(
            "t-own", 2, state=TaskState.TASK_STATE_INPUT_REQUIRED, sums_up=["t-1"]
        ),
        _in_context("t-meanwhile", 3),
    ]

    assert await _related(tasks, task_id="t-own") == ["t-meanwhile"]


async def test_a_compressed_task_of_another_context_hides_no_turn_of_this_one():
    tasks = [
        _in_context("t-1", 1),
        _in_context("o-1", 2, context_id="ctx-2"),
        _in_context("o-2", 3, context_id="ctx-2", references=["o-1"], sums_up=["o-1"]),
        _in_context("t-2", 4),
    ]

    assert await _related(tasks, references=["o-2"]) == ["t-1", "t-2", "o-2"]


async def test_an_invalid_checkpoint_hides_no_task():
    tasks = [_in_context("t-1", 1), _in_context("t-2", 2, checkpoint={"messages": 1})]

    assert await _related(tasks) == ["t-1", "t-2"]


async def test_every_page_of_a_long_conversation_is_loaded():
    tasks = [_in_context(f"t-{i}", i) for i in range(120)]

    assert await _related(tasks) == [f"t-{i}" for i in range(120)]


async def test_a_reference_to_another_context_comes_after_the_conversation():
    tasks = [
        _in_context("t-1", 1),
        _in_context("t-other", 2, context_id="ctx-2"),
    ]

    assert await _related(tasks, references=["t-other"]) == ["t-1", "t-other"]


async def test_a_task_of_another_context_comes_before_the_turn_referencing_it():
    tasks = [
        _in_context("t-other", 1, context_id="ctx-2"),
        _in_context("t-1", 2),
        _in_context("t-2", 3, references=["t-other"]),
    ]

    assert await _related(tasks) == ["t-1", "t-other", "t-2"]


@pytest.mark.parametrize(
    "references", [["t-1"], ["t-running"]], ids=["settled", "running"]
)
async def test_a_reference_into_the_same_context_adds_nothing(references):
    tasks = [
        _in_context("t-1", 1),
        _in_context("t-running", 2, state=TaskState.TASK_STATE_WORKING),
    ]

    assert await _related(tasks, references=references) == ["t-1"]
