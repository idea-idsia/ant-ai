from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import Message, Part, Role, Task, TaskState, TaskStatus

from ant_ai.a2a.server.context_builder import HistoryRequestContextBuilder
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
async def test_chain_of_single_references_comes_back_in_conversation_order():
    turns = [_turn("t-1", []), _turn("t-2", ["t-1"]), _turn("t-3", ["t-2"])]

    assert await _collect(turns, ["t-3"]) == ["t-1", "t-2", "t-3"]


@pytest.mark.unit
async def test_unrelated_tasks_keep_the_order_they_were_referenced_in():
    turns = [_turn("t-a", []), _turn("t-b", [])]

    assert await _collect(turns, ["t-b", "t-a"]) == ["t-b", "t-a"]


@pytest.mark.unit
async def test_a_task_referencing_itself_is_returned_once():
    turns = [_turn("t-1", ["t-1"]), _turn("t-2", ["t-1", "t-2"])]

    assert await _collect(turns, ["t-2"]) == ["t-1", "t-2"]


@pytest.mark.unit
async def test_a_long_chain_comes_back_in_order():
    turns = [_turn("t-0", [])] + [
        _turn(f"t-{i}", [f"t-{i - 1}"]) for i in range(1, 1500)
    ]

    collected = await _collect(turns, ["t-1499"])

    assert collected == [f"t-{i}" for i in range(1500)]


@pytest.mark.unit
async def test_unrelated_references_keep_the_caller_order():
    turns = [_turn("t-a", []), _turn("t-b", []), _turn("t-merge", ["t-b", "t-a"])]

    assert await _collect(turns, ["t-merge", "t-a", "t-b"]) == [
        "t-a",
        "t-b",
        "t-merge",
    ]


@pytest.mark.unit
async def test_references_of_an_earlier_task_come_before_a_later_task():
    turns = [_turn("t-x", []), _turn("t-a", ["t-x"]), _turn("t-b", [])]

    assert await _collect(turns, ["t-a", "t-b"]) == ["t-x", "t-a", "t-b"]


@pytest.mark.unit
async def test_tasks_referencing_each_other_are_all_kept():
    turns = [_turn("t-1", ["t-2"]), _turn("t-2", ["t-1"]), _turn("t-3", ["t-2"])]

    assert await _collect(turns, ["t-3"]) == ["t-1", "t-2", "t-3"]
