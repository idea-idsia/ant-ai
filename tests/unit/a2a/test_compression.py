"""The compressed history and the token usage kept on A2A tasks."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from a2a.types import Message as A2AMessage, Part, Role, Task

from ant_ai.a2a.protocol import AGENT_ONLY_KEYS, CHECKPOINT_KEY, CONTEXT_USAGE_KEY
from ant_ai.a2a.server.compression import (
    Checkpoint,
    find_context_usage,
    latest_checkpoint,
    persist_context_usage,
    seen_tasks,
    split_at_checkpoint,
)
from ant_ai.agent.agent import Agent
from ant_ai.core.message import Message
from ant_ai.core.response import TokenUsage
from ant_ai.core.types import ContextUsage, State
from tests.fakes import ScriptedLLM, answer


def _said(text: str, checkpoint=None) -> A2AMessage:
    msg = A2AMessage(message_id=text, role=Role.ROLE_AGENT, parts=[Part(text=text)])
    if checkpoint is not None:
        msg.metadata.update({CHECKPOINT_KEY: checkpoint})
    return msg


def _task(*history: A2AMessage, id: str = "t", metadata: dict | None = None) -> Task:
    task = Task(id=id, context_id="c", history=list(history))
    task.metadata.update(metadata or {})
    return task


SUMMARY = [Message(role="user", content="S").model_dump(mode="json")]
CURRENT = {"messages": SUMMARY, "tasks": {}}
INVALID = {"messages": [{"role": "nobody"}], "tasks": {}}


async def _split(*tasks: Task) -> list[tuple[list, list]]:
    return [
        ([m.content for m in compressed], [m.message_id for m in later])
        for compressed, later in await split_at_checkpoint(list(tasks))
    ]


@pytest.mark.parametrize(
    ("checkpoint", "parts"),
    [
        (CURRENT, [([], ["old"]), (["S"], ["b"]), ([], ["c"])]),
        # Stands for every earlier task, but not for the message it answers.
        (SUMMARY, [(["S"], ["a", "b"]), ([], ["c"])]),
    ],
    ids=["current", "1.19-and-earlier"],
)
async def test_a_turn_continues_from_the_checkpoint_of_each_task(checkpoint, parts):
    tasks = [
        _task(_said("old")),
        _task(_said("a"), _said("cp", checkpoint), _said("b")),
        _task(_said("bad", INVALID), _said("c")),
    ]

    assert await _split(*tasks) == parts


async def test_only_the_last_checkpoint_of_a_task_counts():
    first = {"messages": SUMMARY * 2, "tasks": {}}
    task = _task(
        _said("a"), _said("1", first), _said("b"), _said("2", CURRENT), _said("c")
    )

    assert await _split(task) == [(["S"], ["c"])]


def test_a_checkpoint_sums_up_the_tasks_its_run_saw_until_they_change():
    waiting = _task(_said("question"), id="waiting")
    checkpoint = Checkpoint(messages=[], tasks=seen_tasks([waiting]))

    assert checkpoint.sums_up(waiting)
    assert not checkpoint.sums_up(_task(_said("question"), id="other"))
    waiting.history.append(_said("answer"))
    assert not checkpoint.sums_up(waiting)


def test_a_run_sees_what_the_checkpoints_it_starts_from_sum_up():
    earlier = {"messages": SUMMARY, "tasks": {"t-1": "m-1", "t-2": "m-2"}}
    tasks = [
        _task(_said("cp", earlier), _said("m-3"), id="t-3"),
        _task(_said("m-2"), _said("m-2b"), id="t-2"),
    ]

    assert seen_tasks(tasks) == {"t-1": "m-1", "t-2": "m-2b", "t-3": "m-3"}


@pytest.mark.parametrize(
    "checkpoint", [INVALID, {"messages": SUMMARY}], ids=["messages", "no-tasks"]
)
def test_an_invalid_checkpoint_sums_up_nothing(checkpoint):
    assert latest_checkpoint(_task(_said("cp", checkpoint))) is None


def _user(text: str) -> Message:
    return Message(role="user", content=text)


def _usage(tokens: int, *texts: str) -> dict:
    usage = ContextUsage.of(
        [_user(t) for t in texts],
        TokenUsage(input_tokens=tokens, output_tokens=1),
        None,
    )
    return {CONTEXT_USAGE_KEY: usage.model_dump(mode="json")}


@pytest.mark.parametrize(
    ("kept", "found"),
    [
        ([_usage(1, "one"), _usage(2, "one", "two")], 2),
        # Reported on another branch, or before the history was compressed.
        ([_usage(1, "one"), _usage(2, "one", "other branch")], 1),
        ([_usage(1, "one"), _usage(2, "one", "owt")], 1),
        ([_usage(1, "one"), {CONTEXT_USAGE_KEY: "invalid"}, {}], 1),
        ([_usage(9, "one", "two", "three", "four")], None),
        ([], None),
    ],
    ids=[
        "latest",
        "of-another-history",
        "of-another-history-as-long",
        "invalid",
        "of-a-longer-history",
        "none",
    ],
)
def test_only_a_usage_reported_for_the_history_is_used(kept, found):
    history = [_user("one"), _user("two"), _user("three")]

    usage = find_context_usage([_task(metadata=m) for m in kept], history)

    assert (usage and usage.input_tokens) == found


def test_a_usage_is_not_used_for_replies_with_another_reasoning():
    reported, history = (
        [_user("one"), Message(role="assistant", content="a", reasoning=reasoning)]
        for reasoning in ("short", "other")
    )
    usage = ContextUsage.of(reported, TokenUsage(input_tokens=1, output_tokens=1), None)

    assert usage.covers(reported)
    assert not usage.covers(history)


async def test_the_usage_kept_on_a_task_does_not_show_the_system_prompt():
    reply = answer("hi", usage=TokenUsage(input_tokens=10, output_tokens=1))
    agent = Agent(name="a", system_prompt="SECRET", llm=ScriptedLLM(reply))
    state = State(messages=[_user("hello")])
    await agent.ainvoke(state)
    updater = AsyncMock()

    await persist_context_usage(state, updater)

    metadata = updater.update_status.await_args.kwargs["metadata"]
    assert metadata[CONTEXT_USAGE_KEY]["input_tokens"] == 10
    assert "SECRET" not in json.dumps(metadata)


def test_callers_cannot_write_a_usage():
    assert CONTEXT_USAGE_KEY in AGENT_ONLY_KEYS
