"""The compressed history and the token usage kept on A2A tasks."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from a2a.types import Message as A2AMessage, Part, Role, Task, TaskState

from ant_ai.a2a.protocol import AGENT_ONLY_KEYS, CHECKPOINT_KEY, CONTEXT_USAGE_KEY
from ant_ai.a2a.server.compression import (
    find_context_usage,
    has_checkpoint,
    persist_context_usage,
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


def _task(*history: A2AMessage, metadata: dict | None = None) -> Task:
    task = Task(id="t", context_id="c", history=list(history))
    task.metadata.update(metadata or {})
    return task


SUMMARY = [Message(role="user", content="S").model_dump(mode="json")]


@pytest.mark.parametrize(
    ("checkpoint", "after"),
    [
        ({"messages": SUMMARY}, ["b", "c"]),
        (SUMMARY, ["a", "b", "c"]),
    ],
    ids=["current", "1.19-and-earlier"],
)
async def test_a_turn_continues_from_the_latest_checkpoint(checkpoint, after):
    invalid = _said("bad", {"messages": [{"role": "nobody"}]})
    tasks = [
        _task(_said("old"), _said("cp0", {"messages": SUMMARY * 2}), _said("older")),
        _task(_said("a"), _said("cp", checkpoint), _said("b")),
        _task(invalid, _said("c")),
    ]

    compressed, later = await split_at_checkpoint(tasks)

    assert [m.content for m in compressed] == ["S"]
    assert [m.message_id for m in later] == after


@pytest.mark.parametrize(
    "state", [TaskState.TASK_STATE_CANCELED, TaskState.TASK_STATE_FAILED]
)
async def test_the_checkpoint_of_a_stopped_task_hides_no_other_task(state):
    alongside = _task(_said("alongside"))
    stopped = _task(_said("a"), _said("", {"messages": SUMMARY}), _said("b"))
    stopped.status.state = state

    compressed, later = await split_at_checkpoint([alongside, stopped])

    assert not has_checkpoint(stopped)
    assert compressed == []
    assert [m.message_id for m in later] == ["alongside", "a", "", "b"]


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
        ([_usage(1, "one"), {CONTEXT_USAGE_KEY: "invalid"}, {}], 1),
        ([_usage(9, "one", "two", "three", "four")], None),
        ([], None),
    ],
    ids=["latest", "of-another-history", "invalid", "of-a-longer-history", "none"],
)
def test_only_a_usage_reported_for_the_history_is_used(kept, found):
    history = [_user("one"), _user("two"), _user("three")]

    usage = find_context_usage([_task(metadata=m) for m in kept], history)

    assert (usage and usage.input_tokens) == found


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
