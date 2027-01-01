from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from a2a.types import Message as A2AMessage

from ant_ai.a2a.server.compression import CheckpointWriter
from ant_ai.a2a.server.runner import forward_events
from ant_ai.core.events import (
    ClarificationNeededEvent,
    CompletedEvent,
    FinalAnswerEvent,
    UpdateEvent,
)
from ant_ai.core.message import Message
from ant_ai.core.types import State


@pytest.mark.parametrize(
    ("final", "answer"),
    [("42", None), ("draft", "42")],
    ids=["repeats-the-final-answer", "rewrites-it"],
)
async def test_a_completed_answer_is_sent_only_when_it_is_new(final, answer):
    async def events():
        yield FinalAnswerEvent(content=final)
        yield CompletedEvent(content="42", answer="42")

    applied = []

    async def apply(event, updater):
        applied.append(event)

    state, updater = State(), AsyncMock()
    await forward_events(
        events(),
        session_id="s",
        state=state,
        checkpoints=CheckpointWriter(state, {}, updater),
        updater=updater,
        apply=apply,
    )

    assert applied[-1].answer == answer


async def test_a_question_is_the_last_thing_applied_to_the_task():
    """Whatever the run emits after asking, even the checkpoint, the task ends
    waiting on the answer."""
    question = ClarificationNeededEvent(content="Which city?")
    state = State()

    async def events():
        yield question
        state.compression_context = [Message(role="user", content="S")]
        yield UpdateEvent(content="node done")
        yield CompletedEvent(content="")

    calls = MagicMock()

    async def apply(event, updater):
        calls.apply(type(event).__name__)

    updater = MagicMock(
        new_agent_message=lambda parts: A2AMessage(parts=parts),
        update_status=AsyncMock(side_effect=lambda **_: calls.checkpoint()),
    )
    await forward_events(
        events(),
        session_id="s",
        state=state,
        checkpoints=CheckpointWriter(state, {}, updater),
        updater=updater,
        apply=apply,
    )

    assert [str(c) for c in calls.mock_calls] == [
        "call.checkpoint()",
        "call.apply('UpdateEvent')",
        "call.apply('ClarificationNeededEvent')",
    ]
