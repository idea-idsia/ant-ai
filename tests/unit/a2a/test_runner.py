from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from ant_ai.a2a.server.runner import forward_events
from ant_ai.core.events import CompletedEvent, FinalAnswerEvent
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

    with patch("ant_ai.a2a.server.runner.persist_compression_checkpoint", AsyncMock()):
        await forward_events(
            events(), session_id="s", state=State(), updater=AsyncMock(), apply=apply
        )

    assert applied[-1].answer == answer
