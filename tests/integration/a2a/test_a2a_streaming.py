from __future__ import annotations

import pytest

from ant_ai.core.events import ContentDeltaEvent, FinalAnswerEvent
from tests.integration.a2a.hive import a2a_client

pytestmark = pytest.mark.a2a


async def test_without_artifact_streaming_the_client_gets_only_whole_events(
    single_agent_hive, scripted_llm
) -> None:
    async def dispatch(*, messages, **_):
        return scripted_llm.make_text_response("plain response")

    scripted_llm.install(dispatch)

    async with a2a_client(single_agent_hive["port"]) as client:
        events = [ev async for ev in client.send_message("ping", context_id="c1")]

    assert not any(isinstance(e, ContentDeltaEvent) for e in events)
    assert [e.content for e in events if isinstance(e, FinalAnswerEvent)] == [
        "plain response"
    ]
