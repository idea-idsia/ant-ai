from __future__ import annotations

import pytest
from pydantic import TypeAdapter

from ant_ai.core.events import (
    AnyEvent,
    BaseEvent,
    ContentDeltaEvent,
    Event,
    EventOrigin,
    FinalAnswerEvent,
    ReasoningEvent,
    StartEvent,
    ToolCallingEvent,
    ToolResultEvent,
    UpdateEvent,
    events_to_messages,
)
from tests.fakes import tool_call

_any_event_adapter: TypeAdapter[AnyEvent] = TypeAdapter(AnyEvent)


@pytest.mark.parametrize(
    "event",
    [
        Event(content="e"),
        StartEvent(),
        FinalAnswerEvent(content="done"),
        FinalAnswerEvent(
            content="done", origin=EventOrigin(layer="agent", agent="coder")
        ),
        ContentDeltaEvent(
            delta="tok",
            stream_id="stream-1",
            is_first=True,
            tool_call_index=0,
            tool_call_id="call-1",
            tool_call_name="my_tool",
        ),
    ],
    ids=["event", "start", "final", "final-with-origin", "content-delta"],
)
def test_every_event_kind_round_trips_through_any_event(event: BaseEvent):
    restored = _any_event_adapter.validate_python(event.model_dump())
    assert type(restored) is type(event)
    assert restored == event


def test_event_from_a_peer_without_origin_agent_still_validates():
    """Events serialised by an older ant-ai (no `origin.agent`) must still load."""
    payload = FinalAnswerEvent(content="done").model_dump()
    del payload["origin"]["agent"]
    restored = _any_event_adapter.validate_python(payload)
    assert restored.origin.agent is None


def test_each_reply_gets_the_reasoning_that_came_before_it():
    messages = events_to_messages(
        [
            StartEvent(),
            ReasoningEvent(content="look it up", stream_id="s1"),
            UpdateEvent(content="working"),
            ToolCallingEvent(tool_calls=(tool_call("t"),), stream_id="s1"),
            ToolResultEvent(content="r", tool_call_id="c1", name="t"),
            ToolCallingEvent(tool_calls=(tool_call("t", None, "c2"),), stream_id="s2"),
            ToolResultEvent(content="r", tool_call_id="c2", name="t"),
            ReasoningEvent(content="enough"),
            FinalAnswerEvent(content="done"),
        ]
    )

    assert [(m.role, getattr(m, "reasoning", None)) for m in messages] == [
        ("assistant", "look it up"),
        ("tool", None),
        ("assistant", None),
        ("tool", None),
        ("assistant", "enough"),
    ]


def test_reasoning_of_another_reply_is_not_attached():
    [message] = events_to_messages(
        [
            ReasoningEvent(content="lost", stream_id="s1"),
            FinalAnswerEvent(content="done", stream_id="s2"),
        ]
    )
    assert message.model_dump()["reasoning"] is None
