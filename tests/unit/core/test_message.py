from __future__ import annotations

import pytest
from pydantic import TypeAdapter

from ant_ai.core.message import (
    AnyMessage,
    BaseMessage,
    Message,
    ToolCall,
    ToolCallMessage,
    ToolCallResultMessage,
    ToolFunction,
)

_any_message_adapter: TypeAdapter[AnyMessage] = TypeAdapter(AnyMessage)


@pytest.mark.parametrize(
    ("msg", "expected"),
    [
        pytest.param(
            Message(role="user", content="hi", metadata={"envelope_id": "e-1"}),
            {"role": "user", "content": "hi"},
            id="message",
        ),
        pytest.param(
            ToolCallResultMessage(
                tool_call_id="c1", name="t", content="x", is_error=True
            ),
            {"role": "tool", "tool_call_id": "c1", "name": "t", "content": "x"},
            id="tool-result",
        ),
    ],
)
def test_to_provider_dict_keeps_internal_fields_out(msg: BaseMessage, expected: dict):
    assert msg.to_provider_dict() == expected


@pytest.mark.parametrize(
    "msg",
    [
        Message(role="user", content="hi"),
        ToolCallMessage(
            tool_calls=[
                ToolCall(id="c1", function=ToolFunction(name="t", arguments="{}"))
            ]
        ),
        ToolCallResultMessage(tool_call_id="c1", name="t", content="x"),
    ],
    ids=["message", "tool-call", "tool-result"],
)
def test_every_message_kind_round_trips_through_any_message(msg: BaseMessage):
    restored = _any_message_adapter.validate_python(msg.model_dump())
    assert type(restored) is type(msg)
    assert restored == msg
