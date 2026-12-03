from __future__ import annotations

import pytest

from ant_ai.core.message import Message
from ant_ai.core.types import State


def test_messages_are_kept_in_order_and_last_message_is_the_newest():
    state = State()
    for text in ("first", "second", "third"):
        state.add_message(Message(role="user", content=text))
    assert [m.content for m in state.messages] == ["first", "second", "third"]
    assert state.last_message.content == "third"


def test_last_message_raises_on_empty_state():
    with pytest.raises(ValueError, match="No messages"):
        _ = State().last_message
