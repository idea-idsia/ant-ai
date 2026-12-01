from __future__ import annotations

import pytest

from ant_ai.core.message import (
    Message,
    ToolCallMessage,
    ToolCallResultMessage,
    sanitize_messages,
)
from tests.fakes import tool_call

HI = Message(role="user", content="hi")
NEXT = Message(role="user", content="next")
DONE = Message(role="assistant", content="done")
CALL = ToolCallMessage(tool_calls=[tool_call("t", None, "a")])
PARALLEL = ToolCallMessage(
    tool_calls=[tool_call("t", None, "a"), tool_call("t", None, "b")]
)
RESULT_A = ToolCallResultMessage(tool_call_id="a", name="t", content="r1")
RESULT_B = ToolCallResultMessage(tool_call_id="b", name="t", content="r2")


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        ([HI, CALL, NEXT], [HI, NEXT]),
        ([HI, CALL], [HI]),
        ([CALL, RESULT_A, DONE], [CALL, RESULT_A, DONE]),
        ([PARALLEL, RESULT_A, RESULT_B], [PARALLEL, RESULT_A, RESULT_B]),
        ([PARALLEL, RESULT_A, NEXT], [NEXT]),
        ([], []),
    ],
    ids=[
        "orphan-call",
        "trailing-call",
        "complete-group",
        "complete-parallel-group",
        "partial-parallel-group",
        "empty",
    ],
)
def test_drops_incomplete_tool_call_groups(messages, expected):
    assert sanitize_messages(messages) == expected
