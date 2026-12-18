from __future__ import annotations

import pytest
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    ToolCallProgress,
    ToolCallStart,
    UsageUpdate,
)

from ant_ai.acp.server.translator import HVEventToACP
from ant_ai.core.events import (
    ClarificationNeededEvent,
    CompletedEvent,
    ContentDeltaEvent,
    Event,
    FinalAnswerEvent,
    MaxStepsReachedEvent,
    ReasoningEvent,
    StartEvent,
    ToolCallingEvent,
    ToolResultEvent,
    UpdateEvent,
)
from ant_ai.core.message import ToolCall, ToolFunction
from ant_ai.core.response import TokenUsage
from tests.unit.acp.support import FakeClient

SESSION = "test-session"


async def _sent(event) -> list:
    client = FakeClient()
    await HVEventToACP().apply(event, client, SESSION)
    assert {s for s, _ in client.updates} <= {SESSION}
    return [u for _, u in client.updates]


def _call(call_id: str, name: str, arguments: str = "{}") -> ToolCall:
    return ToolCall(id=call_id, function=ToolFunction(name=name, arguments=arguments))


@pytest.mark.parametrize(
    ("event", "kind", "text"),
    [
        (FinalAnswerEvent(content="Hello!"), AgentMessageChunk, "Hello!"),
        (
            ClarificationNeededEvent(content="Which one?"),
            AgentMessageChunk,
            "Which one?",
        ),
        (ReasoningEvent(content="Thinking..."), AgentThoughtChunk, "Thinking..."),
        (ContentDeltaEvent(delta="Hel", stream_id="s1"), AgentMessageChunk, "Hel"),
        (
            ContentDeltaEvent(delta="hmm", stream_id="s1", target_kind="reasoning"),
            AgentThoughtChunk,
            "hmm",
        ),
    ],
    ids=["final-answer", "clarification", "reasoning", "delta", "reasoning-delta"],
)
async def test_text_events_become_one_chunk(event, kind, text):
    (update,) = await _sent(event)
    assert isinstance(update, kind)
    assert update.content.text == text


@pytest.mark.parametrize(
    "event",
    [
        StartEvent(),
        UpdateEvent(content="Starting action 'run'"),
        MaxStepsReachedEvent(),
        CompletedEvent(),
        ContentDeltaEvent(delta='{"x":', stream_id="s1", target_kind="tool_calling"),
        ContentDeltaEvent(delta="", stream_id="s1"),
        FinalAnswerEvent(content="Hello!", stream_id="s1"),
        ReasoningEvent(content="Thinking...", stream_id="s1"),
    ],
    ids=[
        "start",
        "update",
        "max-steps",
        "completed",
        "tool-call-delta",
        "empty-delta",
        "streamed-final-answer",
        "streamed-reasoning",
    ],
)
async def test_events_with_nothing_new_to_show_send_nothing(event):
    assert await _sent(event) == []


async def test_tool_calling_sends_the_reason_then_one_start_per_tool():
    event = ToolCallingEvent(
        content="Reading a.py first.",
        tool_calls=(_call("tc1", "read_file", '{"path": "a.py"}'), _call("tc2", "ls")),
    )

    reason, *starts = await _sent(event)

    assert isinstance(reason, AgentMessageChunk)
    assert reason.content.text == "Reading a.py first."
    assert all(isinstance(s, ToolCallStart) for s in starts)
    assert [(s.tool_call_id, s.title, s.status, s.raw_input) for s in starts] == [
        ("tc1", "read_file", "in_progress", {"path": "a.py"}),
        ("tc2", "ls", "in_progress", {}),
    ]


@pytest.mark.parametrize(
    ("event", "reason", "raw_input"),
    [
        (
            ToolCallingEvent(
                content="Searching.", tool_calls=(_call("tc1", "s"),), stream_id="s1"
            ),
            "",
            {},
        ),
        (ToolCallingEvent(tool_calls=(_call("tc1", "s", "{oops"),)), "", "{oops"),
    ],
    ids=["streamed-reason-not-resent", "non-json-arguments-kept"],
)
async def test_tool_calling_edge_cases(event, reason, raw_input):
    first, start = await _sent(event)
    assert first.content.text == reason
    assert start.raw_input == raw_input


@pytest.mark.parametrize(
    ("is_error", "status"),
    [(False, "completed"), (True, "failed")],
    ids=["ok", "error"],
)
async def test_tool_result_reports_progress(is_error, status):
    (update,) = await _sent(
        ToolResultEvent(tool_call_id="tc1", name="s", content="out", is_error=is_error)
    )
    assert isinstance(update, ToolCallProgress)
    assert (update.tool_call_id, update.status, update.raw_output) == (
        "tc1",
        status,
        "out",
    )


async def test_unknown_event_raises():
    with pytest.raises(ValueError, match="No handler registered"):
        await _sent(Event())


async def test_usage_with_a_known_context_window_is_sent_to_the_client():
    usage = TokenUsage(input_tokens=1200, output_tokens=30)
    reason, start, tool_usage = await _sent(
        ToolCallingEvent(
            tool_calls=(_call("tc1", "search"),),
            usage=usage,
            context_window=200_000,
        )
    )
    answer, final_usage = await _sent(
        FinalAnswerEvent(content="done", usage=usage, context_window=200_000)
    )

    assert isinstance(reason, AgentMessageChunk)
    assert isinstance(start, ToolCallStart)
    assert isinstance(answer, AgentMessageChunk)
    for update in (tool_usage, final_usage):
        assert isinstance(update, UsageUpdate)
        assert (update.used, update.size) == (1230, 200_000)


@pytest.mark.parametrize(
    "usage",
    [None, TokenUsage(input_tokens=10, output_tokens=2)],
    ids=["none", "no size"],
)
async def test_no_usage_update_without_usage_or_context_window(usage):
    (update,) = await _sent(FinalAnswerEvent(content="done", usage=usage))
    assert isinstance(update, AgentMessageChunk)
