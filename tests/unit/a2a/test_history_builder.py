from __future__ import annotations

from a2a.types import Message as A2AMessage, Part, Role, Task, TaskState, TaskStatus

from ant_ai.a2a.protocol import A2AMetadata
from ant_ai.a2a.server.history import HistoryBuilder
from ant_ai.core.events import (
    ClarificationNeededEvent,
    CompletedEvent,
    FinalAnswerEvent,
    ReasoningEvent,
    ToolCallingEvent,
    ToolResultEvent,
)
from ant_ai.core.message import Message, ToolCall, ToolCallMessage, ToolFunction

UNANSWERED = "The run was stopped before this tool returned; it did not complete."


def _call(call_id: str, name: str) -> ToolCall:
    return ToolCall(id=call_id, function=ToolFunction(name=name, arguments="{}"))


def _agent(event=None, text: str = "") -> A2AMessage:
    msg = A2AMessage(
        role=Role.ROLE_AGENT,
        message_id=f"m-{id(event)}-{text}",
        parts=[Part(text=text or getattr(event, "content", ""))],
    )
    if event is not None:
        msg.metadata.update(A2AMetadata(event=event).model_dump())
    return msg


def _user(text: str) -> A2AMessage:
    return A2AMessage(
        role=Role.ROLE_USER, message_id=f"u-{text}", parts=[Part(text=text)]
    )


def _summary(messages) -> list[tuple]:
    return [
        (
            type(m).__name__,
            getattr(m, "role", None),
            getattr(m, "tool_call_id", None),
            getattr(m, "content", None),
            getattr(m, "is_error", None),
        )
        for m in messages
    ]


def test_convert_rebuilds_the_conversation_from_a2a_messages():
    history = HistoryBuilder().convert(
        [
            _user("convert 100 EUR"),
            _agent(ReasoningEvent(content="thinking")),
            _agent(ToolCallingEvent(tool_calls=(_call("c1", "fx"),))),
            _agent(
                ToolResultEvent(
                    content="ERROR: nope", tool_call_id="c1", name="fx", is_error=True
                )
            ),
            _agent(text="a peer's plain answer"),
            _agent(text=""),
            _agent(FinalAnswerEvent(content="done")),
        ]
    )

    assert _summary(history) == [
        ("Message", "user", None, "convert 100 EUR", None),
        ("ToolCallMessage", "assistant", None, None, None),
        ("ToolCallResultMessage", "tool", "c1", "ERROR: nope", True),
        ("Message", "assistant", None, "a peer's plain answer", None),
        ("Message", "assistant", None, "done", None),
    ]


def test_a_task_cancelled_mid_tool_call_is_resumable():
    history = HistoryBuilder().convert(
        [
            _agent(
                ToolCallingEvent(tool_calls=(_call("c1", "fast"), _call("c2", "slow")))
            ),
            _agent(ToolResultEvent(content="done", tool_call_id="c1", name="fast")),
        ]
    )

    assert _summary(history)[1:] == [
        ("ToolCallResultMessage", "tool", "c1", "done", False),
        ("ToolCallResultMessage", "tool", "c2", UNANSWERED, True),
    ]


def test_a_dangling_tool_call_is_answered_before_the_next_message():
    history = HistoryBuilder.answer_dangling_tool_calls(
        [
            ToolCallMessage(tool_calls=[_call("c1", "slow")]),
            Message(role="user", content="still there?"),
        ]
    )

    assert _summary(history)[1:] == [
        ("ToolCallResultMessage", "tool", "c1", UNANSWERED, True),
        ("Message", "user", None, "still there?", None),
    ]


def test_a_task_that_asked_rebuilds_with_the_question_once():
    history = HistoryBuilder().convert(
        [
            _agent(ToolCallingEvent(tool_calls=(_call("c1", "ask"),))),
            _agent(
                ToolResultEvent(content="Which one?", tool_call_id="c1", name="ask")
            ),
            _agent(ClarificationNeededEvent(content="Which one?")),
        ]
    )

    assert [type(m).__name__ for m in history] == [
        "ToolCallMessage",
        "ToolCallResultMessage",
    ]
    assert history[1].content == "Which one?"


async def test_a_workflow_answer_in_the_final_status_is_kept():
    answer = _agent(CompletedEvent(answer="It is 94 CHF."), text="It is 94 CHF.")
    task = Task(
        id="t1",
        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED, message=answer),
        history=[_user("convert 100 EUR")],
    )

    history = await HistoryBuilder().build([task], "and 200?")

    assert _summary(history) == [
        ("Message", "user", None, "convert 100 EUR", None),
        ("Message", "assistant", None, "It is 94 CHF.", None),
        ("Message", "user", None, "and 200?", None),
    ]


async def test_a_status_message_already_in_the_history_is_kept_once():
    answer = _agent(FinalAnswerEvent(content="It is 94 CHF."))
    task = Task(
        id="t1",
        status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED, message=answer),
        history=[_user("convert 100 EUR"), answer],
    )

    history = await HistoryBuilder().build([task], "and 200?")

    assert [m.content for m in history] == [
        "convert 100 EUR",
        "It is 94 CHF.",
        "and 200?",
    ]


def test_reasoning_is_kept_on_the_reply_it_led_to():
    history = HistoryBuilder().convert(
        [
            _user("convert 100 EUR"),
            _agent(ReasoningEvent(content="need a rate", stream_id="s1")),
            _agent(ToolCallingEvent(tool_calls=(_call("c1", "fx"),), stream_id="s1")),
            _agent(ToolResultEvent(content="0.94", tool_call_id="c1", name="fx")),
            _agent(ReasoningEvent(content="cut short", stream_id="s2")),
            _user("still there?"),
            _agent(ReasoningEvent(content="100 * 0.94", stream_id="s3")),
            _agent(FinalAnswerEvent(content="94 CHF", stream_id="s3")),
        ]
    )

    assert [(m.role, getattr(m, "reasoning", None)) for m in history] == [
        ("user", None),
        ("assistant", "need a rate"),
        ("tool", None),
        ("user", None),
        ("assistant", "100 * 0.94"),
    ]
