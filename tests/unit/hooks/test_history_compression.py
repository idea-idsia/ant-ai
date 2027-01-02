from __future__ import annotations

import pytest
from pydantic import ValidationError

from ant_ai.core.message import (
    BaseMessage,
    Message,
    ToolCallMessage,
    ToolCallResultMessage,
)
from ant_ai.core.types import State
from ant_ai.hooks.builtins.history_compression import (
    _SUMMARY_PREFIX,
    HistoryCompressionHook,
)
from tests.fakes import ScriptedLLM, tool_call


def u(content: str) -> Message:
    return Message(role="user", content=content)


def call(*ids: str, args: dict | None = None) -> ToolCallMessage:
    return ToolCallMessage(tool_calls=[tool_call("t", args, i) for i in ids])


def res(call_id: str) -> ToolCallResultMessage:
    return ToolCallResultMessage(tool_call_id=call_id, name="t", content="r")


def labels(messages: list[BaseMessage] | None) -> list[str | None] | None:
    if messages is None:
        return None
    return [
        "call"
        if isinstance(m, ToolCallMessage)
        else "result"
        if isinstance(m, ToolCallResultMessage)
        else "SUMMARY"
        if m.content == f"{_SUMMARY_PREFIX}S"
        else (m.content or "").replace(f"\n\n{_SUMMARY_PREFIX}S", "+SUMMARY")
        for m in messages
    ]


async def compress(messages: list[BaseMessage], **options) -> tuple[State, ScriptedLLM]:
    llm = ScriptedLLM(respond=lambda _: "S")
    state = State(messages=messages)
    await HistoryCompressionHook(llm=llm, **options).before_model(state, ctx=None)
    return state, llm


def test_requires_a_threshold():
    with pytest.raises(ValidationError, match="max_messages or max_token_ratio"):
        HistoryCompressionHook(llm=ScriptedLLM())


async def test_a_ratio_without_a_window_is_refused_outside_an_agent_too():
    with pytest.raises(
        ValueError, match="set context_window on the hook or on the LLM"
    ):
        await compress([u("m1"), u("m2")], max_token_ratio=0.5, keep_last=1)


@pytest.mark.parametrize(
    ("messages", "options", "compresses"),
    [
        ([u("m")] * 3, {"max_messages": 10, "keep_last": 2}, False),
        ([u("m")] * 4, {"max_messages": 4, "keep_last": 2}, True),
        ([u("m")] * 3, {"max_messages": 3, "keep_last": 3}, False),
        (
            [u("x" * 100)] * 10,
            {"max_token_ratio": 0.75, "context_window": 300, "keep_last": 2},
            True,
        ),
        (
            [u("hello")] * 2,
            {"max_token_ratio": 0.75, "context_window": 10_000, "keep_last": 1},
            False,
        ),
    ],
    ids=["below-max", "at-max", "only-keep_last", "ratio-over", "ratio-under"],
)
async def test_compression_trigger(messages, options, compresses):
    state, llm = await compress(list(messages), **options)

    assert bool(llm.requests) is compresses
    assert (labels(state.messages)[0] == "SUMMARY") is compresses


async def test_older_messages_become_one_summary_before_the_kept_tail():
    state, llm = await compress(
        [u("m1"), u("m2"), u("m3"), u("m4"), u("m5")], max_messages=5, keep_last=2
    )

    assert state.messages[0] == Message(role="user", content=f"{_SUMMARY_PREFIX}S")
    assert labels(state.messages) == ["SUMMARY", "m4", "m5"]
    assert llm.requests[0].contents[0].endswith("\n\nuser: m1\nuser: m2\nuser: m3")


async def test_summariser_sees_tool_calls_and_results():
    _, llm = await compress(
        [u("u1"), call("c1", args={"q": 1}), res("c1"), u("u2"), u("u3")],
        max_messages=5,
        keep_last=2,
    )

    assert (
        llm.requests[0]
        .contents[0]
        .endswith('\n\nuser: u1\nassistant: [tool calls]: t({"q": 1})\ntool [t]: r')
    )


async def test_keep_last_zero_summarises_everything():
    state, llm = await compress([u("a"), u("b"), u("c")], max_messages=3, keep_last=0)

    assert labels(state.messages) == ["SUMMARY"]
    assert llm.requests[0].contents[0].endswith("user: a\nuser: b\nuser: c")


@pytest.mark.parametrize(
    ("messages", "options", "expected"),
    [
        (
            [u("u1"), call("c1"), res("c1"), u("u2"), u("u3")],
            {"max_messages": 5, "keep_last": 3},
            ["SUMMARY", "call", "result", "u2", "u3"],
        ),
        (
            [u("u1"), call("c1"), res("c1"), res("c1"), u("u2")],
            {"max_messages": 5, "keep_last": 3},
            ["SUMMARY", "call", "result", "result", "u2"],
        ),
        (
            [u("u1"), call("c1"), res("c1"), u("u2"), u("u3")],
            {"max_messages": 5, "keep_last": 2},
            ["SUMMARY", "u2", "u3"],
        ),
        (
            [u("u1"), call("c1"), res("c1"), u("u2")],
            {"max_messages": 4, "keep_last": 3},
            ["SUMMARY", "call", "result", "u2"],
        ),
        (
            [u("u1"), call("a", "b"), res("a"), res("b"), u("u2")],
            {"max_messages": 5, "keep_last": 4},
            ["SUMMARY", "call", "result", "result", "u2"],
        ),
        (
            [u("u1"), call("a", "b"), res("a"), res("b"), u("u2")],
            {"max_messages": 5, "keep_last": 2},
            ["SUMMARY", "call", "result", "result", "u2"],
        ),
        (
            [u("q"), call("c1"), res("c1")],
            {"max_messages": 3, "keep_last": 0},
            ["SUMMARY"],
        ),
        (
            [call("c1"), res("c1"), u("u1"), u("u2"), u("u3")],
            {"max_messages": 5, "keep_last": 4},
            ["call", "result", "u1", "u2", "u3"],
        ),
        (
            [u("u1"), call("x"), u("u2"), u("u3")],
            {"max_messages": 4, "keep_last": 3},
            ["u1", "u2", "u3"],
        ),
        (
            [u("u1"), u("u2"), u("u3"), call("x")],
            {"max_messages": 4, "keep_last": 1},
            ["u1", "u2", "u3"],
        ),
        (
            [u("u1"), call("a", "b"), res("a"), u("u2")],
            {"max_messages": 4, "keep_last": 3},
            ["u1", "u2"],
        ),
        (
            [call("x"), u("hi")],
            {"max_messages": 100, "keep_last": 2},
            ["hi"],
        ),
    ],
    ids=[
        "boundary-on-result-slides-left",
        "several-results-for-one-call",
        "group-entirely-summarised",
        "call-at-boundary-kept-with-result",
        "parallel-group-at-boundary",
        "boundary-inside-parallel-results",
        "keep_last-zero-with-group",
        "nothing-left-to-summarise",
        "orphan-call-dropped-before-threshold",
        "trailing-orphan-call-dropped",
        "partial-parallel-group-dropped",
        "orphans-dropped-below-threshold",
    ],
)
async def test_tool_call_groups_are_never_split(messages, options, expected):
    state, llm = await compress(messages, **options)

    assert labels(state.messages) == expected
    assert bool(llm.requests) is ("SUMMARY" in expected)


@pytest.mark.parametrize(
    ("messages", "options", "compressed"),
    [
        ([u("m1"), u("m2"), u("m3")], {"max_messages": 10}, None),
        (
            [u("c1"), u("c2"), u("kept1"), u("user_N")],
            {"max_messages": 4, "keep_last": 2},
            ["SUMMARY", "kept1", "user_N"],
        ),
        (
            [u("u0"), u("u1"), u("u2"), call("c1"), res("c1"), u("final")],
            {"max_messages": 6, "keep_last": 3},
            ["SUMMARY", "call", "result", "final"],
        ),
        (
            [
                Message(role="system", content="prior"),
                u("do it"),
                call("c1"),
                res("c1"),
            ],
            {"max_messages": 4, "keep_last": 2},
            ["SUMMARY", "call", "result"],
        ),
        (
            [
                Message(role="system", content="prior"),
                u("do it"),
                call("a", "b"),
                res("a"),
                res("b"),
            ],
            {"max_messages": 5, "keep_last": 3},
            ["SUMMARY", "call", "result", "result"],
        ),
    ],
    ids=[
        "no-compression",
        "new-question",
        "question-after-tools",
        "tool-result",
        "parallel-tool-results",
    ],
)
async def test_the_whole_compressed_conversation_is_kept_for_the_transport(
    messages, options, compressed
):
    state, _ = await compress(messages, **options)
    assert labels(state.compression_context) == compressed

    state.add_message(u("later"))
    assert labels(state.compression_context) == compressed


@pytest.mark.parametrize("count_reasoning", [False, True])
async def test_reasoning_counts_towards_the_ratio_only_when_asked(count_reasoning):
    thoughtful = Message(role="assistant", content="a", reasoning="r" * 4_000)
    state, llm = await compress(
        [thoughtful, u("m2"), thoughtful],
        max_token_ratio=0.5,
        context_window=1_000,
        keep_last=1,
        count_reasoning=count_reasoning,
    )

    assert bool(llm.requests) is count_reasoning
    assert state.messages[-1] is thoughtful
    if count_reasoning:
        assert llm.requests[0].contents[0].endswith("\n\nassistant: a\nuser: m2")


async def test_keep_first_keeps_the_task_out_of_the_summary():
    state, llm = await compress(
        [u("task"), u("m2"), u("m3"), u("m4"), u("m5")],
        max_messages=5,
        keep_last=2,
        keep_first=1,
    )

    assert labels(state.messages) == ["task+SUMMARY", "m4", "m5"]
    assert llm.requests[0].contents[0].endswith("\n\nuser: m2\nuser: m3")


@pytest.mark.parametrize(
    ("messages", "options", "expected"),
    [
        (
            [u("task"), call("c1"), res("c1"), u("u2"), u("u3"), u("u4")],
            {"max_messages": 6, "keep_last": 2, "keep_first": 2},
            ["task", "call", "result", "SUMMARY", "u3", "u4"],
        ),
        (
            [u("task"), call("a", "b"), res("a"), res("b"), u("u2"), u("u3"), u("u4")],
            {"max_messages": 7, "keep_last": 2, "keep_first": 3},
            ["task", "call", "result", "result", "SUMMARY", "u3", "u4"],
        ),
        (
            [u("task"), u("u2"), u("u3"), u("u4")],
            {"max_messages": 4, "keep_last": 2, "keep_first": 2},
            ["task", "u2", "u3", "u4"],
        ),
        (
            [u("task"), call("c1"), res("c1"), u("u2")],
            {"max_messages": 4, "keep_last": 2, "keep_first": 2},
            ["task", "call", "result", "u2"],
        ),
        (
            [u("task"), u("u2"), u("u3")],
            {"max_messages": 3, "keep_last": 0, "keep_first": 1},
            ["task+SUMMARY"],
        ),
    ],
    ids=[
        "head-takes-the-results-of-its-call",
        "head-inside-parallel-results",
        "head-and-tail-meet",
        "head-and-tail-overlap-on-a-group",
        "keep_last-zero-keeps-the-head",
    ],
)
async def test_the_kept_head_never_splits_a_group(messages, options, expected):
    state, llm = await compress(messages, **options)

    assert labels(state.messages) == expected
    assert bool(llm.requests) is any("SUMMARY" in label for label in expected)


def test_keep_first_cannot_be_negative():
    with pytest.raises(ValidationError, match="keep_first"):
        HistoryCompressionHook(llm=ScriptedLLM(), max_messages=5, keep_first=-1)


@pytest.mark.parametrize(
    ("keep_first", "keep_last"),
    [(f, k) for f in range(4) for k in range(1, 5) if f + k <= 5],
)
async def test_an_alternating_conversation_still_alternates_after_compression(
    keep_first, keep_last
):
    reply = Message(role="assistant", content="a")
    state, llm = await compress(
        [u("u1"), reply, u("u2"), reply, u("u3"), reply, u("u4")],
        max_messages=7,
        keep_last=keep_last,
        keep_first=keep_first,
    )

    assert llm.requests
    roles = [m.role for m in state.messages]
    assert roles == (["user", "assistant"] * 4)[: len(roles)]
    assert len(roles) > keep_last


async def test_the_task_of_a_tool_loop_is_not_followed_by_a_user_message():
    state, _ = await compress(
        [u("task"), call("c1"), res("c1"), call("c2"), res("c2")],
        max_messages=5,
        keep_last=2,
        keep_first=1,
    )

    assert labels(state.messages) == ["task+SUMMARY", "call", "result"]


async def test_a_lone_reply_between_the_task_and_a_user_message_is_kept():
    reply = Message(role="assistant", content="a")
    state, llm = await compress(
        [u("task"), reply, u("u2")], max_messages=3, keep_last=1, keep_first=1
    )

    assert not llm.requests
    assert labels(state.messages) == ["task", "a", "u2"]


async def test_the_summary_in_the_task_is_replaced_by_the_next_one():
    task = u(f"task\n\n{_SUMMARY_PREFIX}old")
    state, llm = await compress(
        [task, call("c1"), res("c1"), call("c2"), res("c2")],
        max_messages=5,
        keep_last=2,
        keep_first=1,
    )

    assert labels(state.messages) == ["task+SUMMARY", "call", "result"]
    assert (
        llm.requests[0]
        .contents[0]
        .endswith(
            f"\n\nuser: {_SUMMARY_PREFIX}old\nassistant: [tool calls]: t({{}})\ntool [t]: r"
        )
    )
    assert task.content == f"task\n\n{_SUMMARY_PREFIX}old"


async def test_a_system_summary_of_an_old_checkpoint_becomes_a_user_message():
    old = Message(role="system", content=f"{_SUMMARY_PREFIX}S")
    state, llm = await compress([old, u("m1")], max_messages=10)

    assert not llm.requests
    assert state.messages == [u(f"{_SUMMARY_PREFIX}S"), u("m1")]


async def test_other_system_messages_keep_their_role():
    prior = Message(role="system", content="prior")
    state, _ = await compress([prior, u("m1")], max_messages=10)

    assert state.messages == [prior, u("m1")]
