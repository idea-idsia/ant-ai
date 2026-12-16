from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import pytest
from pydantic import BaseModel

from ant_ai.core.events import ClarificationNeededEvent, HandoffEvent, ToolResultEvent
from ant_ai.core.message import Message, ToolCallMessage
from ant_ai.core.result import (
    ClarificationNeededOutput,
    HandoffOutput,
    StepResult,
    TransitionAction,
)
from ant_ai.core.types import InvocationContext, State
from ant_ai.observer import obs
from ant_ai.steps.tool_step import ToolStep
from ant_ai.tools import ToolError
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import Tool, current_tool_call, tool
from tests.fakes import tool_call


class Point(BaseModel):
    x: int


@tool
def echo(a: int = 0, b: bool = False) -> dict:
    return {"a": a, "b": b}


@tool
def point() -> Point:
    return Point(x=1)


@tool
def listing() -> list:
    return [1, 2, 3]


@tool
def number() -> int:
    return 42


@tool
def text() -> str:
    return "Error: this string is a legitimate result, not a failure"


@tool
def boom() -> str:
    raise RuntimeError("kaboom")


@tool
def nope() -> str:
    raise ToolError("file not found: x.txt")


def ask(name: str = "ask", question: str = "Which file?") -> Tool:
    @tool(name=name)
    def asking() -> ClarificationNeededOutput:
        return ClarificationNeededOutput(question=question)

    return asking


def hand(target: str) -> Tool:
    @tool(name=f"transfer_to_{target}")
    def handing(note: str = "") -> HandoffOutput:
        return HandoffOutput(target=target, note=note)

    return handing


async def run(
    tools: list[Tool], *calls: tuple, ctx: InvocationContext | None = None
) -> tuple[list, StepResult]:
    step = ToolStep(registry=ToolRegistry(tools=tools))
    state = State(messages=[ToolCallMessage(tool_calls=[tool_call(*c) for c in calls])])
    items = [i async for i in step.run(state, ctx)]
    assert isinstance(items[-1], StepResult)
    return items[:-1], items[-1]


@pytest.mark.parametrize(
    ("name", "arguments", "content", "is_error"),
    [
        ("echo", '{"a": 1, "b": true}', '{"a": 1, "b": true}', False),
        ("echo", "", '{"a": 0, "b": false}', False),
        ("point", "{}", '{"x":1}', False),
        ("listing", "{}", "[1, 2, 3]", False),
        ("number", "{}", "42", False),
        (
            "text",
            "{}",
            "Error: this string is a legitimate result, not a failure",
            False,
        ),
        ("boom", "{}", "ERROR: kaboom", True),
        ("nope", "{}", "ERROR: file not found: x.txt", True),
        ("missing", "{}", "ERROR: Tool 'missing' not found in registry.", True),
        (
            "echo",
            "not json",
            "ERROR: Could not parse arguments for tool 'echo' as JSON: 'not json'",
            True,
        ),
        (
            "echo",
            "[1]",
            "ERROR: Could not parse arguments for tool 'echo' as JSON: '[1]'",
            True,
        ),
    ],
    ids=[
        "json-args",
        "empty-args",
        "pydantic-result",
        "list-result",
        "int-result",
        "error-looking-string-is-not-an-error",
        "exception",
        "tool-error",
        "missing-tool",
        "invalid-json-args",
        "non-object-args",
    ],
)
async def test_each_call_is_answered_with_its_result(
    name: str, arguments: str, content: str, is_error: bool
):
    tools = [echo, point, listing, number, text, boom, nope]

    events, result = await run(tools, (name, arguments, "c1"))

    expected = {
        "tool_call_id": "c1",
        "name": name,
        "content": content,
        "is_error": is_error,
    }
    assert [e.model_dump(include=set(expected)) for e in events] == [expected]
    assert all(isinstance(e, ToolResultEvent) for e in events)
    assert result.output.results == (expected,)
    assert (result.transition.action, result.transition.next_step) == (
        TransitionAction.CONTINUE,
        "llm",
    )


async def test_calls_run_concurrently_and_report_in_completion_order():
    c2_done, c3_done = asyncio.Event(), asyncio.Event()

    @tool
    async def first() -> str:
        await c2_done.wait()
        return "1"

    @tool
    async def second() -> str:
        await c3_done.wait()
        c2_done.set()
        return "2"

    @tool
    async def third() -> str:
        c3_done.set()
        return "3"

    events, result = await asyncio.wait_for(
        run(
            [first, second, third],
            ("first", "{}", "c1"),
            ("second", "{}", "c2"),
            ("third", "{}", "c3"),
        ),
        timeout=1,
    )

    assert [e.tool_call_id for e in events] == ["c3", "c2", "c1"]
    assert [r["content"] for r in result.output.results] == ["3", "2", "1"]


async def test_cancelling_the_step_cancels_in_flight_tools():
    started = asyncio.Event()
    outcome = {"cancelled": False, "finished": False}

    @tool
    async def slow() -> str:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            outcome["cancelled"] = True
            raise
        outcome["finished"] = True
        return "done"

    task = asyncio.create_task(run([slow], ("slow", "{}", "c1")))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)

    assert outcome == {"cancelled": True, "finished": False}


async def test_a_tool_gets_the_ctx_only_if_it_asks_for_it_and_sees_its_call():
    @tool
    async def whoami(ctx: InvocationContext | None = None) -> str:
        call = current_tool_call.get()
        return f"{ctx.session_id if ctx else None} {call.id if call else None}"

    @tool
    def plain(query: str) -> str:
        return query

    ctx = InvocationContext(session_id="s1", user_id="alice")

    _, result = await run(
        [whoami, plain],
        ("whoami", "{}", "c1"),
        ("plain", '{"query": "hi"}', "c2"),
        ctx=ctx,
    )

    assert sorted(r["content"] for r in result.output.results) == ["hi", "s1 c1"]
    assert current_tool_call.get() is None


async def test_the_tool_span_records_the_arguments_but_not_the_ctx():
    spans: list[tuple[str, dict]] = []

    class Sink:
        async def event(self, name, **fields): ...

        async def exception(self, name, error, **fields): ...

        @asynccontextmanager
        async def span(self, name: str, **attrs: Any):
            spans.append((name, attrs))

            class Span:
                def update(self, **fields):
                    attrs.update(fields)

            yield Span()

    @tool
    def lookup(query: str, ctx: InvocationContext | None = None) -> str:
        return query.upper()

    obs.configure(Sink())
    try:
        await run(
            [lookup],
            ("lookup", '{"query": "hi"}', "c1"),
            ctx=InvocationContext(session_id="s1"),
        )
    finally:
        obs.configure(None)

    [(name, attrs)] = spans
    assert name == "lookup"
    assert {k: attrs[k] for k in ("as_type", "input", "metadata", "output")} == {
        "as_type": "tool",
        "input": {"query": "hi"},
        "metadata": {"tool_call_id": "c1"},
        "output": "HI",
    }


async def test_a_clarifying_call_is_answered_with_its_question_and_ends_the_step():
    @tool
    def ok() -> str:
        return "fine"

    events, result = await run(
        [ask("ask_a", "A?"), ask("ask_b", "B?"), ok],
        ("ask_a", "{}", "c1"),
        ("ok", "{}", "c2"),
        ("ask_b", "{}", "c3"),
    )

    questions = [e for e in events if isinstance(e, ClarificationNeededEvent)]
    assert sorted((e.content, e.metadata["tool_call_id"]) for e in questions) == [
        ("A?", "c1"),
        ("B?", "c3"),
    ]
    answered = {r["tool_call_id"]: r for r in result.output.results}
    assert answered == {
        "c1": {
            "tool_call_id": "c1",
            "name": "ask_a",
            "content": "A?",
            "is_error": False,
        },
        "c2": {
            "tool_call_id": "c2",
            "name": "ok",
            "content": "fine",
            "is_error": False,
        },
        "c3": {
            "tool_call_id": "c3",
            "name": "ask_b",
            "content": "B?",
            "is_error": False,
        },
    }
    tool_events = {
        e.tool_call_id: e.content for e in events if isinstance(e, ToolResultEvent)
    }
    assert tool_events == {"c1": "A?", "c2": "fine", "c3": "B?"}
    assert result.transition.action == TransitionAction.END


async def test_a_handoff_is_answered_with_the_transfer_and_ends_the_step():
    @tool
    def ok() -> str:
        return "fine"

    events, result = await run(
        [hand("billing"), ok],
        ("transfer_to_billing", '{"note": "wants a refund"}', "c1"),
        ("ok", "{}", "c2"),
    )

    (handoff,) = [e for e in events if isinstance(e, HandoffEvent)]
    assert (handoff.target, handoff.content, handoff.metadata) == (
        "billing",
        "wants a refund",
        {"tool_call_id": "c1", "name": "transfer_to_billing"},
    )
    # The transfer is answered last, after every other call of the step.
    assert [r["tool_call_id"] for r in result.output.results] == ["c2", "c1"]
    assert result.output.results[-1] == {
        "tool_call_id": "c1",
        "name": "transfer_to_billing",
        "content": "Transferred to billing. Note: wants a refund",
        "is_error": False,
        "metadata": {"handoff": "billing", "note": "wants a refund"},
    }
    assert result.transition.action == TransitionAction.END


@pytest.mark.parametrize(
    ("tools", "calls", "reason"),
    [
        (
            [hand("billing"), hand("tech")],
            [("transfer_to_billing", "{}", "c1"), ("transfer_to_tech", "{}", "c2")],
            "hand off to one agent at a time",
        ),
        (
            [hand("billing"), ask()],
            [("transfer_to_billing", "{}", "c1"), ("ask", "{}", "c2")],
            "this step also asks the user a question",
        ),
    ],
    ids=["two-handoffs", "handoff-and-question"],
)
async def test_a_handoff_that_cannot_happen_is_refused_as_an_error(
    tools, calls, reason
):
    events, result = await run(tools, *calls)

    assert not any(isinstance(e, HandoffEvent) for e in events)
    # Every call is answered, so the transcript stays well-formed.
    assert {r["tool_call_id"] for r in result.output.results} == {"c1", "c2"}
    refused = [r for r in result.output.results if r["name"].startswith("transfer_to_")]
    assert refused
    for r in refused:
        assert r["content"].startswith("ERROR: Not handed off: ")
        assert reason in r["content"]
        assert r["is_error"] and "metadata" not in r
    asked = any(name == "ask" for name, _, _ in calls)
    assert result.transition.action == (
        TransitionAction.END if asked else TransitionAction.CONTINUE
    )


async def test_the_step_needs_a_tool_call_message_last():
    step = ToolStep(registry=ToolRegistry())
    state = State(messages=[Message(role="user", content="hi")])

    with pytest.raises(TypeError, match="expects last message to be ToolCallMessage"):
        [i async for i in step.run(state, None)]
