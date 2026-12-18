from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from ant_ai.core.events import (
    ContentDeltaEvent,
    FinalAnswerEvent,
    ReasoningEvent,
    ToolCallingEvent,
)
from ant_ai.core.message import Message, MessageChunk
from ant_ai.core.response import ChatLLMStreamChunk, TokenUsage
from ant_ai.core.result import StepResult, TransitionAction
from ant_ai.core.types import InvocationContext, State
from ant_ai.observer import obs
from ant_ai.steps.llm_step import LLMStep
from tests.fakes import ScriptedLLM, answer, call, tool_call
from tests.unit.observer.support import RecordingSink

SYSTEM = Message(role="system", content="sys")
TOOLS = [{"type": "function", "function": {"name": "my_tool", "parameters": {}}}]


class ChunkedLLM(ScriptedLLM):
    """Streams the given chunks; `ainvoke` still answers from the script."""

    def __init__(self, chunks: list[ChatLLMStreamChunk], *replies) -> None:
        super().__init__(*replies)
        self.chunks = chunks

    def stream(self, messages, *, ctx=None, tools=None, response_format=None):
        async def gen() -> AsyncIterator[ChatLLMStreamChunk]:
            for chunk in self.chunks:
                yield chunk

        return gen()


def text(delta: str = "", reasoning: str | None = None) -> ChatLLMStreamChunk:
    return ChatLLMStreamChunk(
        delta=MessageChunk(role="assistant", delta=delta), reasoning_delta=reasoning
    )


def fragment(index: int, call_id: str | None, name: str | None, args: str):
    return ChatLLMStreamChunk(
        delta=MessageChunk(role="assistant", delta=""),
        tool_calls={"index": index, "id": call_id, "name": name, "arguments": args},
    )


def state() -> State:
    return State(messages=[Message(role="user", content="What is 2+2?")])


async def items(step: LLMStep, streamed: bool = False, ctx=None) -> list:
    gen = step.stream(state(), ctx) if streamed else step.run(state(), ctx)
    return [i async for i in gen]


async def test_run_sends_the_system_message_history_and_tools():
    llm = ScriptedLLM("4")
    ctx = InvocationContext(session_id="s1")

    await items(
        LLMStep(llm=llm, system_message=SYSTEM, serialized_tools=TOOLS), ctx=ctx
    )

    [request] = llm.requests
    assert request.contents == ["sys", "What is 2+2?"]
    assert (request.tool_names, request.ctx) == (["my_tool"], ctx)


async def test_run_without_tools_sends_none():
    llm = ScriptedLLM("4")

    await items(LLMStep(llm=llm, system_message=SYSTEM))

    assert llm.requests[0].tools is None


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
async def test_a_text_reply_is_a_final_answer_that_ends_the_loop(streamed: bool):
    step = LLMStep(llm=ScriptedLLM("Hello world"), system_message=SYSTEM)

    out = await items(step, streamed)

    final = next(i for i in out if isinstance(i, FinalAnswerEvent))
    result = out[-1]
    assert final.content == "Hello world"
    assert (result.output.raw, result.output.tool_calls) == ("Hello world", ())
    assert result.transition.action == TransitionAction.END


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
async def test_a_tool_call_reply_routes_to_the_tool_step(streamed: bool):
    step = LLMStep(llm=ScriptedLLM(call("my_tool", {"a": 1})), system_message=SYSTEM)

    out = await items(step, streamed)

    event = next(i for i in out if isinstance(i, ToolCallingEvent))
    result = out[-1]
    assert event.tool_calls == (tool_call("my_tool", {"a": 1}),)
    assert result.output.tool_calls == event.tool_calls
    assert (result.transition.action, result.transition.next_step) == (
        TransitionAction.CONTINUE,
        "tool",
    )


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
async def test_reasoning_is_reported_before_the_answer(streamed: bool):
    step = LLMStep(llm=ScriptedLLM(answer("4", reasoning="2+2")), system_message=SYSTEM)

    out = await items(step, streamed)

    whole = [type(i).__name__ for i in out if not isinstance(i, ContentDeltaEvent)]
    assert whole == ["ReasoningEvent", "FinalAnswerEvent", "StepResult"]
    assert next(i for i in out if isinstance(i, ReasoningEvent)).content == "2+2"


async def test_streaming_emits_deltas_before_the_final_answer_with_one_stream_id():
    chunks = [text(reasoning="thi"), text(reasoning="nk"), text("Hel"), text("lo ")]
    chunks.append(text("world"))
    step = LLMStep(llm=ChunkedLLM(chunks), system_message=SYSTEM)

    out = await items(step, streamed=True)

    deltas = [i for i in out if isinstance(i, ContentDeltaEvent)]
    assert [(d.target_kind, d.delta, d.is_first) for d in deltas] == [
        ("reasoning", "thi", True),
        ("reasoning", "nk", False),
        ("content", "Hel", True),
        ("content", "lo ", False),
        ("content", "world", False),
    ]
    assert [type(i).__name__ for i in out[len(deltas) :]] == [
        "ReasoningEvent",
        "FinalAnswerEvent",
        "StepResult",
    ]
    assert out[-2].content == out[-1].output.raw == "Hello world"
    assert out[-3].content == "think"
    assert {i.stream_id for i in out[:-1]} == {deltas[0].stream_id}


async def test_streaming_reassembles_tool_calls_from_fragments():
    chunks = [
        fragment(0, "call-0", "tool_a", '{"a"'),
        fragment(1, "call-1", "tool_b", "{"),
        fragment(0, None, None, ": 1}"),
        fragment(1, None, None, "}"),
    ]
    step = LLMStep(llm=ChunkedLLM(chunks), system_message=SYSTEM)

    out = await items(step, streamed=True)

    deltas = [i for i in out if isinstance(i, ContentDeltaEvent)]
    assert [
        (d.tool_call_index, d.tool_call_id, d.tool_call_name, d.delta, d.is_first)
        for d in deltas
    ] == [
        (0, "call-0", "tool_a", '{"a"', True),
        (1, "call-1", "tool_b", "{", True),
        (0, None, None, ": 1}", False),
        (1, None, None, "}", False),
    ]
    event = next(i for i in out if isinstance(i, ToolCallingEvent))
    assert event.tool_calls == (
        tool_call("tool_a", '{"a": 1}', "call-0"),
        tool_call("tool_b", "{}", "call-1"),
    )


async def test_streaming_splits_whole_calls_a_provider_sends_under_one_index():
    chunks = [
        fragment(0, "call-0", "tool_a", "{}"),
        fragment(0, "call-1", "tool_b", "{}"),
    ]
    step = LLMStep(llm=ChunkedLLM(chunks), system_message=SYSTEM)

    out = await items(step, streamed=True)

    assert [d.tool_call_index for d in out if isinstance(d, ContentDeltaEvent)] == [
        0,
        1,
    ]
    assert isinstance(out[-1], StepResult)
    assert out[-1].output.tool_calls == (
        tool_call("tool_a", "{}", "call-0"),
        tool_call("tool_b", "{}", "call-1"),
    )


class KnownWindowLLM(ScriptedLLM):
    context_window = 128_000


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
@pytest.mark.parametrize("backend", [KnownWindowLLM, ScriptedLLM])
async def test_tool_call_event_carries_usage_and_context_window(streamed, backend):
    response = call("my_tool")
    response.usage = TokenUsage(input_tokens=1200, output_tokens=30)
    llm = backend(response)

    out = await items(LLMStep(llm=llm, system_message=SYSTEM), streamed=streamed)

    event = next(i for i in out if isinstance(i, ToolCallingEvent))
    assert event.usage == TokenUsage(input_tokens=1200, output_tokens=30)
    assert event.usage.total_tokens == 1230
    assert event.context_window == llm.context_window


class StructuralLLM:
    """A backend that matches `ChatLLM` without inheriting from it."""

    model = "structural"
    api_key = None
    api_base = None

    def __init__(self, *replies) -> None:
        self._inner = ScriptedLLM(*replies)

    async def ainvoke(self, messages, **kwargs):
        return await self._inner.ainvoke(messages, **kwargs)

    def stream(self, messages, **kwargs):
        return self._inner.stream(messages, **kwargs)


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
async def test_a_backend_without_context_window_still_reports_usage(streamed):
    response = call("my_tool")
    response.usage = TokenUsage(input_tokens=1200, output_tokens=30)
    step = LLMStep(llm=StructuralLLM(response), system_message=SYSTEM)

    out = await items(step, streamed=streamed)

    event = next(i for i in out if isinstance(i, ToolCallingEvent))
    assert event.usage == TokenUsage(input_tokens=1200, output_tokens=30)
    assert event.context_window is None


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
async def test_the_generation_span_records_the_usage(streamed):
    reply = answer("hi", usage=TokenUsage(input_tokens=1200, output_tokens=30))
    sink = RecordingSink()
    obs.configure(sink)
    try:
        await items(
            LLMStep(llm=ScriptedLLM(reply), system_message=SYSTEM), streamed=streamed
        )
    finally:
        obs.configure(None)

    [fields] = [c[1] for c in sink.calls if c[0] == "update"]
    assert fields["usage"] == TokenUsage(input_tokens=1200, output_tokens=30)


async def test_without_reported_usage_the_event_has_none():
    step = LLMStep(llm=ScriptedLLM("hi"), system_message=SYSTEM)

    out = await items(step)

    assert next(i for i in out if isinstance(i, FinalAnswerEvent)).usage is None


async def test_a_streamed_answer_carries_the_usage_of_its_last_chunk():
    chunks = [
        text("Hello"),
        ChatLLMStreamChunk(
            delta=MessageChunk(role="assistant", delta=""),
            usage=TokenUsage(input_tokens=50, output_tokens=1),
        ),
    ]
    step = LLMStep(llm=ChunkedLLM(chunks), system_message=SYSTEM)

    out = await items(step, streamed=True)

    final = next(i for i in out if isinstance(i, FinalAnswerEvent))
    assert final.content == "Hello"
    assert final.usage == TokenUsage(input_tokens=50, output_tokens=1)
    assert [i.delta for i in out if isinstance(i, ContentDeltaEvent)] == ["Hello"]
