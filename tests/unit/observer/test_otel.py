from __future__ import annotations

import asyncio
import gc

import pytest
from opentelemetry import trace
from opentelemetry.trace import SpanKind, StatusCode

from ant_ai.agent.agent import Agent
from ant_ai.core.events import ToolCallingEvent
from ant_ai.core.message import Message
from ant_ai.core.response import TokenUsage
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks import AgentHook
from ant_ai.observer import obs
from ant_ai.observer.integrations.otel import OTelSink
from ant_ai.tools import ToolError, tool
from ant_ai.workflow.workflow import END, START, Workflow
from tests.fakes import ScriptedLLM, answer, call

CTX = InvocationContext(session_id="s1")


@tool
def lookup(query: str) -> str:
    """Look something up."""
    if query == "bad":
        raise ValueError("no such page")
    return query.upper()


def question() -> State:
    return State(messages=[Message(role="user", content="private question")])


def agent(query: str = "cats", *hooks: AgentHook) -> Agent:
    llm = ScriptedLLM(
        call("lookup", {"query": query}),
        answer(
            "private reply",
            usage=TokenUsage(
                input_tokens=50,
                output_tokens=7,
                cache_read_tokens=40,
                reasoning_tokens=3,
            ),
        ),
    )
    llm.provider = "bedrock"
    return Agent(
        name="helper",
        system_prompt="sys",
        llm=llm,
        tools=[lookup],
        hooks=list(hooks),
    )


def workflow() -> Workflow:
    async def node(agent, state, ctx):
        async for event in agent.stream(state, ctx=ctx):
            yield event

    flow = Workflow()
    flow.add_node("ask", node)
    flow.add_edge(START, "ask")
    flow.add_edge("ask", END)
    return flow


async def drain(events) -> None:
    async for _ in events:
        pass


async def test_a_workflow_run_is_one_trace_of_nested_spans(tracer, exporter):
    obs.configure(OTelSink(tracer))

    await drain(workflow().stream(agent(), ctx=CTX, state=question()))

    spans = exporter.get_finished_spans()
    names = {s.context.span_id: s.name for s in spans}
    assert [
        (s.name, s.kind, names.get(s.parent and s.parent.span_id)) for s in spans
    ] == [
        ("chat scripted", SpanKind.CLIENT, "invoke_agent helper"),
        ("execute_tool lookup", SpanKind.INTERNAL, "invoke_agent helper"),
        ("chat scripted", SpanKind.CLIENT, "invoke_agent helper"),
        ("invoke_agent helper", SpanKind.INTERNAL, "invoke_workflow helper"),
        ("invoke_workflow helper", SpanKind.INTERNAL, None),
    ]
    assert len({s.context.trace_id for s in spans}) == 1
    roots = [s.attributes.get("gen_ai.agent.invocation.root") for s in spans]
    assert roots == [None, None, None, None, True]


async def test_spans_carry_the_genai_attributes(tracer, exporter):
    obs.configure(OTelSink(tracer))
    await drain(agent().stream(question(), ctx=CTX))

    _, tool_call, chat, _ = exporter.get_finished_spans()
    common = {"gen_ai.conversation.id": "s1", "gen_ai.agent.name": "helper"}
    assert dict(chat.attributes) == common | {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "aws.bedrock",
        "gen_ai.request.model": "scripted",
        "gen_ai.request.stream": True,
        "gen_ai.usage.input_tokens": 50,
        "gen_ai.usage.output_tokens": 7,
        "gen_ai.usage.cache_read.input_tokens": 40,
        "gen_ai.usage.reasoning.output_tokens": 3,
        "ant_ai.message_count": 3,
        "ant_ai.tool_count": 1,
        "ant_ai.has_response_format": False,
        "ant_ai.tool_call_count": 0,
    }
    assert dict(tool_call.attributes) == common | {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "lookup",
        "gen_ai.tool.type": "function",
        "gen_ai.tool.call.id": tool_call.attributes["gen_ai.tool.call.id"],
    }


async def test_no_content_is_exported_by_default(tracer, exporter, monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT", raising=False)
    obs.configure(OTelSink(tracer))
    await drain(workflow().stream(agent(), ctx=CTX, state=question()))

    exported = "".join(s.to_json() for s in exporter.get_finished_spans())
    assert "private" not in exported
    assert "cats" not in exported.lower()


@pytest.mark.parametrize("by", ["argument", "environment"])
async def test_content_is_exported_when_asked_for(tracer, exporter, monkeypatch, by):
    if by == "environment":
        monkeypatch.setenv(
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT", "span_and_event"
        )
        sink = OTelSink(tracer)
    else:
        sink = OTelSink(tracer, capture_content=True)
    obs.configure(sink)
    await drain(agent().stream(question(), ctx=CTX))

    first, tool_call, second, _ = (s.attributes for s in exporter.get_finished_spans())
    call_id = tool_call["gen_ai.tool.call.id"]
    request = {
        "type": "tool_call",
        "id": call_id,
        "name": "lookup",
        "arguments": {"query": "cats"},
    }
    assert plain(first["gen_ai.output.messages"]) == [
        {"role": "assistant", "parts": [request], "finish_reason": "tool_call"}
    ]
    assert plain(tool_call["gen_ai.tool.call.arguments"]) == {"query": "cats"}
    assert plain(tool_call["gen_ai.tool.call.result"]) == {"value": "CATS"}
    result = {"type": "tool_call_response", "id": call_id, "response": "CATS"}
    assert plain(second["gen_ai.input.messages"]) == [
        {"role": "system", "parts": [{"type": "text", "content": "sys"}]},
        {"role": "user", "parts": [{"type": "text", "content": "private question"}]},
        {"role": "assistant", "parts": [request]},
        {"role": "tool", "parts": [result]},
    ]
    assert plain(second["gen_ai.output.messages"]) == [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": "private reply"}],
            "finish_reason": "stop",
        }
    ]


def plain(value):
    """`value` with the immutable sequences and mappings of a span made plain."""
    if hasattr(value, "items"):
        return {k: plain(v) for k, v in value.items()}
    return [plain(v) for v in value] if isinstance(value, (tuple, list)) else value


async def test_a_failing_tool_is_recorded_once_with_its_error_type(tracer, exporter):
    obs.configure(OTelSink(tracer))
    await drain(agent("bad").stream(question(), ctx=CTX))

    _, tool_call, _, run = exporter.get_finished_spans()
    assert tool_call.attributes["error.type"] == "ValueError"
    assert tool_call.status.status_code is StatusCode.ERROR
    assert [e.name for e in tool_call.events] == ["exception"]
    assert run.status.status_code is StatusCode.UNSET


@pytest.mark.parametrize(
    ("error", "message"),
    [(ToolError("not allowed"), "not allowed"), (TimeoutError(), "TimeoutError")],
)
async def test_a_call_a_hook_refuses_has_no_tool_span_and_fails_no_other(
    tracer, exporter, error, message
):
    class Refuse(AgentHook):
        async def wrap_tool_call(self, call_next, call, ctx):
            raise error

    obs.configure(OTelSink(tracer))

    await drain(agent("cats", Refuse()).stream(question()))

    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == [
        "chat scripted",
        "chat scripted",
        "invoke_agent helper",
    ]
    assert all(s.status.status_code is not StatusCode.ERROR for s in spans)
    [refusal] = [e for e in spans[-1].events if e.name == "hook.error"]
    assert refusal.attributes["gen_ai.tool.call.id"] == "c1"
    assert refusal.attributes["ant_ai.error"] == message


async def test_a_failing_model_call_is_recorded_once_on_every_span(tracer, exporter):
    class Down(ScriptedLLM):
        def stream(self, *args, **kwargs):
            raise ConnectionError("down")

    obs.configure(OTelSink(tracer))
    broken = Agent(name="helper", system_prompt="sys", llm=Down())
    with pytest.raises(ConnectionError):
        await drain(broken.stream(question(), ctx=CTX))

    for span in exporter.get_finished_spans():
        assert span.attributes["error.type"] == "ConnectionError"
        assert [e.name for e in span.events].count("exception") == 1


async def test_abandoning_a_stream_ends_its_spans_and_restores_the_context(
    tracer, exporter
):
    obs.configure(OTelSink(tracer))
    events = agent().stream(question(), ctx=CTX)
    async for event in events:
        if isinstance(event, ToolCallingEvent):
            break
    await events.aclose()

    assert exporter.get_finished_spans()[-1].name == "invoke_agent helper"
    assert not trace.get_current_span().is_recording()


async def test_a_run_after_an_abandoned_stream_starts_its_own_trace(tracer, exporter):
    obs.configure(OTelSink(tracer))

    async def abandon() -> None:
        async for _ in agent().stream(question(), ctx=CTX):
            break

    await abandon()
    gc.collect()
    # asyncio closes the stream from tasks of its own, first the agent, then the model call.
    async with asyncio.timeout(5):
        while len(exporter.get_finished_spans()) < 2:
            await asyncio.sleep(0)
    exporter.clear()
    await drain(agent().stream(question(), ctx=CTX))

    run = exporter.get_finished_spans()[-1]
    assert run.parent is None
    assert run.attributes["gen_ai.agent.invocation.root"] is True


async def test_error_level_update_sets_the_span_status(tracer, exporter):
    async with OTelSink(tracer).span("custom", size=3) as span:
        span.update(level="ERROR", status_message="blew up")

    [recorded] = exporter.get_finished_spans()
    assert recorded.name == "custom"
    assert dict(recorded.attributes) == {"ant_ai.size": 3, "error.type": "_OTHER"}
    assert recorded.status.status_code is StatusCode.ERROR
    assert recorded.status.description == "blew up"


async def test_update_never_raises_into_the_run(tracer, exporter):
    class Unprintable:
        def __str__(self) -> str:
            raise RuntimeError("exporter down")

    async with OTelSink(tracer).span("llm") as span:
        span.update(size=Unprintable())

    assert len(exporter.get_finished_spans()) == 1


async def test_events_and_exceptions_annotate_the_current_span(tracer, exporter):
    sink = OTelSink(tracer)
    await sink.event("outside.any.span")
    await sink.exception("outside.any.span", ValueError("ignored"))

    with tracer.start_as_current_span("node"):
        await sink.event("step.start", step=1, input="private")
        await sink.exception("step.error", ValueError("bad step"))

    [node] = exporter.get_finished_spans()
    assert (node.events[0].name, dict(node.events[0].attributes)) == (
        "step.start",
        {"ant_ai.step": 1},
    )
    assert [e.name for e in node.events] == ["step.start", "exception"]
    assert node.status.status_code is StatusCode.ERROR
    assert node.status.description == "bad step"
