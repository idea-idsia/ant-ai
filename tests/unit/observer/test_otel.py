from __future__ import annotations

import pytest
from opentelemetry.trace import StatusCode

from ant_ai.core.response import TokenUsage
from ant_ai.observer.integrations.otel import OTelSink


async def test_span_records_its_attributes_and_updates(tracer, exporter):
    async with OTelSink(tracer).span("llm", model="gpt-4o") as span:
        span.update(output="hello", tool_calls=1, skipped=None)

    [recorded] = exporter.get_finished_spans()
    assert recorded.name == "llm"
    assert dict(recorded.attributes) == {
        "model": "gpt-4o",
        "output": "hello",
        "tool_calls": "1",
    }
    assert recorded.status.status_code is StatusCode.UNSET


async def test_token_usage_is_recorded_as_integers(tracer, exporter):
    async with OTelSink(tracer).span("llm") as span:
        span.update(usage=TokenUsage(input_tokens=5, output_tokens=7))

    [recorded] = exporter.get_finished_spans()
    assert dict(recorded.attributes) == {
        "gen_ai.usage.input_tokens": 5,
        "gen_ai.usage.output_tokens": 7,
    }


async def test_error_level_update_sets_the_span_status(tracer, exporter):
    async with OTelSink(tracer).span("tool") as span:
        span.update(level="ERROR", status_message="tool blew up")

    [recorded] = exporter.get_finished_spans()
    assert recorded.status.status_code is StatusCode.ERROR
    assert recorded.status.description == "tool blew up"


async def test_failing_span_records_the_exception_and_reraises(tracer, exporter):
    with pytest.raises(ValueError, match="boom"):
        async with OTelSink(tracer).span("llm"):
            raise ValueError("boom")

    [recorded] = exporter.get_finished_spans()
    assert recorded.status.status_code is StatusCode.ERROR
    assert recorded.status.description.endswith("boom")
    assert {e.name for e in recorded.events} == {"exception"}


async def test_update_never_raises_into_the_run(tracer, exporter):
    class Unprintable:
        def __str__(self) -> str:
            raise RuntimeError("exporter down")

    async with OTelSink(tracer).span("llm") as span:
        span.update(output=Unprintable())

    assert len(exporter.get_finished_spans()) == 1


async def test_events_and_exceptions_annotate_the_current_span(tracer, exporter):
    sink = OTelSink(tracer)
    await sink.event("outside.any.span")
    await sink.exception("outside.any.span", ValueError("ignored"))

    with tracer.start_as_current_span("node"):
        await sink.event("step.start", step=1)
        await sink.exception("step.error", ValueError("bad step"))

    [node] = exporter.get_finished_spans()
    assert [(e.name, dict(e.attributes)) for e in node.events][0] == (
        "step.start",
        {"step": "1"},
    )
    assert [e.name for e in node.events] == ["step.start", "exception"]
    assert node.status.status_code is StatusCode.ERROR
    assert node.status.description == "bad step"
