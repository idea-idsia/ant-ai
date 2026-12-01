from __future__ import annotations

import pytest
from opentelemetry import trace

from ant_ai.observer.composite import CompositeSink
from ant_ai.observer.integrations.langfuse import LangfuseSink
from ant_ai.observer.integrations.otel import OTelSink
from ant_ai.observer.obs import ObservabilitySingleton
from tests.unit.observer.support import FakeLangfuse


def _configured(sink) -> ObservabilitySingleton:
    singleton = ObservabilitySingleton()
    singleton.configure(sink)
    return singleton


@pytest.mark.parametrize(
    "make_sink",
    [
        lambda tracer: OTelSink(tracer),
        lambda tracer: LangfuseSink(langfuse=FakeLangfuse()),
        lambda tracer: CompositeSink(
            [OTelSink(tracer), LangfuseSink(langfuse=FakeLangfuse())]
        ),
        lambda tracer: _configured(OTelSink(tracer)),
    ],
    ids=["otel", "langfuse", "composite", "obs"],
)
def test_trace_context_round_trips_through_headers(tracer, make_sink):
    sink = make_sink(tracer)
    with tracer.start_as_current_span("caller") as caller:
        headers = sink.propagation_headers()
    caller_trace = caller.get_span_context().trace_id

    assert set(headers) == {"traceparent"}
    assert trace.get_current_span().get_span_context().trace_id != caller_trace
    with sink.attach_propagation_context(headers):
        assert trace.get_current_span().get_span_context().trace_id == caller_trace
    assert trace.get_current_span().get_span_context().trace_id != caller_trace
