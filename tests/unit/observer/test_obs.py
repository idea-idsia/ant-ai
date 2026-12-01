from __future__ import annotations

import asyncio

import pytest

from ant_ai.observer.obs import ObservabilitySingleton
from tests.unit.observer.support import RecordingSink


@pytest.fixture
def fresh_obs() -> ObservabilitySingleton:
    return ObservabilitySingleton()


@pytest.fixture
def sink(fresh_obs: ObservabilitySingleton) -> RecordingSink:
    sink = RecordingSink()
    fresh_obs.configure(sink)
    return sink


async def test_without_a_sink_everything_is_a_noop(fresh_obs: ObservabilitySingleton):
    await fresh_obs.event("any.event", foo="bar")
    await fresh_obs.exception("any.error", ValueError("oops"))
    async with fresh_obs.span("test_span") as span:
        span.update(output="x")
    assert fresh_obs.propagation_headers() == {}
    with fresh_obs.attach_propagation_context({"traceparent": "x"}):
        pass


async def test_bound_fields_reach_events_exceptions_and_spans(fresh_obs, sink):
    error = ValueError("oops")
    with fresh_obs.bind(session_id="s1", agent="a"):
        await fresh_obs.event("step.start", agent="override")
        await fresh_obs.exception("step.error", error)
        async with fresh_obs.span("llm", model="m"):
            pass

    assert sink.calls == [
        ("event", "step.start", {"session_id": "s1", "agent": "override"}),
        ("exception", "step.error", error, {"session_id": "s1", "agent": "a"}),
        ("span", "llm", {"session_id": "s1", "agent": "a", "model": "m"}),
    ]


async def test_nested_bind_restores_the_outer_fields_on_exit(fresh_obs, sink):
    with fresh_obs.bind(outer="o"):
        with fresh_obs.bind(inner="i"):
            await fresh_obs.event("inside")
        await fresh_obs.event("outside")
    await fresh_obs.event("unbound")

    assert [fields for _, _, fields in sink.calls] == [
        {"outer": "o", "inner": "i"},
        {"outer": "o"},
        {},
    ]


async def test_sink_failures_never_reach_the_caller(fresh_obs: ObservabilitySingleton):
    class Broken(RecordingSink):
        def propagation_headers(self):
            raise RuntimeError("broken")

        def attach_propagation_context(self, headers):
            raise RuntimeError("broken")

    fresh_obs.configure(Broken(fail=True))
    await fresh_obs.event("any.event")
    await fresh_obs.exception("any.error", ValueError("oops"))
    assert fresh_obs.propagation_headers() == {}
    with fresh_obs.attach_propagation_context({}):
        pass


async def test_bind_can_be_left_from_another_task(fresh_obs, sink):
    """A stream holding a binding may be closed by another task (A2A cancel, GC finalizer)."""

    async def stream():
        with fresh_obs.bind(agent_name="a"):
            yield 1
            yield 2

    async def close_elsewhere() -> None:
        await gen.aclose()
        await fresh_obs.event("after_close")

    gen = stream()
    assert await anext(gen) == 1
    await asyncio.create_task(close_elsewhere())

    assert sink.calls == [("event", "after_close", {})]
    with pytest.raises(StopAsyncIteration):
        await anext(gen)
