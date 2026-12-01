from __future__ import annotations

import pytest

from ant_ai.observer.composite import CompositeSink
from tests.unit.observer.support import RecordingSink

ERROR = ValueError("oops")


@pytest.mark.parametrize(
    ("emit", "expected"),
    [
        (lambda c: c.event("test.event", x=1), ("event", "test.event", {"x": 1})),
        (
            lambda c: c.exception("test.error", ERROR, k="v"),
            ("exception", "test.error", ERROR, {"k": "v"}),
        ),
    ],
    ids=["event", "exception"],
)
async def test_fans_out_to_every_sink_despite_a_broken_one(emit, expected):
    first, second = RecordingSink("first"), RecordingSink("second")
    await emit(CompositeSink([first, RecordingSink(fail=True), second]))

    assert first.calls == second.calls == [expected]


async def test_span_opens_on_every_sink_and_updates_reach_each_despite_a_broken_one():
    first, broken, second = RecordingSink(), RecordingSink(fail=True), RecordingSink()

    async with CompositeSink([first, broken, second]).span("llm", model="m") as span:
        span.update(output="hello")

    expected = [("span", "llm", {"model": "m"}), ("update", {"output": "hello"})]
    assert first.calls == second.calls == expected
    assert broken.calls == [("span", "llm", {"model": "m"})]


async def test_without_sinks_spans_still_yield_an_updatable_handle():
    composite = CompositeSink([])
    await composite.event("e")
    async with composite.span("llm") as span:
        span.update(output="x")
    assert composite.propagation_headers() == {}
