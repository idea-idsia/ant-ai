from __future__ import annotations

import pytest
from loguru import logger

from ant_ai.core.events import ToolResultEvent
from ant_ai.core.message import ToolCallMessage
from ant_ai.core.types import State
from ant_ai.observer import obs
from ant_ai.observer.integrations.log import StructlogSink
from ant_ai.steps.tool_step import ToolStep
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import tool
from tests.fakes import call


@tool
def ping(host: str) -> str:
    """Ping a host."""
    return f"pong {host}"


@pytest.fixture
def records():
    records: list[dict] = []
    handler = logger.add(lambda m: records.append(m.record), level="DEBUG")
    yield records
    logger.remove(handler)


async def test_events_and_exceptions_become_log_lines(records):
    sink = StructlogSink()
    await sink.event("step.start", session_id="s1", step="llm")
    await sink.exception("step.error", ValueError("boom"), session_id="s1")

    assert [(r["level"].name, r["message"]) for r in records] == [
        ("INFO", "step.start"),
        ("ERROR", "step.error"),
    ]
    extra = records[0]["extra"]
    assert (extra["event"], extra["session_id"], extra["step"]) == (
        "step.start",
        "s1",
        "llm",
    )
    assert records[1]["extra"]["error_type"] == "ValueError"


async def test_tool_steps_run_with_the_sink_configured():
    obs.configure(StructlogSink())
    step = ToolStep(registry=ToolRegistry([ping]))
    state = State(
        messages=[ToolCallMessage(tool_calls=call("ping", {"host": "a"}).tool_calls)]
    )
    events = [e async for e in step.run(state, None) if isinstance(e, ToolResultEvent)]

    assert [(e.is_error, e.content) for e in events] == [(False, "pong a")]
