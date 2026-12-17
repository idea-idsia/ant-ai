from __future__ import annotations

from contextlib import contextmanager

import pytest

from ant_ai.core.response import TokenUsage
from ant_ai.observer import obs
from ant_ai.observer.integrations.langfuse import LangfuseSink
from tests.unit.observer.support import FakeLangfuse


@pytest.fixture
def lf() -> FakeLangfuse:
    lf = FakeLangfuse()
    obs.configure(LangfuseSink(langfuse=lf))
    return lf


def tree(lf: FakeLangfuse) -> list[tuple[str, str, dict]]:
    return [(o.as_type, o.name, o.start) for o in lf.observations]


async def _start(**fields) -> None:
    await obs.event("workflow.start", session_id="s1", agent_name="a", **fields)


async def test_workflow_run_records_one_trace_with_node_spans(lf: FakeLangfuse):
    await _start(start_at="START", max_steps=10, input="hello")
    await obs.event("node.start", node="planner", run_step=1)
    await obs.event("node.end", node="planner", run_step=1)
    await obs.event("node.edge.static", src="planner", dst="router")
    await obs.event("node.start", node="router", run_step=1, input="planner")
    await obs.event("node.end", node="router", run_step=1, output="END")
    await obs.event("workflow.end", output="4", steps=3, finish_reason="done")

    assert tree(lf) == [
        (
            "agent",
            "a",
            {"input": "hello", "metadata": {"start_at": "START", "max_steps": 10}},
        ),
        ("span", "planner", {"metadata": {"run_step": 1}}),
        ("span", "router", {"input": "planner", "metadata": {"run_step": 1}}),
    ]
    assert lf["planner"].updates == []
    assert lf["router"].updates == [{"output": "END"}]
    assert lf["a"].updates == [
        {"output": "4", "metadata": {"steps": 3, "finish_reason": "done"}}
    ]
    assert all(o.ended for o in lf.observations)
    assert lf.flushes == 1


@pytest.mark.parametrize(
    ("event", "fields", "root_updates"),
    [
        ("workflow.end", {"output": "done"}, [{"output": "done"}]),
        ("workflow.end", {"steps": 3}, [{"metadata": {"steps": 3}}]),
        ("workflow.end", {}, []),
        ("workflow.max_steps", {"max_steps": 10}, [{"metadata": {"max_steps": 10}}]),
    ],
    ids=["output", "metadata-only", "nothing", "max-steps"],
)
async def test_end_of_run_closes_open_spans_and_flushes(
    lf, event, fields, root_updates
):
    await _start()
    await obs.event("node.start", node="planner", run_step=1)
    await obs.event(event, **fields)

    assert lf["a"].updates == root_updates
    assert [o.ended for o in lf.observations] == [True, True]
    assert lf.flushes == 1


async def test_fatal_node_error_marks_node_and_trace_and_ends_the_run(lf: FakeLangfuse):
    await _start()
    await obs.event("node.start", node="B", run_step=1)
    await obs.exception("node.error", ValueError("boom"), node="B", run_step=1)

    error = {
        "level": "ERROR",
        "status_message": "boom",
        "metadata": {"error_type": "ValueError"},
    }
    assert lf["B"].updates == [error]
    assert lf["a"].updates == [error]
    assert [o.ended for o in lf.observations] == [True, True]
    assert lf.flushes == 1


async def test_step_error_annotates_the_current_node_only(lf: FakeLangfuse):
    await _start()
    await obs.event("node.start", node="planner", run_step=1)
    await obs.exception(
        "step.error", RuntimeError("bad step"), node="planner", run_step=1
    )

    assert lf["planner"].updates == [
        {
            "level": "ERROR",
            "status_message": "step.error: bad step",
            "metadata": {"error_type": "RuntimeError"},
        }
    ]
    assert lf["a"].updates == []
    assert [o.ended for o in lf.observations] == [False, False]


@pytest.mark.parametrize(
    ("name", "attrs", "as_type", "start"),
    [
        (
            "llm",
            {"input": "prompt", "model": "gpt", "messages": 5},
            "generation",
            {"input": "prompt", "model": "gpt", "metadata": {"messages": 5}},
        ),
        (
            "tool",
            {"input": "cats", "tool_name": "search"},
            "tool",
            {"input": "cats", "metadata": {"tool_name": "search"}},
        ),
        (
            "web_search",
            {"as_type": "tool", "metadata": {"id": "t1"}},
            "tool",
            {"metadata": {"id": "t1"}},
        ),
        ("router", {"metadata": {}, "extra": None}, "span", {}),
    ],
    ids=["llm-is-generation", "tool", "explicit-as_type", "other-is-span"],
)
async def test_span_creates_a_typed_observation(lf, name, attrs, as_type, start):
    await _start()
    async with obs.span(name, **attrs) as span:
        span.update(output="out")

    observation = lf.observations[-1]
    assert (observation.as_type, observation.name, observation.start) == (
        as_type,
        name,
        start,
    )
    assert observation.updates == [{"output": "out"}]
    assert observation.ended


async def test_invocation_spans_open_no_observation_of_their_own(lf: FakeLangfuse):
    async with obs.span("a", as_type="invoke_agent") as span:
        span.update(output="hi")

    assert lf.observations == []


async def test_token_usage_is_recorded_as_usage_details(lf: FakeLangfuse):
    async with obs.span("llm") as span:
        span.update(output="hi", usage=TokenUsage(input_tokens=5, output_tokens=7))

    [generation] = lf.observations
    assert generation.updates == [
        {"output": "hi", "usage_details": {"input": 5, "output": 7}}
    ]


async def test_failing_span_is_marked_as_error_and_reraises(lf: FakeLangfuse):
    with pytest.raises(RuntimeError, match="llm failed"):
        async with obs.span("llm", input="prompt"):
            raise RuntimeError("llm failed")

    [generation] = lf.observations
    assert generation.updates == [{"level": "ERROR", "status_message": "llm failed"}]
    assert generation.ended


async def test_a_new_run_closes_the_previous_one(lf: FakeLangfuse):
    await _start()
    await obs.event("node.start", node="planner", run_step=1)
    await obs.event("workflow.start", session_id="s2", agent_name="b")

    assert [(o.name, o.ended) for o in lf.observations] == [
        ("a", True),
        ("planner", True),
        ("b", False),
    ]


async def test_trace_attributes_are_propagated_for_the_whole_run(lf, monkeypatch):
    propagated: list[tuple[str, dict]] = []

    @contextmanager
    def record(**attributes):
        propagated.append(("open", attributes))
        yield
        propagated.append(("close", {}))

    monkeypatch.setattr(
        "ant_ai.observer.integrations.langfuse.propagate_attributes", record
    )
    sink = LangfuseSink(langfuse=lf)
    await sink.event(
        "workflow.start", agent_name="a", session_id="s1", user_id="u1", tags=["t"]
    )
    assert sink.last_trace_id == "trace-a"
    await sink.event("workflow.end")

    assert propagated == [
        (
            "open",
            {
                "trace_name": "a",
                "user_id": "u1",
                "session_id": "s1",
                "version": None,
                "tags": ["t"],
            },
        ),
        ("close", {}),
    ]


async def test_sdk_failures_never_reach_the_workflow():
    class Broken(FakeLangfuse):
        def start_as_current_observation(self, **_):
            raise RuntimeError("langfuse down")

    sink = LangfuseSink(langfuse=Broken())
    await sink.event("workflow.start", agent_name="a")
    await sink.exception("node.error", ValueError("x"), run_step=1)
