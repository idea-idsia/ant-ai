from __future__ import annotations

from contextlib import asynccontextmanager

import pytest

from ant_ai.core.message import Message
from ant_ai.core.types import InvocationContext, State
from ant_ai.observer import obs
from ant_ai.workflow.workflow import END, START, Workflow
from tests.workflow_fixtures import NamedAgent, linear_workflow, noop

AGENT = NamedAgent()


class SpySink:
    def __init__(self):
        self.events: list[tuple[str, dict]] = []
        self.exceptions: list[tuple[str, Exception, dict]] = []

    async def event(self, name: str, **fields) -> None:
        self.events.append((name, fields))

    async def exception(self, name: str, error: Exception, **fields) -> None:
        self.exceptions.append((name, error, fields))

    @asynccontextmanager
    async def span(self, name: str, **attrs):
        yield

    def named(self, name: str) -> list[dict]:
        return [f for n, f in self.events if n == name]


@pytest.fixture(autouse=True)
def spy() -> SpySink:
    spy = SpySink()
    obs.configure(spy)
    yield spy
    obs.configure(None)


def _seed() -> State:
    return State(messages=[Message(role="user", content="seed")])


async def test_a_run_emits_start_node_edge_and_end_events_in_order(spy: SpySink):
    await linear_workflow().ainvoke(AGENT, state=_seed())

    assert [(n, f.get("node"), f.get("src"), f.get("dst")) for n, f in spy.events] == [
        ("workflow.start", None, None, None),
        ("node.edge.static", None, START, "A"),
        ("node.start", "A", None, None),
        ("node.end", "A", None, None),
        ("node.edge.static", None, "A", END),
        ("workflow.end", None, None, None),
    ]
    assert spy.named("workflow.end")[0]["output"] == "seed"


async def test_a_router_is_traced_as_a_node_and_an_edge(spy: SpySink):
    def my_router(agent, state, ctx):
        return END

    wf = Workflow().add_node("C", noop).add_edge(START, "C")
    wf.add_conditional_edge("C", my_router)

    await wf.ainvoke(AGENT, state=_seed())

    assert [(f["src"], f["dst"]) for f in spy.named("node.edge.router")] == [("C", END)]
    router_events = [
        (n, f.get("input"), f.get("output"))
        for n, f in spy.events
        if f.get("node") == "my_router"
    ]
    assert router_events == [("node.start", "C", None), ("node.end", None, END)]


async def test_a_failing_node_is_reported_with_its_name(spy: SpySink):
    async def failing(agent, state, ctx):
        raise ValueError("boom")

    wf = Workflow().add_node("B", failing).add_edge(START, "B").add_edge("B", END)

    with pytest.raises(ValueError, match="boom"):
        await wf.ainvoke(AGENT, state=_seed())

    [(name, error, fields)] = spy.exceptions
    assert (name, str(error), fields["node"]) == ("node.error", "boom", "B")


async def test_max_steps_is_reported(spy: SpySink):
    wf = Workflow(max_steps=3).add_node("A", noop).add_edge(START, "A")
    wf.add_conditional_edge("A", lambda a, s, c: "A")

    with pytest.raises(RuntimeError, match="Max steps exceeded"):
        await wf.ainvoke(AGENT, state=_seed())

    assert spy.named("workflow.max_steps")[0]["max_steps"] == 3


class TaggedContext(InvocationContext):
    tags: list[str] | None = None
    secret: str = "not-for-traces"

    def trace_attributes(self) -> dict:
        return {**super().trace_attributes(), "tags": self.tags}


@pytest.mark.parametrize(
    ("ctx", "expected", "absent"),
    [
        (None, {"session_id": None}, ["user_id"]),
        (
            InvocationContext(session_id="s1", user_id="u-42"),
            {"session_id": "s1", "user_id": "u-42"},
            [],
        ),
        (
            TaggedContext(session_id="s1", tags=["team:a"]),
            {"session_id": "s1", "tags": ["team:a"]},
            ["secret"],
        ),
    ],
    ids=["no-ctx", "session-and-user", "custom-trace-attributes"],
)
async def test_workflow_start_carries_the_trace_attributes_of_the_ctx(
    spy: SpySink, ctx, expected: dict, absent: list[str]
):
    await linear_workflow().ainvoke(AGENT, ctx=ctx, state=_seed())

    [start] = spy.named("workflow.start")
    assert {k: start[k] for k in expected} == expected
    assert start["start_at"] == START
    assert start["max_steps"] == 100
    assert not set(absent) & set(start)
    # Bound for the whole run: node events carry them too.
    assert {k: spy.named("node.start")[0][k] for k in expected} == expected
