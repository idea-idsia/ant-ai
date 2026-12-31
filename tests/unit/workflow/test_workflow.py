from __future__ import annotations

from collections.abc import Callable

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.events import AgentEvent
from ant_ai.core.message import Message
from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.core.types import InvocationContext, State
from ant_ai.tools.tool import tool
from ant_ai.workflow.workflow import END, START, Workflow
from tests.fakes import ScriptedLLM, call, user_state
from tests.workflow_fixtures import NamedAgent, noop

AGENT = NamedAgent()


def _msg(content: str) -> Message:
    return Message(role="user", content=content)


def _seed(content: str = "seed") -> State:
    return State(messages=[_msg(content)])


def _ab() -> Workflow:
    return Workflow().add_node("A", noop).add_node("B", noop)


def _reply(text: str):
    """A node that appends `text` as the last message."""

    async def node(agent, state: State, ctx):
        state.messages.append(_msg(text))

    return node


class CountState(State):
    count: int = 0


async def _stream(wf: Workflow, **kwargs) -> list:
    return [e async for e in wf.stream(AGENT, **kwargs)]


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        (lambda w: w.add_node("START", noop), ValueError, "'START' is reserved"),
        (lambda w: w.add_node("end", noop), ValueError, "'end' is reserved"),
        (lambda w: w.add_node("A", noop), ValueError, "'A' already exists"),
        (lambda w: w.add_node("C", 123), TypeError, "must be callable"),
        (lambda w: w.add_edge("X", "A"), ValueError, "Unknown node 'X'"),
        (lambda w: w.add_edge("A", "X"), ValueError, "Unknown node 'X'"),
        (lambda w: w.add_edge(END, "A"), ValueError, "'END' cannot have an outgoing"),
        (lambda w: w.add_edge("A", START), ValueError, "Cannot route back to START"),
        (
            lambda w: w.add_edge("A", "B").add_edge("A", END),
            ValueError,
            "'A' already has an outgoing edge",
        ),
        (
            lambda w: w.add_edge("A", "B").add_conditional_edge("A", noop),
            ValueError,
            "Cannot mix static and conditional",
        ),
        (
            lambda w: w.add_conditional_edge("A", noop).add_edge("A", "B"),
            ValueError,
            "Cannot mix static and conditional",
        ),
        (
            lambda w: w.add_conditional_edge("A", 123),
            TypeError,
            "Router must be callable",
        ),
    ],
    ids=[
        "reserved-start",
        "reserved-end-any-case",
        "duplicate-node",
        "non-callable-node",
        "edge-from-unknown",
        "edge-to-unknown",
        "edge-from-end",
        "edge-to-start",
        "two-outgoing-edges",
        "router-after-edge",
        "edge-after-router",
        "non-callable-router",
    ],
)
def test_building_an_invalid_graph_is_refused(
    build: Callable[[Workflow], Workflow], error: type[Exception], match: str
):
    with pytest.raises(error, match=match):
        build(_ab())


@pytest.mark.parametrize(
    "build",
    [
        lambda w: w.add_edge(START, "A").add_edge("A", "B").add_edge("B", END),
        lambda w: (
            w.add_edge(START, "A").add_conditional_edge("A", noop).add_edge("B", END)
        ),
    ],
    ids=["static", "router-may-reach-every-node-and-end"],
)
def test_check_accepts_a_valid_graph(build: Callable[[Workflow], Workflow]):
    build(_ab()).check()


@pytest.mark.parametrize(
    ("build", "problems"),
    [
        (
            lambda w: w.add_edge("A", END).add_edge("B", END),
            [
                "START must have an outgoing edge.",
                "Node 'A' is unreachable from START.",
                "Node 'B' is unreachable from START.",
            ],
        ),
        (
            lambda w: w.add_edge(START, "A").add_edge("A", "B"),
            [
                "Node 'B' has no outgoing edge (dead end).",
                "END is unreachable; no edge leads to it.",
            ],
        ),
        (
            lambda w: w.add_edge(START, "A").add_edge("A", "A").add_edge("B", END),
            ["Node 'B' is unreachable from START."],
        ),
        (
            lambda w: w,
            [
                "START must have an outgoing edge.",
                "Node 'A' has no outgoing edge (dead end).",
                "Node 'B' has no outgoing edge (dead end).",
                "END is unreachable; no edge leads to it.",
                "Node 'A' is unreachable from START.",
                "Node 'B' is unreachable from START.",
            ],
        ),
    ],
    ids=["no-start-edge", "dead-end", "unreachable-node", "every-problem-at-once"],
)
def test_check_lists_every_problem(
    build: Callable[[Workflow], Workflow], problems: list[str]
):
    with pytest.raises(ValueError) as exc:
        build(_ab()).check()
    assert str(exc.value) == "Invalid workflow graph:\n" + "\n".join(
        f"  - {p}" for p in problems
    )


async def test_an_invalid_graph_fails_before_any_node_runs():
    ran: list[str] = []

    async def node(agent, state, ctx):
        ran.append("A")

    wf = Workflow().add_node("A", node).add_edge(START, "A")

    with pytest.raises(ValueError, match="dead end"):
        await wf.ainvoke(AGENT, state=_seed())
    assert ran == []


async def test_stream_reports_the_start_each_node_and_the_last_message():
    async def a(agent, state, ctx):
        yield AgentEvent(content="from A")
        yield State(messages=[*state.messages, _msg("after A")])

    wf = (
        Workflow()
        .add_node("A", a)
        .add_node("B", _reply("after B"))
        .add_edge(START, "A")
        .add_edge("A", "B")
        .add_edge("B", END)
    )

    events = await _stream(wf, state=_seed())

    assert [(type(e).__name__, e.origin.node, e.content) for e in events] == [
        ("StartEvent", START, "Workflow started"),
        ("UpdateEvent", "A", "Starting action 'A'"),
        ("AgentEvent", "A", "from A"),
        ("UpdateEvent", "A", "Completed action 'A'"),
        ("UpdateEvent", "B", "Starting action 'B'"),
        ("UpdateEvent", "B", "Completed action 'B'"),
        ("CompletedEvent", END, "after B"),
    ]


async def test_a_run_without_state_starts_from_an_empty_state_of_the_workflow():
    async def increment(agent, state: CountState, ctx):
        state.count += 1
        yield state

    wf = (
        Workflow(state=CountState)
        .add_node("increment", increment)
        .add_edge(START, "increment")
        .add_edge("increment", END)
    )

    events = await _stream(wf)
    result = await wf.ainvoke(AGENT)

    assert (result.count, result.messages) == (1, [])
    assert events[-1].content == "Workflow completed"


@pytest.mark.parametrize(
    ("role", "answer"),
    [("assistant", "done"), ("user", None)],
    ids=["assistant", "user"],
)
async def test_the_completed_event_answers_only_with_an_assistant_message(role, answer):
    async def last(agent, state: State, ctx):
        state.messages.append(Message(role=role, content="done"))

    wf = Workflow().add_node("A", last).add_edge(START, "A").add_edge("A", END)

    events = await _stream(wf, state=_seed())

    assert (events[-1].content, events[-1].answer) == ("done", answer)


def test_create_state_builds_the_state_type_of_the_workflow():
    state = Workflow(state=CountState).create_state(messages=[_msg("hi")])

    assert isinstance(state, CountState)
    assert (state.count, state.last_message.content) == (0, "hi")


async def _async_gen_node(agent, state, ctx):
    yield State(messages=[_msg("new")])


async def _returns_iterator(agent, state, ctx):
    async def gen():
        yield State(messages=[_msg("new")])

    return gen()


async def _returns_state(agent, state, ctx):
    return State(messages=[_msg("new")])


def _sync_returns_state(agent, state, ctx):
    return State(messages=[_msg("new")])


async def _mutates_and_returns_none(agent, state, ctx):
    state.messages.append(_msg("new"))


class _CallableNode:
    def __init__(self, text: str) -> None:
        self.text = text

    async def __call__(self, agent, state, ctx):
        return State(messages=[_msg(self.text)])


@pytest.mark.parametrize(
    ("node", "contents"),
    [
        (_async_gen_node, ["new"]),
        (_returns_iterator, ["new"]),
        (_returns_state, ["new"]),
        (_sync_returns_state, ["new"]),
        (_mutates_and_returns_none, ["seed", "new"]),
        (_CallableNode("new"), ["new"]),
        (noop, ["seed"]),
    ],
    ids=[
        "async-generator",
        "coroutine-returning-iterator",
        "coroutine-returning-state",
        "function-returning-state",
        "returning-none-keeps-mutations",
        "instance-with-call",
        "noop",
    ],
)
async def test_every_node_form_updates_the_run_state(node, contents: list[str]):
    wf = Workflow().add_node("A", node).add_edge(START, "A").add_edge("A", END)

    result = await wf.ainvoke(AGENT, state=_seed())

    assert [m.content for m in result.messages] == contents


async def _yields_int(agent, state, ctx):
    yield 123


async def _returns_str(agent, state, ctx):
    return "not a state"


async def _yields_base_state(agent, state, ctx):
    yield State()


@pytest.mark.parametrize(
    ("node", "match"),
    [
        (_yields_int, "Invalid yield from node 'A'"),
        (_returns_str, "Invalid return from node 'A'"),
        (_yields_base_state, "Invalid yield from node 'A'"),
    ],
    ids=["yield-int", "return-str", "yield-other-state-type"],
)
async def test_a_node_producing_something_else_is_rejected(node, match: str):
    wf = Workflow(state=CountState)
    wf.add_node("A", node).add_edge(START, "A").add_edge("A", END)

    with pytest.raises(RuntimeError, match=match):
        await wf.ainvoke(AGENT, state=CountState())


async def test_custom_state_flows_through_nodes_and_routers():
    seen_by_router: list[tuple[type, int]] = []

    def add(n: int):
        async def node(agent, state: CountState, ctx):
            state.count += n

        return node

    async def router(agent, state: CountState, ctx):
        seen_by_router.append((type(state), state.count))
        return "B"

    wf = Workflow(state=CountState)
    wf.add_node("A", add(1)).add_node("B", add(10))
    wf.add_edge(START, "A").add_conditional_edge("A", router).add_edge("B", END)
    initial = CountState(count=42)

    result = await wf.ainvoke(AGENT, state=initial)

    assert result is initial
    assert result.count == 53
    assert seen_by_router == [(CountState, 43)]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_a_router_picks_the_next_node(is_async: bool):
    def pick(agent, state, ctx):
        return "B" if state.last_message.content == "go to B" else END

    async def apick(agent, state, ctx):
        return pick(agent, state, ctx)

    wf = _ab().add_edge(START, "A").add_edge("B", END)
    wf.nodes["B"] = _reply("in B")
    wf.add_conditional_edge("A", apick if is_async else pick)

    to_b = await wf.ainvoke(AGENT, state=_seed("go to B"))
    to_end = await wf.ainvoke(AGENT, state=_seed("stop"))

    assert [m.content for m in to_b.messages] == ["go to B", "in B"]
    assert [m.content for m in to_end.messages] == ["stop"]


@pytest.mark.parametrize(
    ("destination", "match"),
    [("", "non-empty str"), (None, "non-empty str"), ("NOPE", "Unknown node 'NOPE'")],
    ids=["empty", "not-a-str", "unknown-node"],
)
async def test_a_router_returning_no_known_node_fails(destination, match: str):
    wf = Workflow().add_node("A", noop).add_edge(START, "A")
    wf.add_conditional_edge("A", lambda a, s, c: destination)

    with pytest.raises(RuntimeError, match=match):
        await wf.ainvoke(AGENT, state=_seed())


@pytest.mark.parametrize("src", [START, "A"])
async def test_a_router_cannot_return_start(src: str):
    calls: list[str] = []

    def router(agent, state, ctx):
        calls.append(src)
        return START if len(calls) == 1 else END

    wf = Workflow().add_node("A", noop).add_conditional_edge(src, router)
    wf.add_edge(*((START, "A") if src == "A" else ("A", END)))

    with pytest.raises(RuntimeError, match="Cannot route back to START"):
        await wf.ainvoke(AGENT, state=_seed())


async def test_a_loop_stops_at_max_steps():
    ran: list[int] = []

    async def node(agent, state, ctx):
        ran.append(1)

    wf = Workflow(max_steps=3).add_node("A", node).add_edge(START, "A")
    wf.add_conditional_edge("A", lambda a, s, c: "A")

    with pytest.raises(RuntimeError, match="Max steps exceeded"):
        await wf.ainvoke(AGENT, state=_seed())
    assert len(ran) == 3


async def test_start_at_skips_the_nodes_before_it():
    wf = (
        Workflow()
        .add_node("A", _reply("in A"))
        .add_node("B", _reply("in B"))
        .add_edge(START, "A")
        .add_edge("A", "B")
        .add_edge("B", END)
    )

    result = await wf.ainvoke(AGENT, state=_seed(), start_at="B")

    assert [m.content for m in result.messages] == ["seed", "in B"]
    with pytest.raises(RuntimeError, match="Unknown node 'C'"):
        await wf.ainvoke(AGENT, state=_seed(), start_at="C")


async def test_stream_puts_the_session_id_of_the_ctx_on_every_event():
    async def node_a(a, state, ctx):
        yield AgentEvent(content="local")
        yield AgentEvent(content="remote", session_id="remote-session")

    wf = Workflow().add_node("A", node_a).add_edge(START, "A").add_edge("A", END)

    events = await _stream(wf, ctx=InvocationContext(session_id="s1"), state=_seed())
    without_ctx = await _stream(wf, state=_seed())

    assert {
        e.content: e.session_id for e in events if e.origin.layer != "workflow"
    } == {
        "local": "s1",
        "remote": "remote-session",
    }
    assert all(e.session_id == "s1" for e in events if e.origin.layer == "workflow")
    assert [e.session_id for e in without_ctx if e.origin.layer != "workflow"] == [
        None,
        "remote-session",
    ]


@tool
def look() -> str:
    """Look."""
    return "nothing yet"


@tool
def ask(question: str) -> ClarificationNeededOutput:
    """Ask the user."""
    return ClarificationNeededOutput(question=question)


@pytest.mark.parametrize(
    ("replies", "run"),
    [
        (
            [call("look"), "done"],
            [
                "content_delta",
                "tool_calling",
                "tool_result",
                "content_delta",
                "final_answer",
            ],
        ),
        (
            [call("ask", {"question": "Which?"})],
            ["content_delta", "tool_calling", "tool_result", "input_required"],
        ),
        (
            [call("look"), call("look")],
            ["content_delta", "tool_calling", "tool_result"] * 2
            + ["max_steps_reached"],
        ),
    ],
    ids=["answer", "question", "step-limit"],
)
async def test_of_agent_forwards_every_event_of_one_run(replies, run):
    agent = Agent(
        name="a", system_prompt="s", llm=ScriptedLLM(*replies), tools=[look, ask]
    )
    workflow = Workflow.of_agent(max_steps=2)

    events = [e async for e in workflow.stream(agent, state=user_state("hi"))]

    assert [e.kind for e in events] == ["start", "update", *run, "update", "completed"]


async def test_of_agent_has_the_default_step_limit_of_an_agent_run():
    def agent() -> Agent:
        llm = ScriptedLLM(respond=lambda _: call("look"))
        return Agent(name="a", system_prompt="s", llm=llm, tools=[look])

    direct, served = agent(), agent()
    await direct.run("hi")
    await Workflow.of_agent().ainvoke(served, state=user_state("hi"))

    assert len(served.llm.requests) == len(direct.llm.requests)
