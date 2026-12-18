from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from ant_ai.agent.agent import Agent
from ant_ai.core.events import (
    ContentDeltaEvent,
    FinalAnswerEvent,
    ToolCallingEvent,
    ToolResultEvent,
)
from ant_ai.core.message import Message, ToolCallMessage, ToolCallResultMessage
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks import AgentHook
from ant_ai.memory.protocol import Memory
from ant_ai.tools import ToolError
from ant_ai.tools.tool import Tool, tool
from tests.fakes import ScriptedLLM, call, calls


@tool
def lookup(key: str) -> str:
    """Look a key up."""
    return f"value of {key}"


@tool
def broken() -> str:
    """Always fails."""
    raise ToolError("nope")


def agent(*replies, **fields) -> tuple[Agent, ScriptedLLM]:
    llm = ScriptedLLM(*replies)
    return Agent(**({"name": "a", "system_prompt": "sys", "llm": llm} | fields)), llm


def question(text: str = "What is k?") -> State:
    return State(messages=[Message(role="user", content=text)])


def whole(events: list) -> list:
    """The events without the live deltas."""
    return [e for e in events if not isinstance(e, ContentDeltaEvent)]


@pytest.mark.parametrize(
    ("ctx", "session_id"),
    [(None, None), (InvocationContext(session_id="s1"), "s1")],
    ids=["no-ctx", "ctx"],
)
async def test_a_plain_answer_is_the_final_answer_and_joins_the_conversation(
    ctx, session_id
):
    lead, llm = agent("final answer", name="namer")
    state = question()

    events = [e async for e in lead.stream(state, ctx=ctx)]

    assert [type(e) for e in whole(events)] == [FinalAnswerEvent]
    assert events[-1].content == "final answer"
    assert all((e.origin.agent, e.session_id) == ("namer", session_id) for e in events)
    assert [r.contents for r in llm.requests] == [["sys", "What is k?"]]
    assert llm.requests[0].tools is None
    assert [(m.role, m.content) for m in state.messages] == [
        ("user", "What is k?"),
        ("assistant", "final answer"),
    ]


async def test_tool_calls_run_and_their_results_go_back_to_the_model():
    lead, llm = agent(
        calls(("lookup", {"key": "k"}, "c1"), ("broken", {}, "c2")),
        "k is value of k",
        tools=[lookup, broken],
    )
    state = question()

    events = whole([e async for e in lead.stream(state)])

    assert [type(e) for e in events] == [
        ToolCallingEvent,
        ToolResultEvent,
        ToolResultEvent,
        FinalAnswerEvent,
    ]
    assert llm.requests[0].tool_names == ["lookup", "broken"]
    assert llm.requests[1].contents[-2:] == ["value of k", "ERROR: nope"]
    assert events[-1].content == "k is value of k"
    # The caller's state holds the whole transcript of the turn.
    call_msg, *results, answer_msg = state.messages[1:]
    assert isinstance(call_msg, ToolCallMessage)
    assert [c.id for c in call_msg.tool_calls] == ["c1", "c2"]
    assert all(isinstance(r, ToolCallResultMessage) for r in results)
    assert sorted((r.name, r.is_error) for r in results) == [
        ("broken", True),
        ("lookup", False),
    ]
    assert (answer_msg.role, answer_msg.content) == ("assistant", "k is value of k")


async def test_a_tool_call_to_an_agent_without_tools_fails():
    lead, _ = agent(call("lookup", {"key": "k"}))

    with pytest.raises(RuntimeError, match="no tools are configured"):
        await lead.ainvoke(question())


async def test_a_tool_added_at_runtime_can_be_called():
    lead, llm = agent(call("lookup", {"key": "k"}), "done")
    lead.add_tool(lookup)

    assert await lead.ainvoke(question()) == "done"
    assert llm.requests[0].tool_names == ["lookup"]
    assert llm.requests[1].contents[-1] == "value of k"


async def test_a_model_error_propagates_after_the_run_is_closed():
    closed: list[str] = []

    class Record(AgentHook):
        async def after_agent(self, state, ctx):
            closed.append("after_agent")

    lead, _ = agent(RuntimeError("model down"), hooks=[Record()])

    with pytest.raises(RuntimeError, match="model down"):
        await lead.ainvoke(question())
    assert closed == ["after_agent"]


def test_invoke_runs_the_turn_synchronously():
    lead, _ = agent("sync answer")

    assert lead.invoke(question()) == "sync answer"


async def test_invoke_inside_a_running_event_loop_is_refused():
    lead, _ = agent("unused")

    with pytest.raises(RuntimeError, match="Use `await ainvoke"):
        lead.invoke(question())


class RecordingMemory(Memory):
    """Remembers one fact and records the ctx it was searched with."""

    async def search(self, query: str, ctx: InvocationContext | None = None):
        """Search memory."""
        return [f"likes rust ({query}, {ctx.user_id if ctx else None})"]

    async def add(self, facts: list[str], ctx: InvocationContext | None = None):
        """Save facts."""
        return "Saved."


@pytest.mark.parametrize(
    ("memory", "tool_names"),
    [
        (None, []),
        (RecordingMemory(), ["RecordingMemory_search", "RecordingMemory_add"]),
    ],
    ids=["without-memory", "with-memory"],
)
async def test_a_memory_gives_the_model_its_tools(memory, tool_names):
    lead, llm = agent("ok", memory=memory)

    await lead.ainvoke(question())

    assert llm.requests[0].tool_names == tool_names


async def test_the_memory_is_searched_with_the_ctx_of_the_run():
    lead, llm = agent(
        call("RecordingMemory_search", {"query": "preferences"}),
        "done",
        memory=RecordingMemory(),
    )
    ctx = InvocationContext(session_id="s1", user_id="alice")

    await lead.ainvoke(question(), ctx=ctx)

    assert llm.requests[1].contents[-1] == '["likes rust (preferences, alice)"]'


def test_the_memory_field_rejects_a_tool_that_is_not_a_memory():
    class Notes(Tool):
        def read(self) -> str:
            """Read the notes."""
            return ""

    with pytest.raises(ValidationError):
        agent(memory=Notes())


def test_a_model_holding_the_agent_keeps_the_tools_added_to_it():
    lead, _ = agent()
    lead.add_tool(lookup)

    class Holder(BaseModel):
        agent: Agent

    held = Holder(agent=lead).agent
    assert [t.name for t in held.registry.tools] == ["lookup"]
