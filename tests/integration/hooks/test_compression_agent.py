from __future__ import annotations

import itertools

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.message import Message
from ant_ai.core.response import TokenUsage
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks.builtins.history_compression import (
    _SUMMARY_PREFIX,
    HistoryCompressionHook,
)
from ant_ai.observer import obs
from tests.fakes import ScriptedLLM, answer, user_state
from tests.integration.support import single_node_workflow
from tests.unit.observer.support import RecordingSink


async def _via_agent(agent: Agent, state: State) -> None:
    async for _ in agent.stream(state, ctx=None):
        pass


async def _via_workflow(agent: Agent, state: State) -> None:
    async for _ in single_node_workflow().stream(agent, ctx=None, state=state):
        pass


@pytest.mark.parametrize("run", [_via_agent, _via_workflow], ids=["agent", "workflow"])
async def test_long_conversations_are_compressed_across_turns(run):
    counter = itertools.count(1)
    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    llm = ScriptedLLM(respond=lambda _: f"Reply {next(counter)}.")
    agent = Agent(
        name="test-agent",
        system_prompt="sys",
        llm=llm,
        hooks=[HistoryCompressionHook(llm=summariser, max_messages=5, keep_last=2)],
    )
    state = State()

    for question in ("Turn one.", "Turn two.", "Turn three."):
        state.add_message(Message(role="user", content=question))
        await run(agent, state)

    assert len(summariser.requests) == 1
    assert [m.content for m in state.messages] == [
        f"{_SUMMARY_PREFIX}SUMMARY",
        "Reply 2.",
        "Turn three.",
        "Reply 3.",
    ]
    # Chat templates such as Qwen3.5's accept a system message only at the start.
    assert [m.role for m in llm.seen[-1]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


async def test_an_agent_keeps_its_task_through_compression():
    llm = ScriptedLLM(respond=lambda _: "Done.")
    agent = Agent(
        name="test-agent",
        system_prompt="sys",
        llm=llm,
        hooks=[
            HistoryCompressionHook(
                llm=ScriptedLLM(respond=lambda _: "SUMMARY"),
                max_messages=5,
                keep_last=2,
                keep_first=1,
            )
        ],
    )
    state = State(messages=[Message(role="user", content="The task.")])

    for question in ("Turn two.", "Turn three."):
        await _via_agent(agent, state)
        state.add_message(Message(role="user", content=question))
    await _via_agent(agent, state)

    assert [m.content for m in llm.seen[-1]] == [
        "sys",
        "The task.",
        f"{_SUMMARY_PREFIX}SUMMARY",
        "Done.",
        "Turn three.",
    ]


async def test_the_summary_call_is_traced_and_gets_the_context():
    usage = TokenUsage(input_tokens=1200, output_tokens=30)
    summariser = ScriptedLLM(answer("SUMMARY", usage=usage))
    summariser.model = "summariser"
    llm = ScriptedLLM("Done.")
    agent = Agent(
        name="test-agent",
        system_prompt="sys",
        llm=llm,
        hooks=[HistoryCompressionHook(llm=summariser, max_messages=3, keep_last=1)],
    )
    ctx = InvocationContext(session_id="s1")
    sink = RecordingSink()
    obs.configure(sink)
    try:
        await agent.ainvoke(user_state("m1", "m2", "m3"), ctx=ctx)
    finally:
        obs.configure(None)

    spans = [c for c in sink.calls if c[0] == "span"]
    assert [name for _, name, _ in spans] == ["test-agent", "summariser", "scripted"]
    attrs = spans[1][2]
    assert (attrs["as_type"], attrs["model"]) == ("generation", "summariser")
    assert attrs["input"] == summariser.seen[0]
    update = next(c[1] for c in sink.calls if c[0] == "update")
    assert (update["output"], update["usage"]) == ("SUMMARY", usage)
    assert summariser.requests[0].ctx is llm.requests[0].ctx is ctx
