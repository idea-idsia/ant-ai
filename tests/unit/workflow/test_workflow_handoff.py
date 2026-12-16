from __future__ import annotations

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.events import CompletedEvent, HandoffEvent
from ant_ai.core.message import Message
from ant_ai.core.types import InvocationContext, State
from ant_ai.workflow import END, START, Workflow, agent_node, handoff_router
from ant_ai.workflow.visualize import build_workflow_mermaid
from tests.fakes import ScriptedLLM, call


def agent(name: str, llm: ScriptedLLM) -> Agent:
    return Agent(
        name=name,
        description=f"The {name} desk.",
        system_prompt=f"you are {name}",
        llm=llm,
    )


def desk(triage: Agent, billing: Agent, *, max_steps: int = 100) -> Workflow:
    triage.add_tool(billing.as_handoff())
    billing.add_tool(triage.as_handoff())
    return (
        Workflow(max_steps=max_steps)
        .add_node("triage", agent_node(triage))
        .add_node("billing", agent_node(billing))
        .add_edge(START, "triage")
        .add_conditional_edge("triage", handoff_router("billing"))
        .add_conditional_edge("billing", handoff_router("triage"))
    )


def asking(text: str) -> State:
    return State(messages=[Message(role="user", content=text)])


async def test_the_agent_handed_to_continues_the_conversation():
    triage_llm = ScriptedLLM(call("transfer_to_billing", {"note": "order 42"}))
    billing_llm = ScriptedLLM("Refunded order 42.")
    triage = agent("triage", triage_llm)
    wf = desk(triage, agent("billing", billing_llm))
    ctx = InvocationContext(session_id="s1")

    events = [e async for e in wf.stream(triage, ctx=ctx, state=asking("refund"))]

    handoffs = [e for e in events if isinstance(e, HandoffEvent)]
    assert [(h.origin.agent, h.origin.node, h.target) for h in handoffs] == [
        ("triage", "triage", "billing")
    ]
    assert isinstance(events[-1], CompletedEvent)
    assert events[-1].answer == "Refunded order 42."
    (seen,) = billing_llm.requests
    # Billing sees the whole conversation and the note, under its own prompt.
    assert seen.contents == [
        "you are billing",
        "refund",
        None,
        "Transferred to billing. Note: order 42",
    ]
    assert seen.ctx is ctx
    assert seen.tool_names == ["transfer_to_triage"]


async def test_without_a_handoff_the_router_goes_to_its_default():
    triage_llm = ScriptedLLM("Our hours are 9 to 5.")
    billing_llm = ScriptedLLM()
    triage = agent("triage", triage_llm)
    wf = desk(triage, agent("billing", billing_llm))

    state = await wf.ainvoke(triage, state=asking("hours?"))

    assert state.last_message.content == "Our hours are 9 to 5."
    assert billing_llm.requests == []


async def test_agents_handing_back_and_forth_stop_at_the_workflow_step_limit():
    triage_llm = ScriptedLLM(respond=lambda _: call("transfer_to_billing"))
    billing_llm = ScriptedLLM(respond=lambda _: call("transfer_to_triage"))
    triage = agent("triage", triage_llm)
    wf = desk(triage, agent("billing", billing_llm), max_steps=4)

    with pytest.raises(RuntimeError, match="Max steps exceeded"):
        await wf.ainvoke(triage, state=asking("help"))

    assert (len(triage_llm.requests), len(billing_llm.requests)) == (2, 2)


async def test_a_handoff_the_router_does_not_know_fails_the_run():
    triage_llm = ScriptedLLM(call("transfer_to_billing"))
    triage = agent("triage", triage_llm)
    triage.add_tool(agent("billing", ScriptedLLM()).as_handoff())
    wf = (
        Workflow()
        .add_node("triage", agent_node(triage))
        .add_edge(START, "triage")
        .add_conditional_edge("triage", handoff_router())
    )

    with pytest.raises(RuntimeError, match="handed to 'billing'"):
        await wf.ainvoke(triage, state=asking("refund"))


def test_the_router_draws_an_edge_to_each_target_and_its_default():
    wf = desk(agent("triage", ScriptedLLM()), agent("billing", ScriptedLLM()))

    assert handoff_router("billing", "tech").destinations == ["billing", "tech", END]
    mermaid = build_workflow_mermaid(wf)
    assert "r_triage -.-> n_billing" in mermaid
    assert "r_billing -.-> n_triage" in mermaid
    assert "r_triage -.-> n_END" in mermaid
    assert 'r_triage{"handoff_router"}' in mermaid
