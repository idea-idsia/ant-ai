from __future__ import annotations

import pytest

from ant_ai.agent import Agent, SubagentTool
from ant_ai.core.events import FinalAnswerEvent, HandoffEvent, ToolResultEvent
from ant_ai.core.message import ToolCallResultMessage
from ant_ai.tools.tool import ToolError
from tests.fakes import ScriptedLLM, call, user_state


def agent(llm: ScriptedLLM, **kwargs) -> Agent:
    fields = {"name": "billing", "description": "Refunds.", "system_prompt": "s"}
    return Agent(llm=llm, **(fields | kwargs))


def test_the_tool_is_named_after_the_agent_and_takes_an_optional_note():
    billing = agent(ScriptedLLM())

    default = billing.as_handoff()
    custom = billing.as_handoff(name="to_money", description="Other.")

    assert default.name == "transfer_to_billing"
    assert "billing" in (default.description or "")
    assert "Refunds." in (default.description or "")
    assert (custom.name, custom.description) == ("to_money", "Other.")
    params = default.parameters or {}
    assert list(params["properties"]) == ["note"]
    assert not params.get("required")


def test_a_tool_name_providers_reject_is_refused():
    with pytest.raises(ValueError, match=r"as_handoff\(name=\.\.\.\)"):
        agent(ScriptedLLM(), name="billing team").as_handoff()


async def test_the_agent_that_hands_off_stops_without_an_answer():
    billing = agent(ScriptedLLM())
    llm = ScriptedLLM(call("transfer_to_billing", {"note": "wants a refund"}))
    triage = agent(llm, name="triage", tools=[billing.as_handoff()])
    state = user_state("refund me")

    events = [e async for e in triage.stream(state)]

    assert not any(isinstance(e, FinalAnswerEvent) for e in events)
    assert isinstance(events[-1], HandoffEvent)
    assert (events[-1].target, events[-1].content, events[-1].origin.agent) == (
        "billing",
        "wants a refund",
        "triage",
    )
    assert len(llm.requests) == 1
    last = state.last_message
    assert isinstance(last, ToolCallResultMessage)
    assert last.metadata == {"handoff": "billing", "note": "wants a refund"}
    # The routing metadata stays out of what the provider is sent.
    assert "metadata" not in last.to_provider_dict()


async def test_two_agents_can_hand_off_to_each_other():
    triage = agent(ScriptedLLM(), name="triage")
    billing = agent(ScriptedLLM(), tools=[triage.as_handoff()])
    triage.add_tool(billing.as_handoff())

    assert "transfer_to_billing" in triage.registry
    assert "transfer_to_triage" in billing.registry


async def test_ainvoke_fails_on_a_handoff_instead_of_returning_no_answer():
    billing = agent(ScriptedLLM())
    llm = ScriptedLLM(call("transfer_to_billing"))
    triage = agent(llm, name="triage", tools=[billing.as_handoff()])

    with pytest.raises(RuntimeError, match="'triage' handed .* to 'billing'"):
        await triage.ainvoke(user_state("refund me"))


async def test_ainvoke_returns_the_answer_of_an_agent_that_could_have_handed_off():
    billing = agent(ScriptedLLM())
    triage = agent(ScriptedLLM("9 to 5."), name="triage", tools=[billing.as_handoff()])

    assert await triage.ainvoke(user_state("hours?")) == "9 to 5."


async def test_a_subagent_that_hands_off_is_a_tool_error():
    billing = agent(ScriptedLLM())
    llm = ScriptedLLM(call("transfer_to_billing"))
    triage = agent(llm, name="triage", tools=[billing.as_handoff()])

    with pytest.raises(ToolError, match="triage handed off to billing"):
        await triage.as_tool().ainvoke(message="refund")


async def test_subagents_created_at_runtime_are_not_offered_handoffs():
    billing = agent(ScriptedLLM())
    spawn = {"name": "s", "task": "t", "tools": ["transfer_to_billing"]}
    llm = ScriptedLLM(call("subagent", spawn), "done")
    triage = agent(llm, name="triage", tools=[billing.as_handoff(), SubagentTool()])

    events = [e async for e in triage.stream(user_state("go"))]

    (result,) = [e for e in events if isinstance(e, ToolResultEvent)]
    assert result.is_error and "unknown tool 'transfer_to_billing'" in result.content
