from __future__ import annotations

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.events import FinalAnswerEvent, HandoffEvent
from ant_ai.core.message import ToolCallResultMessage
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
