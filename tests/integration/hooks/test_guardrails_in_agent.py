from __future__ import annotations

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.hooks.builtins.llm_guardrail import LLMGuardrailHook
from ant_ai.hooks.integrations.pii_guardrail import PIIGuardrailHook
from tests.fakes import ScriptedLLM, user_state


def _judge(request):
    if "foo@bar.com" in request.contents[-1]:
        return '{"passed": false, "reason": "shares contact details"}'
    return '{"passed": true}'


@pytest.mark.parametrize(
    ("hook", "critique"),
    [
        (PIIGuardrailHook(), "PII detected: EMAIL"),
        (
            LLMGuardrailHook(
                judge_llm=ScriptedLLM(respond=_judge), criteria="no contacts"
            ),
            "shares contact details",
        ),
    ],
    ids=["pii", "llm-judge"],
)
async def test_agent_retries_with_the_critique_until_the_guardrail_passes(
    hook, critique
):
    llm = ScriptedLLM("Contact me at foo@bar.com", "Please use the contact form.")
    agent = Agent(
        name="guarded", system_prompt="sys", llm=llm, hooks=[hook], max_retries=2
    )

    assert await agent.ainvoke(user_state("How can I reach support?")) == (
        "Please use the contact form."
    )
    assert critique in "".join(c or "" for c in llm.requests[1].contents)
