from __future__ import annotations

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.response import TokenUsage
from ant_ai.core.types import InvocationContext
from ant_ai.hooks.builtins.llm_guardrail import LLMGuardrailHook
from ant_ai.hooks.integrations.pii_guardrail import PIIGuardrailHook
from ant_ai.observer import obs
from tests.fakes import ScriptedLLM, answer, user_state
from tests.unit.observer.support import RecordingSink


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


class _OwnCheck(LLMGuardrailHook):
    async def check_text(self, text):
        return await super().check_text(text.strip())


@pytest.mark.parametrize("hook_class", [LLMGuardrailHook, _OwnCheck])
async def test_the_judge_call_is_traced_and_gets_the_context(hook_class):
    usage = TokenUsage(input_tokens=90, output_tokens=5)
    judge = ScriptedLLM(answer('{"passed": true}', usage=usage))
    judge.model = "judge"
    llm = ScriptedLLM("Done.")
    agent = Agent(
        name="guarded",
        system_prompt="sys",
        llm=llm,
        hooks=[hook_class(judge_llm=judge, criteria="c")],
    )
    ctx = InvocationContext(session_id="s1")
    sink = RecordingSink()
    obs.configure(sink)
    try:
        await agent.ainvoke(user_state("Hi"), ctx=ctx)
    finally:
        obs.configure(None)

    [attrs] = [c[2] for c in sink.calls if c[0] == "span" and c[1] == "judge"]
    assert (attrs["as_type"], attrs["model"]) == ("generation", "judge")
    assert attrs["input"] == judge.seen[0]
    updates = [c[1] for c in sink.calls if c[0] == "update"]
    assert ('{"passed": true}', usage) in [
        (u.get("output"), u.get("usage")) for u in updates
    ]
    assert judge.requests[0].ctx is llm.requests[0].ctx is ctx
