from __future__ import annotations

import pytest

from ant_ai.core.message import Message
from ant_ai.hooks import PostModelBlock, PostModelPass, PostModelRetry
from ant_ai.hooks.builtins.llm_guardrail import GuardrailVerdict, LLMGuardrailHook
from tests.fakes import ScriptedLLM, llm_result

RESULT = llm_result("candidate text")


@pytest.mark.parametrize(
    ("verdict", "on_fail", "expected"),
    [
        ('{"passed": true}', "retry", PostModelPass(result=RESULT)),
        (
            '{"passed": false, "reason": "off topic"}',
            "retry",
            PostModelRetry(reason="off topic"),
        ),
        (
            '{"passed": false, "reason": "off topic"}',
            "block",
            PostModelBlock(reason="off topic"),
        ),
        (
            '{"passed": false}',
            "retry",
            PostModelRetry(reason="LLM guardrail check failed"),
        ),
    ],
    ids=["approved", "rejected-retry", "rejected-block", "rejected-without-reason"],
)
async def test_judge_verdict_becomes_the_decision(verdict, on_fail, expected):
    hook = LLMGuardrailHook(
        judge_llm=ScriptedLLM(verdict), criteria="c", on_fail=on_fail
    )
    assert await hook.after_model(RESULT, ctx=None) == expected


@pytest.mark.parametrize(
    "reply",
    [RuntimeError("judge unreachable"), "not json", '{"reason": "no passed field"}'],
    ids=["judge-raises", "invalid-json", "schema-mismatch"],
)
async def test_judge_failure_asks_for_a_retry(reply):
    hook = LLMGuardrailHook(judge_llm=ScriptedLLM(reply), criteria="c", on_fail="block")
    decision = await hook.after_model(RESULT, ctx=None)

    assert isinstance(decision, PostModelRetry)
    assert decision.reason.startswith("LLM guardrail judge error: ")


async def test_judge_sees_criteria_and_text_and_must_return_a_verdict():
    judge = ScriptedLLM('{"passed": true}')
    hook = LLMGuardrailHook(judge_llm=judge, criteria="no medical advice")
    await hook.after_model(RESULT, ctx=None)

    [request] = judge.requests
    assert request.response_format is GuardrailVerdict
    assert (
        request.contents[-1]
        == "Criteria:\nno medical advice\n\nText to judge:\ncandidate text"
    )


async def test_subclass_controls_the_judge_prompt():
    class Custom(LLMGuardrailHook):
        def build_judge_messages(self, raw):
            return [Message(role="user", content=f"custom prompt: {raw}")]

    judge = ScriptedLLM('{"passed": true}')
    await Custom(judge_llm=judge, criteria="unused").after_model(RESULT, ctx=None)

    assert judge.requests[0].contents == ["custom prompt: candidate text"]
