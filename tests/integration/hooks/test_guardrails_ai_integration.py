from __future__ import annotations

import pytest

pytest.importorskip(
    "guardrails",
    reason="guardrails-ai not installed; install with: pip install 'ant-ai[guardrails-ai]'",
)

from guardrails import Guard
from guardrails.classes import FailResult, PassResult
from guardrails.types import OnFailAction
from guardrails.validator_base import Validator, register_validator

from ant_ai.agent.agent import Agent
from ant_ai.hooks import PostModelPass, PostModelRetry
from ant_ai.hooks.integrations import GuardrailsAIHook
from tests.fakes import ScriptedLLM, llm_result, user_state

try:
    from guardrails.hub import DetectPII
except ImportError:
    DetectPII = None

pytestmark = pytest.mark.guardrailsai

NOOP, REASK = OnFailAction.NOOP, OnFailAction.REASK


def _failing(name: str, message: str) -> type[Validator]:
    @register_validator(name=name, data_type="string")
    class _Failing(Validator):
        def validate(self, value, metadata):
            return FailResult(error_message=message)

    _Failing.__name__ = name
    return _Failing


AlwaysFails = _failing("AlwaysFails", "forbidden content detected")
CheckA = _failing("CheckA", "issue A")
CheckB = _failing("CheckB", "issue B")
EmptyErrorMsg = _failing("EmptyErrorMsg", "")


@register_validator(name="no_forbidden", data_type="string")
class NoForbidden(Validator):
    def validate(self, value, metadata):
        if "FORBIDDEN" in value:
            return FailResult(error_message="contains FORBIDDEN")
        return PassResult()


@pytest.mark.parametrize(
    ("validators", "text", "reason"),
    [
        ([NoForbidden(on_fail=NOOP)], "clean text", None),
        ([AlwaysFails(on_fail=NOOP)], "any", "AlwaysFails: forbidden content detected"),
        (
            [CheckA(on_fail=NOOP), CheckB(on_fail=NOOP)],
            "any",
            "CheckA: issue A; CheckB: issue B",
        ),
        (
            [AlwaysFails(on_fail=REASK)],
            "any",
            "AlwaysFails: forbidden content detected",
        ),
        ([EmptyErrorMsg(on_fail=NOOP)], "any", "EmptyErrorMsg"),
    ],
    ids=[
        "passes",
        "reason-names-validator",
        "reasons-joined",
        "reask-quirk-still-fails",
        "empty-message-falls-back-to-history",
    ],
)
async def test_real_guard_outcome(validators, text, reason):
    result = llm_result(text)
    decision = await GuardrailsAIHook(guard=Guard().use(*validators)).after_model(
        result, ctx=None
    )
    expected = (
        PostModelPass(result=result)
        if reason is None
        else PostModelRetry(reason=reason)
    )
    assert decision == expected


@pytest.mark.skipif(DetectPII is None, reason="DetectPII hub validator not installed")
@pytest.mark.parametrize("on_fail", ["noop", "reask"])
async def test_detect_pii_hub_validator(on_fail):
    guard = Guard().use(DetectPII(pii_entities=["EMAIL_ADDRESS"], on_fail=on_fail))
    decision = await GuardrailsAIHook(guard=guard).after_model(
        llm_result("Contact me at john@example.com"), ctx=None
    )

    assert isinstance(decision, PostModelRetry)
    assert decision.reason.startswith("DetectPII:")


async def test_agent_retries_until_the_guard_passes():
    llm = ScriptedLLM("this is FORBIDDEN", "this is fine")
    agent = Agent(
        name="guarded",
        system_prompt="sys",
        llm=llm,
        hooks=[GuardrailsAIHook(guard=Guard().use(NoForbidden(on_fail=NOOP)))],
        max_retries=2,
    )

    assert await agent.ainvoke(user_state("hi")) == "this is fine"
    assert "contains FORBIDDEN" in "".join(c or "" for c in llm.requests[1].contents)
