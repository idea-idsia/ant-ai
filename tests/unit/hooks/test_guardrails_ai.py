from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from ant_ai.hooks import PostModelPass, PostModelRetry
from ant_ai.hooks.integrations.guardrails_ai import GuardrailsAIHook
from tests.fakes import llm_result

pytestmark = pytest.mark.guardrailsai


@dataclass
class _Summary:
    validator_name: str
    failure_reason: str | None
    validator_status: str = "fail"


@dataclass
class _Outcome:
    validation_passed: bool
    validation_summaries: list = field(default_factory=list)


class _FakeGuard:
    """Stands in for `guardrails.Guard`: returns a fixed outcome and records each call."""

    def __init__(self, outcome: _Outcome | Exception) -> None:
        self.outcome = outcome
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def validate(self, text: str, **kwargs: Any) -> _Outcome:
        self.calls.append((text, kwargs))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        (_Outcome(validation_passed=True), None),
        (_Outcome(validation_passed=False), "validation failed"),
        (
            _Outcome(
                validation_passed=True,
                validation_summaries=[_Summary("DetectPII", "EMAIL detected")],
            ),
            "DetectPII: EMAIL detected",
        ),
        (
            _Outcome(
                validation_passed=True,
                validation_summaries=[
                    _Summary("DetectPII", "x", validator_status="pass")
                ],
            ),
            None,
        ),
        (RuntimeError("internal"), "guardrails validation error: internal"),
    ],
    ids=[
        "passed",
        "failed-without-details",
        "reask-quirk-passed-flag-but-validator-failed",
        "passing-summary-ignored",
        "validate-raises",
    ],
)
async def test_outcome_becomes_the_decision(outcome, reason):
    result = llm_result("output")
    decision = await GuardrailsAIHook(guard=_FakeGuard(outcome)).after_model(
        result, ctx=None
    )
    expected = (
        PostModelPass(result=result)
        if reason is None
        else PostModelRetry(reason=reason)
    )
    assert decision == expected


@pytest.mark.parametrize(
    ("options", "kwargs"),
    [
        ({}, {"num_reasks": 0}),
        ({"num_reasks": 2, "api_key": "k"}, {"num_reasks": 2, "api_key": "k"}),
    ],
    ids=["defaults-disable-reasks", "reasks-and-key-forwarded"],
)
async def test_guard_is_called_with_the_text_and_reask_settings(options, kwargs):
    guard = _FakeGuard(_Outcome(validation_passed=True))
    await GuardrailsAIHook(guard=guard, **options).after_model(
        llm_result("out"), ctx=None
    )
    assert guard.calls == [("out", kwargs)]
