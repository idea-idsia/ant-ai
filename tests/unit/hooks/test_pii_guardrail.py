from __future__ import annotations

import pytest

from ant_ai.hooks import PostModelBlock, PostModelPass, PostModelRetry
from ant_ai.hooks.integrations.pii_guardrail import PIIGuardrailHook
from tests.fakes import llm_result


@pytest.mark.parametrize(
    ("options", "text", "expected"),
    [
        ({}, "Nothing sensitive here.", None),
        ({}, "Contact me at foo@bar.com", PostModelRetry(reason="PII detected: EMAIL")),
        (
            {},
            "Reach me at foo@bar.com or 555-123-4567",
            PostModelRetry(reason="PII detected: EMAIL, PHONE"),
        ),
        (
            {"on_detect": "block"},
            "Contact me at foo@bar.com",
            PostModelBlock(reason="PII detected: EMAIL"),
        ),
        ({"entity_types": ["PHONE"]}, "Contact me at foo@bar.com", None),
        ({"allowlist": ["support@example.com"]}, "Email support@example.com", None),
        (
            {"allowlist_patterns": [r".*@example\.com"]},
            "Reach support@example.com or foo@bar.com",
            PostModelRetry(reason="PII detected: EMAIL"),
        ),
        ({}, "Steuer-ID: 12 345 678 901", None),
        (
            {"locales": ["de"]},
            "Steuer-ID: 12 345 678 901",
            PostModelRetry(reason="PII detected: DE_TAX_ID"),
        ),
    ],
    ids=[
        "clean",
        "email",
        "types-listed-not-values",
        "block-mode",
        "entity-filter",
        "allowlist",
        "allowlist-pattern-exempts-only-matches",
        "locale-entity-off-by-default",
        "locale-entity-enabled",
    ],
)
async def test_detection(options, text, expected):
    result = llm_result(text)
    decision = await PIIGuardrailHook(**options).after_model(result, ctx=None)
    assert decision == (expected or PostModelPass(result=result))


async def test_scan_failure_asks_for_a_retry(monkeypatch):
    def boom(*_, **__):
        raise RuntimeError("engine unavailable")

    monkeypatch.setattr("ant_ai.hooks.integrations.pii_guardrail.datafog_scan", boom)
    decision = await PIIGuardrailHook().after_model(llm_result("some text"), ctx=None)
    assert decision == PostModelRetry(
        reason="PII guardrail scan error: engine unavailable"
    )
