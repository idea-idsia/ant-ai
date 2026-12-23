from __future__ import annotations

import pytest

from ant_ai.hooks import PostModelPass, PostModelRetry
from ant_ai.hooks._guardrail_text import TextGuardrailHook
from tests.fakes import llm_result, tool_result


class _Recording(TextGuardrailHook):
    """Rejects any text containing "bad" and records what it was asked to judge."""

    def __init__(self) -> None:
        self.judged: list[str] = []

    async def check_text(self, text):
        self.judged.append(text)
        return PostModelRetry(reason="bad") if "bad" in text else None


@pytest.mark.parametrize(
    ("result", "judged"),
    [
        (llm_result("hello"), ["hello"]),
        (llm_result("  \n\t ", '{"a": 1}'), ['{"a": 1}']),
        (
            llm_result("", '{"path": "a.py"}', '{"path": "b.py"}'),
            ['{"path": "a.py"}', '{"path": "b.py"}'],
        ),
        (llm_result("text", '{"a": 1}', '{"b": 2}'), ["text", '{"a": 1}', '{"b": 2}']),
        (llm_result(""), []),
        (llm_result("   "), []),
        (tool_result(), []),
    ],
    ids=[
        "raw-text",
        "blank-raw-left-out",
        "each-tool-call-alone",
        "text-then-each-tool-call",
        "empty",
        "whitespace-only",
        "tool-step",
    ],
)
async def test_judges_model_text_and_tool_arguments(result, judged):
    hook = _Recording()

    assert await hook.after_model(result, ctx=None) == PostModelPass(result=result)
    assert hook.judged == judged


@pytest.mark.parametrize("raw", ["", "Sure, saving that now."])
async def test_rejection_from_check_text_is_the_decision(raw):
    decision = await _Recording().after_model(llm_result(raw, '{"x": "bad"}'), ctx=None)
    assert decision == PostModelRetry(reason="bad")


async def test_nothing_is_judged_after_a_rejection():
    hook = _Recording()
    await hook.after_model(llm_result("bad", '{"a": 1}'), ctx=None)
    assert hook.judged == ["bad"]
