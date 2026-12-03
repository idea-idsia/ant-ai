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
            ['{"path": "a.py"}\n{"path": "b.py"}'],
        ),
        (llm_result("text wins", '{"a": 1}'), ["text wins"]),
        (llm_result(""), []),
        (llm_result("   "), []),
        (tool_result(), []),
    ],
    ids=[
        "raw-text",
        "blank-raw-falls-back-to-tool-args",
        "tool-args-joined",
        "raw-preferred-over-tool-args",
        "empty",
        "whitespace-only",
        "tool-step",
    ],
)
async def test_judges_model_text_or_tool_arguments(result, judged):
    hook = _Recording()

    assert await hook.after_model(result, ctx=None) == PostModelPass(result=result)
    assert hook.judged == judged


async def test_rejection_from_check_text_is_the_decision():
    decision = await _Recording().after_model(llm_result("", '{"x": "bad"}'), ctx=None)
    assert decision == PostModelRetry(reason="bad")
