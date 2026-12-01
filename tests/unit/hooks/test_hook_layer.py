from __future__ import annotations

import pytest

from ant_ai.hooks import (
    AgentHook,
    HookLayer,
    PostModelBlock,
    PostModelDecision,
    PostModelFallback,
    PostModelPass,
    PostModelRetry,
)
from tests.fakes import llm_result

RESULT = llm_result("candidate")
FALLBACK = PostModelFallback(result=llm_result("safe"))


class _Returns(AgentHook):
    def __init__(self, decision: PostModelDecision) -> None:
        self.decision = decision

    async def after_model(self, result, ctx):
        return self.decision


@pytest.mark.parametrize(
    ("decisions", "expected"),
    [
        ([], PostModelPass(result=RESULT)),
        ([PostModelPass(result=RESULT)], PostModelPass(result=RESULT)),
        (
            [PostModelRetry(reason="alpha"), PostModelRetry(reason="beta")],
            PostModelRetry(reason="beta\nalpha"),
        ),
        ([PostModelRetry(reason=None)], PostModelRetry(reason=None)),
        (
            [PostModelRetry(reason="soft"), PostModelBlock(reason="hard")],
            PostModelBlock(reason="hard"),
        ),
        ([PostModelBlock(reason="hard"), FALLBACK], FALLBACK),
    ],
    ids=[
        "empty-passes",
        "pass",
        "retry-reasons-joined",
        "retry-without-reason",
        "block-beats-retry",
        "fallback-beats-block",
    ],
)
async def test_worst_verdict_wins(decisions, expected):
    layer = HookLayer(hooks=[_Returns(d) for d in decisions])
    assert await layer.run_after_model(RESULT, ctx=None) == expected
