from __future__ import annotations

from typing import TYPE_CHECKING

from ant_ai.core.result import LLMOutput, StepResult
from ant_ai.hooks.protocol import (
    AgentHook,
    PostModelBlock,
    PostModelDecision,
    PostModelPass,
    PostModelRetry,
)

if TYPE_CHECKING:
    from ant_ai.core.types import InvocationContext


def model_output_texts(result: StepResult) -> list[str]:
    """Return the texts a guardrail hook should inspect, each on its own.

    These are the model's text and the serialized arguments of each tool call, so
    content written via tools (e.g. a filesystem tool) is checked too. Empty for
    non-``LLMOutput`` results (e.g. ``ToolOutput`` steps), so guardrail hooks only
    ever act on model-generated content.
    """
    if not isinstance(result.output, LLMOutput):
        return []

    raw = result.output.raw
    texts: list[str] = [raw] if raw and raw.strip() else []
    return texts + [tc.function.arguments for tc in result.output.tool_calls or ()]


def reject(reason: str, block: bool = False) -> PostModelBlock | PostModelRetry:
    """Retry with `reason` as critique, or block on it when `block` is set."""
    return PostModelBlock(reason=reason) if block else PostModelRetry(reason=reason)


class TextGuardrailHook(AgentHook):
    """Guardrail hook that judges the text and tool-call arguments of each model step.

    Calls `check_text` on each of them in turn (see `model_output_texts`) and
    stops at the first one it rejects.
    """

    async def after_model(
        self,
        result: StepResult,
        ctx: InvocationContext | None,
    ) -> PostModelDecision:
        for text in model_output_texts(result):
            failure = await self.check_text(text)
            if failure is not None:
                return failure
        return PostModelPass(result=result)

    async def check_text(self, text: str) -> PostModelDecision | None:
        """Judge `text`: return None to accept it, or the decision to take instead."""
        raise NotImplementedError
