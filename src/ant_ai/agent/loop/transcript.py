from __future__ import annotations

from typing import TYPE_CHECKING

from ant_ai.core.events import EventOrigin, FinalAnswerEvent, MaxStepsReachedEvent
from ant_ai.core.message import Message, ToolCallMessage, ToolCallResultMessage
from ant_ai.core.types import ContextUsage

if TYPE_CHECKING:
    from ant_ai.core.response import TokenUsage
    from ant_ai.core.result import LLMOutput, ToolOutput
    from ant_ai.core.types import State


def record_tool_calls(state: State, output: LLMOutput) -> None:
    """Add the tool calls the model requested, and any text with them, to the conversation."""
    state.add_message(
        ToolCallMessage(
            content=output.raw or None,
            tool_calls=list(output.tool_calls),
            reasoning=output.reasoning,
        )
    )


def record_tool_results(state: State, output: ToolOutput) -> None:
    """Add a result message for each tool call to the conversation."""
    for r in output.results:
        state.add_message(
            ToolCallResultMessage(
                name=r["name"],
                tool_call_id=r["tool_call_id"],
                content=r["content"],
                is_error=r.get("is_error", False),
            )
        )


def record_answer(state: State, content: str, reasoning: str | None = None) -> None:
    """Add the final answer, and the reasoning that led to it, to the conversation."""
    state.add_message(Message(role="assistant", content=content, reasoning=reasoning))


def record_context_usage(
    state: State,
    prompt: TokenUsage | None,
    reply: TokenUsage | None,
    agent: tuple[str, str] | None,
) -> None:
    """Keep the tokens of a model call on the conversation, before its reply is added.

    `prompt` is the usage of the first attempt, whose prompt holds no rejected reply
    or critique; `reply` that of the attempt that was accepted. An earlier usage stays
    when the model reports none, as some servers do with zeros.
    """
    if prompt is None or not prompt.input_tokens:
        return
    compressed: int = 0
    if state.context_usage is not None:
        compressed = state.context_usage.compressed_tokens
    elif state.compression_context is not None:
        # Compressing drops the usage, so this is the first call since.
        compressed = prompt.input_tokens
    state.context_usage = ContextUsage.of(
        state.messages, prompt, reply, agent, compressed
    )


def final_answer_event(
    content: str, loop_step: int, answer: FinalAnswerEvent | None
) -> FinalAnswerEvent:
    """The `FinalAnswerEvent` of an answer given at `loop_step`.

    `answer` is the event of the model call that wrote it, if there was one.
    """
    return (answer or FinalAnswerEvent()).model_copy(
        update={
            "origin": EventOrigin(layer="agent", run_step=loop_step),
            "content": content,
        }
    )


def max_steps_event(max_steps: int) -> MaxStepsReachedEvent:
    """The event of a run that used all `max_steps` without an answer."""
    return MaxStepsReachedEvent(
        origin=EventOrigin(layer="agent", run_step=max_steps),
    )
