from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ant_ai.core.message import ToolCall

type StopReason = Literal["answer", "max_steps", "needs_input"]
"""Why an agent run ended."""


class TransitionAction(StrEnum):
    """Signal returned by a step telling the executor how to proceed."""

    CONTINUE = "continue"
    END = "end"


class Transition(BaseModel):
    """Whether the agent loop goes on after a step, attached to every `StepResult`.

    `LLMStep` emits `CONTINUE` when the model requested tool calls, which the
    loop then runs, or `END` when it produced a final text answer. `ToolStep`
    emits `CONTINUE` after executing tools, so the loop calls the model again,
    or `END` when a tool signalled that human clarification is needed.
    """

    model_config = ConfigDict(frozen=True)

    action: TransitionAction = Field(
        default=TransitionAction.CONTINUE,
        description="CONTINUE to go on with the loop, or END to stop it.",
    )


class LLMOutput(BaseModel):
    """Output produced by a single model call inside `LLMStep`."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["llm"] = "llm"

    raw: str = Field(
        description="Raw text or JSON string as returned by the model.",
    )
    tool_calls: tuple[ToolCall, ...] = Field(
        default=(),
        description="Tool calls requested by the model. Empty when the model produced a final text answer.",
    )
    reasoning: str | None = Field(
        default=None,
        description="Reasoning the model produced before its reply, if it exposes it.",
    )

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class ToolOutput(BaseModel):
    """Output produced by `ToolStep` after executing one or more tool calls."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["tool"] = "tool"

    results: tuple[dict[str, Any], ...] = Field(
        default=(),
        description="Serialized tool results, each with tool_call_id, name, and content keys.",
    )


class ClarificationNeededOutput(BaseModel):
    """Returned by a tool to say it needs human input before it can proceed.

    `ToolStep` answers the clarified call with the question, emits a
    `ClarificationNeededEvent`, and ends the run (`TransitionAction.END`). The
    caller resumes by appending the user's reply and running the agent again.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["human"] = "human"

    question: str = Field(
        description="The question to present to the user.",
    )
    tool_call_id: str = Field(
        default="",
        description="ID of the tool call that triggered the clarification request.",
    )
    tool_name: str = Field(
        default="",
        description="Name of the tool that triggered the clarification request.",
    )


type StepOutput = Annotated[
    LLMOutput | ToolOutput,
    Field(discriminator="kind"),
]


class StepResult(BaseModel):
    """The immutable result of running a single `Step`.

    No references to `State` or any mutable object. State for the next
    iteration is passed into the executor, never stored here.
    """

    model_config = ConfigDict(frozen=True)

    output: StepOutput = Field(
        description="What the step produced. Use isinstance against LLMOutput, ToolOutput, or ClarificationNeededOutput before accessing subtype-specific fields.",
    )
    transition: Transition = Field(
        default_factory=Transition,
        description="Whether the loop goes on after this step (CONTINUE) or stops (END).",
    )
