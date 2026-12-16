from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ant_ai.core.message import ToolCall


class TransitionAction(StrEnum):
    """Signal returned by a step telling the executor how to proceed."""

    CONTINUE = "continue"
    END = "end"


class Transition(BaseModel):
    """Routing instruction attached to every `StepResult`.

    `LLMStep` emits `CONTINUE, next_step="tool"` when the model requested
    tool calls, or `END` when it produced a final text answer. `ToolStep`
    emits `CONTINUE, next_step="llm"` after executing tools, or `END` when
    a tool signalled that human clarification is needed or handed off.
    """

    model_config = ConfigDict(frozen=True)

    action: TransitionAction = Field(
        default=TransitionAction.CONTINUE,
        description="Route execution to next_step on CONTINUE, or exit the loop on END.",
    )
    next_step: str | None = Field(
        default=None,
        description="Name of the registered step to run next. Only used when action is CONTINUE.",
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


class HandoffOutput(BaseModel):
    """Returned by a tool to hand the conversation to another agent.

    `ToolStep` answers the call, adds `{"handoff": target, "note": note}` to the
    metadata of its result message, emits a `HandoffEvent`, and ends the run
    (`TransitionAction.END`) without a final answer. The agent does not run
    `target` itself: whoever runs the agents does, such as a `Workflow` with
    `handoff_router`. `BaseAgent.as_handoff()` builds the tool.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["handoff"] = "handoff"

    target: str = Field(description="Name of the agent that takes over.")
    note: str = Field(
        default="",
        description="What the agent that hands off tells the one that takes over.",
    )
    tool_call_id: str = Field(
        default="",
        description="ID of the tool call that handed off.",
    )
    tool_name: str = Field(
        default="",
        description="Name of the tool that handed off.",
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
        description="Where to go next. The loop exits on END, or runs transition.next_step on CONTINUE.",
    )
