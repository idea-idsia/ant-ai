from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from ant_ai.core.message import (
    AnyMessage,
    Message,
    ToolCall,
    ToolCallMessage,
    ToolCallResultMessage,
)
from ant_ai.core.response import TokenUsage

type EventSource = Literal["agent", "action", "workflow"]
"""Sources where events are generated during a run."""


class EventOrigin(BaseModel):
    """Describes the origin of an event, used for tracing back to the source of an event in the system."""

    layer: EventSource = Field(
        default="agent",
        description="The layer that emitted the event: agent, action, or workflow.",
    )
    node: str | None = Field(
        default=None,
        description="Name of the workflow node where the event originated.",
    )
    agent: str | None = Field(
        default=None,
        description="Name of the agent that emitted the event, when it came from one.",
    )
    run_step: int = Field(
        default=0,
        description="Step index within the current run.",
    )


class BaseEvent(BaseModel):
    """Fields shared by every event emitted during the execution of a workflow, action, or agent.

    Carries no `kind` tag: each concrete event class declares its own, so
    `AnyEvent` can discriminate on it. Annotate with `BaseEvent` wherever any
    event is accepted.
    """

    origin: EventOrigin = Field(
        default_factory=EventOrigin,
        description="Tracing information identifying where in the system the event was emitted.",
    )
    content: str = Field(
        default="",
        description="Textual description of the event.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional information relevant to the event.",
    )
    task_id: str | None = Field(
        default=None,
        description="A2A task ID populated from the raw transport event.",
    )
    session_id: str | None = Field(
        default=None,
        description="Session ID of the conversation: from the raw transport event over A2A, from the `ctx` of a direct run.",
    )


class Event(BaseEvent):
    """A generic event with no more specific type."""

    kind: Literal["event"] = "event"


class AgentEvent(BaseEvent):
    """Base class for events emitted by the agent layer."""

    origin: EventOrigin = Field(
        default_factory=lambda: EventOrigin(layer="agent"),
        description="Tracing information identifying where in the system the event was emitted.",
    )


class ActionEvent(BaseEvent):
    """Base class for events emitted by the action layer."""

    origin: EventOrigin = Field(
        default_factory=lambda: EventOrigin(layer="action"),
        description="Tracing information identifying where in the system the event was emitted.",
    )


class WorkflowEvent(BaseEvent):
    """Base class for events emitted by the workflow layer."""

    origin: EventOrigin = Field(
        default_factory=lambda: EventOrigin(layer="workflow"),
        description="Tracing information identifying where in the system the event was emitted.",
    )


class StartEvent(WorkflowEvent):
    """Emitted when a workflow begins execution."""

    kind: Literal["start"] = "start"


class FinalAnswerEvent(AgentEvent):
    """Emitted when the agent produces its final answer."""

    kind: Literal["final_answer"] = "final_answer"
    stream_id: str | None = Field(
        default=None,
        description="Correlates this event with the ContentDeltaEvents that preceded it, when streamed.",
    )
    usage: TokenUsage | None = Field(
        default=None,
        description="Tokens of the model call that produced the answer, when the model reports them.",
    )
    context_window: int | None = Field(
        default=None,
        description="Maximum input tokens of the model that made the call, when known.",
    )
    context_tokens: int | None = Field(
        default=None,
        description="Tokens in the conversation after the call, when the model reports its usage.",
    )


class MaxStepsReachedEvent(AgentEvent):
    """Emitted when the agent exhausts its maximum allowed steps."""

    kind: Literal["max_steps_reached"] = "max_steps_reached"


class ClarificationNeededEvent(AgentEvent):
    """Emitted when the agent requires human input to continue."""

    kind: Literal["input_required"] = "input_required"


class UpdateEvent(WorkflowEvent):
    """Emitted for intermediate status updates during execution."""

    kind: Literal["update"] = "update"


class ToolCallingEvent(AgentEvent):
    """Emitted when the agent decides to call one or more tools."""

    kind: Literal["tool_calling"] = "tool_calling"
    tool_calls: tuple[ToolCall, ...] = Field(
        default=(),
        description="The tool calls requested by the model.",
    )
    stream_id: str | None = Field(
        default=None,
        description="Correlates this event with the ContentDeltaEvents that preceded it, when streamed.",
    )
    usage: TokenUsage | None = Field(
        default=None,
        description="Tokens of the model call that requested the tools, when the model reports them.",
    )
    context_window: int | None = Field(
        default=None,
        description="Maximum input tokens of the model that made the call, when known.",
    )
    context_tokens: int | None = Field(
        default=None,
        description="Tokens in the conversation after the call, when the model reports its usage.",
    )


class ToolResultEvent(AgentEvent):
    """Emitted when a tool call completes and its result is available."""

    kind: Literal["tool_result"] = "tool_result"
    tool_call_id: str = Field(
        default="",
        description="ID of the tool call this result corresponds to.",
    )
    name: str = Field(
        default="",
        description="Name of the tool that was called.",
    )
    is_error: bool = Field(
        default=False,
        description="Whether the tool call failed (the tool raised).",
    )


class ReasoningEvent(AgentEvent):
    """Emitted when the model produces reasoning/thinking content before its answer."""

    kind: Literal["reasoning"] = "reasoning"
    stream_id: str | None = Field(
        default=None,
        description="Correlates this event with the ContentDeltaEvents that preceded it, when streamed.",
    )


class CompletedEvent(WorkflowEvent):
    """Emitted when a workflow completes successfully."""

    kind: Literal["completed"] = "completed"
    answer: str | None = Field(
        default=None,
        description="The workflow's final message, when it ended on an assistant's answer.",
    )


class ContentDeltaEvent(AgentEvent):
    """Emitted for each incremental text fragment during live token-level streaming.

    A generic delta bucket rather than one class per terminal event kind:
    the model can interleave narrative text with tool calls, so whether a
    fragment ultimately belongs to a `FinalAnswerEvent` or a
    `ToolCallingEvent` is not knowable until the response finishes. Deltas
    from one LLM generation share `stream_id`, which also appears on the
    terminal whole event so consumers can correlate and close out a stream.
    """

    kind: Literal["content_delta"] = "content_delta"
    target_kind: Literal["reasoning", "content", "tool_calling"] = Field(
        default="content",
        description="Best-effort classification of what this fragment is building toward.",
    )
    delta: str = Field(
        default="",
        description="The newly streamed text fragment, not the accumulated content so far.",
    )
    stream_id: str = Field(
        description="Groups all deltas (and the terminal event) from one LLM generation call.",
    )
    is_first: bool = Field(
        default=False,
        description="True only for the first delta of this stream_id/tool_call_index group.",
    )
    tool_call_index: int | None = Field(
        default=None,
        description="Index of the tool call this fragment belongs to, when target_kind is 'tool_calling'.",
    )
    tool_call_id: str | None = Field(
        default=None,
        description="Tool call ID, populated on the first fragment of a tool-call group.",
    )
    tool_call_name: str | None = Field(
        default=None,
        description="Tool call name, populated on the first fragment of a tool-call group.",
    )


type AnyEvent = Annotated[
    Event
    | StartEvent
    | FinalAnswerEvent
    | MaxStepsReachedEvent
    | ClarificationNeededEvent
    | UpdateEvent
    | ToolCallingEvent
    | ToolResultEvent
    | ReasoningEvent
    | CompletedEvent
    | ContentDeltaEvent,
    Field(discriminator="kind"),
]


def event_to_message(event: BaseEvent) -> AnyMessage | None:
    """Return the transcript message an event stands for, if it stands for one.

    Replaying these messages after a run rebuilds what the model saw: tool
    calls, their results, and the final answer. A run that stopped on a
    clarification ends with the clarified call's result (its question), so the
    user's reply can follow it directly. Every other event (reasoning, deltas,
    status updates, the `ClarificationNeededEvent` itself) adds nothing.
    A reply's reasoning is an event of its own: `events_to_messages` puts the two
    together.

    Args:
        event: An event streamed from a run.

    Returns:
        A `ToolCallMessage` for a `ToolCallingEvent`, a `ToolCallResultMessage`
        for a `ToolResultEvent`, an assistant `Message` for a
        `FinalAnswerEvent`, or `None` for any other event.
    """
    if isinstance(event, ToolCallingEvent):
        return ToolCallMessage(
            content=event.content or None, tool_calls=list(event.tool_calls)
        )
    if isinstance(event, ToolResultEvent):
        return ToolCallResultMessage(
            name=event.name,
            tool_call_id=event.tool_call_id,
            content=event.content,
            is_error=event.is_error,
        )
    if isinstance(event, FinalAnswerEvent):
        return Message(role="assistant", content=event.content)
    return None


def events_to_messages(events: Iterable[BaseEvent]) -> list[AnyMessage]:
    """The transcript messages of a run's events, each reply with its reasoning.

    Args:
        events: The events streamed from a run, in order.

    Returns:
        The message of each event that stands for one, as `event_to_message`
        gives it, with the text of the `ReasoningEvent` that came before it.
    """
    return attach_reasoning((event, event_to_message(event)) for event in events)


def attach_reasoning(
    items: Iterable[tuple[BaseEvent | None, AnyMessage | None]],
) -> list[AnyMessage]:
    """The messages of `items`, each reply with the reasoning that came before it.

    Args:
        items: Events in order, each with the message it stands for. The event is
            None for a message that came without one, and the message is None for
            an event that stands for none.

    Returns:
        The messages, in order. Reasoning whose reply is missing is dropped.
    """
    messages: list[AnyMessage] = []
    reasoning: ReasoningEvent | None = None
    for event, message in items:
        if isinstance(event, ReasoningEvent):
            reasoning = event
        if message is None:
            continue
        if (
            reasoning is not None
            and isinstance(event, (ToolCallingEvent, FinalAnswerEvent))
            and event.stream_id == reasoning.stream_id
        ):
            message = message.model_copy(update={"reasoning": reasoning.content})
        reasoning = None
        messages.append(message)
    return messages
