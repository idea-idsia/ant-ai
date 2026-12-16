from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ant_ai.core.events import ClarificationNeededEvent, HandoffEvent, ToolResultEvent
from ant_ai.core.result import (
    ClarificationNeededOutput,
    HandoffOutput,
    StepResult,
    ToolOutput,
    Transition,
    TransitionAction,
)

if TYPE_CHECKING:
    from ant_ai.core.events import BaseEvent
    from ant_ai.core.message import ToolCallResultMessage


class ToolResults:
    """Collects the outcomes of a `ToolStep`'s calls into its events and `StepResult`."""

    def __init__(self) -> None:
        self._results: list[dict[str, Any]] = []
        self._clarifications: list[ClarificationNeededOutput] = []
        self._handoffs: list[HandoffOutput] = []
        self._handed_off: bool = False

    def add(
        self, outcome: ToolCallResultMessage | ClarificationNeededOutput | HandoffOutput
    ) -> ToolResultEvent | None:
        """Record `outcome`; return its `ToolResultEvent`, or None for a
        clarification or a handoff, which are answered once every call is in."""
        if isinstance(outcome, ClarificationNeededOutput):
            self._clarifications.append(outcome)
            return None
        if isinstance(outcome, HandoffOutput):
            self._handoffs.append(outcome)
            return None
        self._results.append(
            {
                "tool_call_id": outcome.tool_call_id,
                "name": outcome.name,
                "content": outcome.content,
                "is_error": outcome.is_error,
            }
        )
        return ToolResultEvent(
            content=outcome.content or "",
            tool_call_id=outcome.tool_call_id,
            name=outcome.name,
            is_error=outcome.is_error,
        )

    def answer_clarifications(self) -> list[BaseEvent]:
        """Answer each clarified call with its question and return the events."""
        # A clarified call is answered with its own question. Without a result
        # the assistant's `tool_calls` turn would be left dangling, and the
        # user's reply on resume would be rejected by chat-completion APIs.
        events: list[BaseEvent] = []
        for clarification in self._clarifications:
            self._results.append(
                {
                    "tool_call_id": clarification.tool_call_id,
                    "name": clarification.tool_name,
                    "content": clarification.question,
                    "is_error": False,
                }
            )
            events.append(
                ToolResultEvent(
                    content=clarification.question,
                    tool_call_id=clarification.tool_call_id,
                    name=clarification.tool_name,
                )
            )
            events.append(
                ClarificationNeededEvent(
                    content=clarification.question,
                    metadata={
                        "tool_call_id": clarification.tool_call_id,
                        "name": clarification.tool_name,
                    },
                )
            )
        return events

    def answer_handoffs(self) -> list[BaseEvent]:
        """Answer the handoff calls and return the events.

        A single handoff is answered with the transfer, its result message
        carries the target in its metadata, and the step ends. The agent cannot
        hand off to two agents at once, nor while it asks the user a question:
        such handoffs are refused as errors, so the model can choose again (or
        the user answers first).
        """
        if len(self._handoffs) == 1 and not self._clarifications:
            return self._accept(self._handoffs[0])
        if self._clarifications:
            reason = "this step also asks the user a question"
        else:
            reason = "hand off to one agent at a time, not " + ", ".join(
                h.target for h in self._handoffs
            )
        return [self._refuse(h, f"Not handed off: {reason}.") for h in self._handoffs]

    def _accept(self, handoff: HandoffOutput) -> list[BaseEvent]:
        self._handed_off = True
        content = f"Transferred to {handoff.target}."
        if handoff.note:
            content += f" Note: {handoff.note}"
        metadata = {"handoff": handoff.target, "note": handoff.note}
        self._results.append(
            {
                "tool_call_id": handoff.tool_call_id,
                "name": handoff.tool_name,
                "content": content,
                "is_error": False,
                "metadata": metadata,
            }
        )
        return [
            ToolResultEvent(
                content=content,
                tool_call_id=handoff.tool_call_id,
                name=handoff.tool_name,
                metadata=dict(metadata),
            ),
            HandoffEvent(
                content=handoff.note,
                target=handoff.target,
                metadata={
                    "tool_call_id": handoff.tool_call_id,
                    "name": handoff.tool_name,
                },
            ),
        ]

    def _refuse(self, handoff: HandoffOutput, message: str) -> BaseEvent:
        content = f"ERROR: {message}"
        self._results.append(
            {
                "tool_call_id": handoff.tool_call_id,
                "name": handoff.tool_name,
                "content": content,
                "is_error": True,
            }
        )
        return ToolResultEvent(
            content=content,
            tool_call_id=handoff.tool_call_id,
            name=handoff.tool_name,
            is_error=True,
        )

    def step_result(self) -> StepResult:
        """The `StepResult`: `END` if a call needs clarification or handed off,
        else back to the LLM."""
        return StepResult(
            output=ToolOutput(results=tuple(self._results)),
            transition=Transition(action=TransitionAction.END)
            if self._clarifications or self._handed_off
            else Transition(action=TransitionAction.CONTINUE, next_step="llm"),
        )
