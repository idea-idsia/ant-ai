from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from ant_ai.core.exceptions import NoAnswerError
from ant_ai.core.message import BaseMessage, Message
from ant_ai.core.types import State

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ant_ai.core.response import TokenUsage
    from ant_ai.core.result import StopReason


@dataclass(frozen=True, kw_only=True)
class RunResult[T]:
    """What one `BaseAgent.run()` produced."""

    stop_reason: StopReason
    """Why the run ended: `"answer"`, `"max_steps"` or `"needs_input"`."""
    state: State
    """The conversation after the run. Pass it to the next `run()` to continue."""
    usage: TokenUsage | None = None
    """Tokens of all the model calls of the run, those of subagents and of the
    built-in hooks included. None if the model does not report them. Agents
    called over A2A are not counted."""
    question: str | None = None
    """What the agent needs to know, when `stop_reason` is `"needs_input"`."""
    _output: T | None = None

    @property
    def output(self) -> T:
        """The answer: text, or an instance of the `response_schema` of the run.

        Raises:
            NoAnswerError: If the run ended without an answer.
        """
        if self.stop_reason != "answer":
            raise NoAnswerError(self.stop_reason, self.question)
        return cast("T", self._output)


def run_state(
    prompt: str | Sequence[BaseMessage] | State, previous: State | None
) -> State:
    """The state a run starts from, which shares no message list with its arguments."""
    if isinstance(prompt, State):
        if previous is not None:
            raise TypeError("Pass the conversation either as `prompt` or as `state`.")
        previous, prompt = prompt, []
    new: Sequence[BaseMessage] = (
        [Message(role="user", content=prompt)] if isinstance(prompt, str) else prompt
    )
    base: State = previous if previous is not None else State()
    return base.model_copy(
        update={
            "messages": [*base.messages, *new],
            "artefacts": list(base.artefacts),
            "compression_context": None,
        }
    )
