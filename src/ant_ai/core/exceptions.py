from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ant_ai.core.result import StopReason


class HookBlockedError(Exception):
    """Raised when a hook returns BLOCK — the response must not be used."""


class HookMaxRetriesError(Exception):
    """Raised when the retry loop exhausts all attempts and the hook still fails."""


class NoAnswerError(Exception):
    """Raised for the answer of a run that ended without one.

    `stop_reason` is `"max_steps"` if the run used all its steps, or
    `"needs_input"` if a tool asked the user something, which is in `question`.
    """

    def __init__(self, stop_reason: StopReason, question: str | None = None) -> None:
        self.stop_reason: StopReason = stop_reason
        self.question: str | None = question
        super().__init__(
            f"The agent needs an answer to go on: {question}"
            if stop_reason == "needs_input"
            else "The agent used all its steps without an answer."
        )
