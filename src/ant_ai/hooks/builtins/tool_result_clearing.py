from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import ClassVar

from pydantic import BaseModel, Field

from ant_ai.core.message import BaseMessage, ToolCallMessage, ToolCallResultMessage
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks.protocol import AgentHook, WrapCall

_CLEARED = "[Result cleared. Call the tool again if you need it.]"


class ToolResultClearingHook(AgentHook, BaseModel):
    """Replaces the content of old tool results with a short note in what the model receives.

    The calls, their arguments and their ids stay, and the state keeps the full
    results. Old results are cleared together, once they hold `min_tokens`, so the
    start of the conversation, and the provider's cache of it, stays the same from
    one clearing to the next. Results of the last tool calls are never cleared.

    Example:

        ```python
        hook = ToolResultClearingHook(min_tokens=20_000, keep_last=4)
        agent = Agent(llm=llm, tools=[...], hooks=[hook])
        ```
    """

    name: ClassVar[str] = "tool_result_clearing"

    # Only the input to the model changes, never its output.
    stream_safe: ClassVar[bool] = True

    min_tokens: int = Field(
        default=20_000,
        gt=0,
        description=(
            "Clear when the old results not cleared yet reach this many tokens, "
            "estimated at 4 characters each."
        ),
    )
    keep_last: int = Field(
        default=4,
        ge=0,
        description="Number of most recent tool results always sent in full.",
    )
    keep_tools: set[str] = Field(
        default_factory=set,
        description=(
            "Names of the tools whose results are never cleared, as the model sees "
            "them (`Namespace_method` for a class-based tool). "
            "They do not count towards `keep_last`."
        ),
    )

    async def wrap_model_call(
        self,
        call_next: WrapCall,
        state: State,
        ctx: InvocationContext | None,
    ) -> AsyncGenerator:
        """Call the model on a copy of `state` whose old tool results are cleared.

        Args:
            call_next: The next callable in the chain to delegate to.
            state: Current agent state; its messages are kept as they are.
            ctx: Invocation context, or None if not available.
        """
        if cleared := self._cleared(state.messages):
            state = state.model_copy(
                update={
                    "messages": [
                        m.model_copy(update={"content": _CLEARED})
                        if i in cleared
                        else m
                        for i, m in enumerate(state.messages)
                    ]
                }
            )
        async for item in call_next(state, ctx):
            yield item

    def _cleared(self, messages: list[BaseMessage]) -> set[int]:
        """Indexes of the results to clear.

        Goes through the model calls of the conversation, one before each assistant
        message and the one about to be made, and decides at each from the messages
        it had. Later messages do not change those decisions, so no progress has to
        be kept between calls.
        """
        cleared: set[int] = set()
        waiting: list[int] = []
        last_call: int = 0
        for i, message in enumerate([*messages, None]):
            if message is None or message.role == "assistant":
                old: list[int] = [
                    r
                    for r in waiting[: max(0, len(waiting) - self.keep_last)]
                    if r < last_call
                ]
                if sum(len(messages[r].content or "") for r in old) >= (
                    4 * self.min_tokens
                ):
                    cleared.update(old)
                    waiting = waiting[len(old) :]
            if isinstance(message, ToolCallMessage):
                last_call = i
            elif isinstance(message, ToolCallResultMessage) and self._clearable(
                message
            ):
                waiting.append(i)
        return cleared

    def _clearable(self, result: ToolCallResultMessage) -> bool:
        """Whether clearing `result` is allowed and makes it shorter."""
        return result.name not in self.keep_tools and len(result.content or "") > len(
            _CLEARED
        )
