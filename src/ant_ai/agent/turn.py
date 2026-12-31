from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ant_ai.core.events import (
    ClarificationNeededEvent,
    FinalAnswerEvent,
    MaxStepsReachedEvent,
)
from ant_ai.observer import obs
from ant_ai.steps.tracing import agent_span

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine

    from pydantic import BaseModel

    from ant_ai.agent.loop.loop import BaseAgentLoop
    from ant_ai.core.events import BaseEvent
    from ant_ai.core.result import StopReason
    from ant_ai.core.types import InvocationContext, State
    from ant_ai.hooks.layer import HookLayer


async def stream_turn(
    agent_name: str,
    hooks: HookLayer,
    loop: BaseAgentLoop,
    state: State,
    *,
    max_steps: int,
    ctx: InvocationContext | None,
    response_schema: type[BaseModel] | None,
) -> AsyncGenerator[BaseEvent]:
    """Run one agent turn through `loop` between the agent-level hooks."""
    usage = state.context_usage
    if usage is not None and usage.agent != loop.agent_key:
        # Its system prompt and tools are not those of this agent.
        state.context_usage = None
    with obs.bind(
        session_id=ctx.session_id if ctx else "",
        agent_name=agent_name,
    ):
        async with agent_span(agent_name):
            await hooks.run_before_agent(state, ctx)
            try:
                async for event in loop.stream(
                    state,
                    ctx,
                    max_steps=max_steps,
                    response_schema=response_schema,
                ):
                    if event.origin.agent is None:
                        event.origin.agent = agent_name
                    if ctx is not None and event.session_id is None:
                        event.session_id = ctx.session_id
                    yield event
            finally:
                await hooks.run_after_agent(state, ctx)


async def run_end(events: AsyncIterator[BaseEvent]) -> tuple[StopReason, str]:
    """Why the run of `events` ended, and its answer or, if it needs input, its question."""
    end: tuple[StopReason, str] | None = None
    questions: list[str] = []
    async for event in events:
        if isinstance(event, FinalAnswerEvent):
            end = ("answer", event.content)
        elif isinstance(event, MaxStepsReachedEvent):
            end = ("max_steps", "")
        elif isinstance(event, ClarificationNeededEvent):
            # Several tools of one step can each ask something.
            questions.append(event.content)
            end = ("needs_input", "\n".join(questions))
    if end is None:
        raise RuntimeError("The agent ended without an answer.")
    return end


def run_blocking[R](call: Callable[[], Coroutine[Any, Any, R]], error: str) -> R:
    """Run `call` to its end; raise `error` if an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(call())
    raise RuntimeError(error)
