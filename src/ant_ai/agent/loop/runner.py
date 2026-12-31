from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ant_ai.agent.loop.transcript import record_context_usage
from ant_ai.core.events import FinalAnswerEvent, ToolCallingEvent
from ant_ai.core.exceptions import HookBlockedError, HookMaxRetriesError
from ant_ai.core.message import Message
from ant_ai.core.result import LLMOutput, StepResult
from ant_ai.hooks import (
    PostModelBlock,
    PostModelFallback,
    PostModelPass,
    PostModelRetry,
)
from ant_ai.observer import obs

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from ant_ai.core.events import BaseEvent
    from ant_ai.core.response import TokenUsage
    from ant_ai.core.types import InvocationContext, State
    from ant_ai.hooks import HookLayer, PostModelDecision, WrapCall
    from ant_ai.steps import Step


def _reported_usage(events: list[BaseEvent]) -> TokenUsage | None:
    """The tokens of the model call that produced `events`."""
    for event in events:
        if isinstance(event, ToolCallingEvent | FinalAnswerEvent):
            return event.usage
    return None


@dataclass(frozen=True)
class StepRunner:
    """Runs the steps of a loop under the hook contract.

    A model step goes through `wrap_model_call` and `after_model`, whose
    verdict passes, replaces, blocks or retries the response with a critique;
    a tool step goes through `wrap_tool_call`. Every step is observed.
    """

    hooks: HookLayer
    max_retries: int = 3
    agent_key: tuple[str, str] | None = None

    @property
    def streaming(self) -> bool:
        """Whether model steps stream deltas live: unless a hook needs whole responses.

        Such a hook overrides `after_model`/`wrap_model_call` beyond the no-op
        default; tokens already streamed to a client cannot be retracted.
        """
        return self.hooks.is_stream_safe()

    async def run_tools(
        self, step: Step, state: State, ctx: InvocationContext | None
    ) -> AsyncIterator[BaseEvent | StepResult]:
        """Yield the events of a tool step through `wrap_tool_call`, then its result."""
        async for item in self.observe(
            step, self.hooks.wrap_tool_call(step.run)(state, ctx)
        ):
            yield item

    async def run_model(
        self,
        step: Step,
        state: State,
        ctx: InvocationContext | None,
        *,
        allow_streaming: bool = True,
    ) -> AsyncGenerator[BaseEvent | StepResult]:
        """Yields buffered events then StepResult, always going through the hook path.

        When streaming is active and allowed for this call, invokes the
        step's `stream()` method (live token deltas) instead of `run()`
        (whole-response), mirroring `ChatLLM`'s own `ainvoke`/`stream` split.
        `allow_streaming=False` forces the whole-response path regardless of
        `streaming` — used for steps whose output may be silently
        rewritten afterward (e.g. structured-output coercion), where
        streaming live would be misleading.

        The tokens the model reports are kept in `state.context_usage`.
        """
        use_stream = allow_streaming and self.streaming
        run_call: WrapCall = (
            getattr(step, "stream", step.run) if use_stream else step.run
        )
        wrapped: WrapCall = self.hooks.wrap_model_call(run_call)
        if use_stream:
            async for item in self._stream_wrapped(step, wrapped, state, ctx):
                yield item
            return
        events, result = await self.consume(step, wrapped, state, ctx)
        prompt: TokenUsage | None = _reported_usage(events)
        events, result = await self._apply_hooks(
            step, wrapped, state, ctx, events, result
        )
        record_context_usage(state, prompt, _reported_usage(events), self.agent_key)
        for event in events:
            yield event
        yield result

    async def _stream_wrapped(
        self,
        step: Step,
        wrapped_run: WrapCall,
        state: State,
        ctx: InvocationContext | None,
    ) -> AsyncIterator[BaseEvent | StepResult]:
        """Forward a step's events live, without buffering, on the hook-safe path.

        Still runs `after_model` for lifecycle-contract correctness, but the
        decision must be PostModelPass: a retry/block/fallback verdict here
        would mean `is_stream_safe()` was wrong after tokens were already
        irrevocably sent to the caller, which must fail loudly rather than
        silently drop or duplicate output.
        """
        result: StepResult | None = None
        usage: TokenUsage | None = None
        async for item in self.observe(step, wrapped_run(state, ctx)):
            if isinstance(item, StepResult):
                result = item
            else:
                usage = _reported_usage([item]) or usage
                yield item

        if result is None:
            raise RuntimeError("Step produced no result")

        decision: PostModelDecision = await self.hooks.run_after_model(result, ctx)
        if not isinstance(decision, PostModelPass):
            raise RuntimeError(
                "Hook requested retry/block/fallback on a streamed response "
                "after tokens were already forwarded to the caller. This "
                "indicates HookLayer.is_stream_safe() incorrectly reported "
                "the hook chain as stream-safe."
            )
        record_context_usage(state, usage, usage, self.agent_key)
        yield decision.result

    async def consume(
        self,
        step: Step,
        wrapped_run: WrapCall,
        state: State,
        ctx: InvocationContext | None,
    ) -> tuple[list[BaseEvent], StepResult]:
        """Consume a wrapped step callable, buffering all events and extracting the StepResult."""
        events: list[BaseEvent] = []
        result: StepResult | None = None

        async for item in self.observe(step, wrapped_run(state, ctx)):
            if isinstance(item, StepResult):
                result: StepResult = item
            else:
                events.append(item)

        if result is None:
            raise RuntimeError("Step produced no result")
        return events, result

    async def _apply_hooks(
        self,
        step: Step,
        wrapped_run: WrapCall,
        state: State,
        ctx: InvocationContext | None,
        buffered_events: list[BaseEvent],
        result: StepResult,
    ) -> tuple[list[BaseEvent], StepResult]:
        """
        Run ``after_model`` hooks and handle decisions.

        On RETRY: if the budget is not yet spent, append the failed response
        and critique to a running retry state and re-run the model (bypassing
        ``before_model``). When ``retries_used >= max_retries``, raise
        ``HookMaxRetriesError`` immediately — no separate post-loop check.
        On BLOCK: raise ``HookBlockedError`` immediately.
        On FALLBACK: return the pre-built result directly.
        """
        current_events: list[BaseEvent] = buffered_events
        current_result: StepResult = result
        retry_state: State = state.model_copy(deep=True)
        retries_used: int = 0

        while True:
            decision: PostModelDecision = await self.hooks.run_after_model(
                current_result, ctx
            )
            match decision:
                case PostModelPass(result=r):
                    return current_events, r
                case PostModelFallback(result=r):
                    return [], r
                case PostModelBlock(reason=reason):
                    raise HookBlockedError(f"Hook blocked response: {reason}")
                case PostModelRetry(reason=reason):
                    if retries_used >= self.max_retries:
                        raise HookMaxRetriesError(
                            f"Hook still failing after {self.max_retries} repair attempts. "
                            f"Last reason: {reason}"
                        )
                    critique = (
                        reason or "Your previous response was invalid. Please revise."
                    )
                    current_events, current_result = await self._retry_with_critique(
                        step, wrapped_run, retry_state, current_result, critique, ctx
                    )
                    retries_used += 1

    async def _retry_with_critique(
        self,
        step: Step,
        wrapped_run: WrapCall,
        retry_state: State,
        previous_result: StepResult,
        critique: str,
        ctx: InvocationContext | None,
    ) -> tuple[list[BaseEvent], StepResult]:
        """Append the failed response and critique to retry_state, then re-run.

        Mutates retry_state in-place so each successive retry sees the full
        correction history: failed_0, critique_0, failed_1, critique_1, ...
        """
        if not isinstance(previous_result.output, LLMOutput):
            raise TypeError(
                f"Expected LLMOutput for retry, got {type(previous_result.output).__name__}"
            )
        retry_state.add_message(
            Message(
                role="assistant",
                content=previous_result.output.raw,
                reasoning=previous_result.output.reasoning,
            )
        )
        retry_state.add_message(
            Message(role="user", content=f"[Validation feedback]\n{critique}")
        )

        return await self.consume(step, wrapped_run, retry_state, ctx)

    async def observe(
        self,
        step: Step,
        items: AsyncIterator[BaseEvent | StepResult],
    ) -> AsyncIterator[BaseEvent | StepResult]:
        result: StepResult | None = None

        await obs.event("step.start", step=step.name)
        try:
            async for item in items:
                if isinstance(item, StepResult):
                    result: StepResult = item
                yield item
        except Exception as exc:
            await obs.exception("step.error", exc, step=step.name)
            raise

        if result is None:
            raise RuntimeError("Step produced no result")
        await obs.event(
            "step.end",
            step=step.name,
            transition=str(result.transition.action),
        )
