from __future__ import annotations

from collections.abc import AsyncIterator
from functools import partial
from inspect import isasyncgenfunction
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ant_ai.hooks.protocol import (
    AgentHook,
    CallTool,
    PostModelBlock,
    PostModelDecision,
    PostModelFallback,
    PostModelPass,
    PostModelRetry,
    WrapCall,
)

if TYPE_CHECKING:
    from ant_ai.core.message import BaseMessage
    from ant_ai.core.result import StepResult
    from ant_ai.core.types import InvocationContext, State


class HookLayer(BaseModel):
    """Orchestrates all registered hooks at each agent lifecycle point.

    Before hooks run in registration order (inward); after hooks run in
    reverse order (outward). For hooks [A, B, C] the call order is:
    A.before → B.before → C.before → [core] → C.after → B.after → A.after

    `wrap_model_call` and `wrap_tool_call` follow the same onion pattern,
    building an ASGI-style chain where each hook wraps the next.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    hooks: list[AgentHook] = Field(
        default_factory=list,
        description="Hooks to run at each lifecycle point, in registration order.",
    )

    @field_validator("hooks")
    @classmethod
    def _reject_step_wrappers(cls, hooks: list[AgentHook]) -> list[AgentHook]:
        """Reject a `wrap_tool_call` written for 1.19 or earlier, which wrapped the step."""
        for hook in hooks:
            if isasyncgenfunction(hook.wrap_tool_call):
                raise ValueError(
                    f"{type(hook).__name__}.wrap_tool_call must return the result of "
                    "one tool call, not yield the items of the tool step: "
                    "`async def wrap_tool_call(self, call_next, call, ctx)`."
                )
        return hooks

    def is_empty(self) -> bool:
        """Returns True when no hooks are registered."""
        return not self.hooks

    def is_stream_safe(self) -> bool:
        """Returns True when no registered hook can retry/block/fall back a response.

        A hook that doesn't override `after_model` or `wrap_model_call` is
        safe automatically — it can't affect the outcome. A hook that does
        override either is unsafe unless it explicitly declares
        `stream_safe = True` (see `AgentHook.stream_safe`), since such a hook
        may need the complete response to decide, and tokens already
        streamed to a client cannot be retracted.
        """
        return all(
            h.stream_safe
            or (
                type(h).after_model is AgentHook.after_model
                and type(h).wrap_model_call is AgentHook.wrap_model_call
            )
            for h in self.hooks
        )

    async def run_before_agent(
        self, state: State, ctx: InvocationContext | None
    ) -> None:
        """Runs `before_agent` on all hooks in registration order."""
        for h in self.hooks:
            await h.before_agent(state, ctx)

    async def run_after_agent(
        self, state: State, ctx: InvocationContext | None
    ) -> None:
        """Runs `after_agent` on all hooks in reverse registration order."""
        for h in reversed(self.hooks):
            await h.after_agent(state, ctx)

    async def run_before_model(
        self, state: State, ctx: InvocationContext | None
    ) -> None:
        """Runs `before_model` on all hooks in registration order."""
        for h in self.hooks:
            await h.before_model(state, ctx)

    async def run_after_model(
        self,
        result: StepResult,
        ctx: InvocationContext | None,
    ) -> PostModelDecision:
        """Runs `after_model` on all hooks and merges their decisions.

        Uses worst-verdict-wins: Fallback > Block > Retry > Pass. Returns
        `PostModelPass` directly when no hooks are registered.

        Args:
            result: The step result produced by the LLM step.
            ctx: Invocation context, or None if not available.

        Returns:
            The merged decision from all hooks.
        """
        if self.is_empty():
            return PostModelPass(result=result)

        decisions: list[PostModelDecision] = []
        for h in reversed(self.hooks):
            decisions.append(await h.after_model(result, ctx))

        return _merge_decisions(decisions, result)

    def model_view(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Runs `model_view` on all hooks in registration order.

        Raises:
            ValueError: If a hook adds or removes messages.
        """
        view: list[BaseMessage] = messages
        for h in self.hooks:
            view = h.model_view(view)
            if len(view) != len(messages):
                raise ValueError(
                    f"model_view of {type(h).__name__} must return one message for each it gets"
                )
        return view

    def wrap_model_call(self, core: WrapCall) -> WrapCall:
        """Chains all `wrap_model_call` hooks around `core`, outermost-first.

        They get the state with the messages of `model_view`.

        Args:
            core: The innermost callable to wrap.

        Returns:
            A callable with all hooks layered around `core`.
        """
        wrapped: WrapCall = core
        for hook in reversed(self.hooks):
            wrapped = partial(hook.wrap_model_call, wrapped)

        def viewed(state: State, ctx: InvocationContext | None) -> AsyncIterator:
            view: list[BaseMessage] = self.model_view(state.messages)
            if view is not state.messages:
                state = state.model_copy(update={"messages": view})
            return wrapped(state, ctx)

        return viewed

    def wrap_tool_call(self, core: CallTool) -> CallTool:
        """Chains the `wrap_tool_call` hooks around `core`, outermost-first.

        Hooks that do not override it are left out of the chain.

        Args:
            core: Runs a single tool call.

        Returns:
            A callable with the hooks layered around `core`.
        """
        wrapped: CallTool = core
        for hook in reversed(self.hooks):
            if type(hook).wrap_tool_call is not AgentHook.wrap_tool_call:
                wrapped = partial(hook.wrap_tool_call, wrapped)
        return wrapped


def _merge_decisions(
    decisions: list[PostModelDecision],
    result: StepResult,
) -> PostModelDecision:
    """Merges multiple hook decisions with worst-severity-wins.

    Priority order: Fallback > Block > Retry > Pass. Block and Retry reasons
    are joined with newlines when multiple hooks return the same verdict.

    Args:
        decisions: Decisions collected from each hook's `after_model`.
        result: The original step result, used as the `PostModelPass` payload.

    Returns:
        The single winning decision.
    """
    fallback = next((d for d in decisions if isinstance(d, PostModelFallback)), None)
    if fallback is not None:
        return fallback

    for verdict in (PostModelBlock, PostModelRetry):
        matching = [d for d in decisions if isinstance(d, verdict)]
        if matching:
            return verdict(reason=_joined_reasons(matching))

    return PostModelPass(result=result)


def _joined_reasons(decisions: list[PostModelBlock | PostModelRetry]) -> str | None:
    """Join the non-empty reasons of `decisions` with newlines, or None if there are none."""
    reasons: list[str] = [d.reason for d in decisions if d.reason]
    return "\n".join(reasons) if reasons else None
