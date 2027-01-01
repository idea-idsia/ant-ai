from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from ant_ai.core.message import ToolCall, ToolCallResultMessage
from ant_ai.core.result import ClarificationNeededOutput, StepResult
from ant_ai.core.types import InvocationContext, State

if TYPE_CHECKING:
    from ant_ai.core.message import BaseMessage
    from ant_ai.tools.owner import ToolOwner

type WrapCall = Callable[
    [State, InvocationContext | None],
    AsyncIterator,
]

type ToolCallOutcome = ToolCallResultMessage | ClarificationNeededOutput
"""What one tool call ends with: its result, or a question for the user."""

type CallTool = Callable[
    [ToolCall, InvocationContext | None],
    Awaitable[ToolCallOutcome],
]


@dataclass(frozen=True)
class PostModelPass:
    """Hook accepted the result; continue with the original result."""

    result: StepResult


@dataclass(frozen=True)
class PostModelBlock:
    """Hook hard-blocked. Raise HookBlockedError immediately."""

    reason: str | None


@dataclass(frozen=True)
class PostModelRetry:
    """Hook requests a retry with the given critique injected into state."""

    reason: str | None


@dataclass(frozen=True)
class PostModelFallback:
    """Hook provides a pre-built safe result, bypassing further validation."""

    result: StepResult


type PostModelDecision = (
    PostModelPass | PostModelBlock | PostModelRetry | PostModelFallback
)


class AgentHook:
    """Base class for agent lifecycle hooks.

    Override only the methods you need — all defaults are no-ops so partial
    implementations work without any boilerplate.

    Lifecycle order per agent invocation:

        before_agent
          (loop)
            before_model
            model_view
            wrap_model_call → LLM
            after_model → PostModelDecision
            [for each tool call, in parallel] wrap_tool_call → tool
            [on retry: back to model_view, skipping before_model]
        after_agent

    Example:

        class ContentGuardrailHook(AgentHook):
            async def after_model(self, result, ctx):
                if "banned" in result.output.raw:
                    return PostModelRetry(reason="Contains banned content")
                return PostModelPass(result=result)
    """

    name: ClassVar[str] = "hook"

    stream_safe: ClassVar[bool] = False
    """Declares this hook safe for live token streaming despite overriding
    `after_model`/`wrap_model_call`. Set True only if your override always
    returns `PostModelPass` and never drops, delays, or rewrites events —
    otherwise tokens already streamed to the caller could need to be
    retracted, which isn't possible.

    Hooks that don't override either method don't need this: they're
    detected as stream-safe automatically (see `HookLayer.is_stream_safe()`).
    This flag only matters for hooks that do override one of them but know
    their override can't affect the outcome (e.g. read-only logging).
    """

    def bind_to(self, owner: ToolOwner) -> AgentHook:
        """Return the hook to run in the agent `owner`: by default this one.

        Called when the agent is built. Override it for a hook that depends on the
        agent, and return a copy: agents can share a hook.

        Args:
            owner: The agent; its tools and skills are not loaded yet.
        """
        return self

    async def before_agent(self, state: State, ctx: InvocationContext | None) -> None:
        """Called once before the agent starts processing.

        Args:
            state: Current agent state.
            ctx: Invocation context, or None if not available.
        """

    async def after_agent(self, state: State, ctx: InvocationContext | None) -> None:
        """Called once after the agent finishes (or is closed).

        Args:
            state: Current agent state.
            ctx: Invocation context, or None if not available.
        """

    async def before_model(self, state: State, ctx: InvocationContext | None) -> None:
        """Called once per outer loop step. Not called during retry attempts.

        Args:
            state: Current agent state.
            ctx: Invocation context, or None if not available.
        """

    async def after_model(
        self,
        result: StepResult,
        ctx: InvocationContext | None,
    ) -> PostModelDecision:
        """Called after each LLM step. Return a decision to control flow.

        Args:
            result: The step result produced by the LLM step.
            ctx: Invocation context, or None if not available.

        Returns:
            A `PostModelPass` to accept, `PostModelBlock` to raise an error,
            `PostModelRetry` to re-run the step with a critique, or
            `PostModelFallback` to substitute a safe pre-built result.
        """
        return PostModelPass(result=result)

    def model_view(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Return the conversation as the model should receive it: by default as it is.

        The state keeps the original messages. The result must depend only on
        `messages`: it is also used to tell what the model was sent before.

        Args:
            messages: The conversation, as the hooks before this one return it.

        Returns:
            One message for each of `messages`, in their order. Return a copy of a
            message to change it.
        """
        return messages

    async def wrap_model_call(
        self,
        call_next: WrapCall,
        state: State,
        ctx: InvocationContext | None,
    ) -> AsyncGenerator:
        """Wrapper around each individual LLM call.

        Must yield every item produced by `call_next`, or substitute its own.
        Yield a `StepResult` directly to short-circuit the LLM call entirely.

        Args:
            call_next: The next callable in the chain to delegate to.
            state: Current agent state.
            ctx: Invocation context, or None if not available.
        """
        async for item in call_next(state, ctx):
            yield item

    async def wrap_tool_call(
        self,
        call_next: CallTool,
        call: ToolCall,
        ctx: InvocationContext | None,
    ) -> ToolCallOutcome:
        """Wrapper around a single tool call.

        It runs once per call, in parallel for the calls of one turn.

        Return what `call_next` returns, a changed copy of it, or a result of
        your own without calling `call_next`, so the tool does not run. An
        exception raised here becomes an `ERROR: ...` result, as one raised by
        the tool does; the latter is already a result with `is_error` when
        `call_next` returns. The outcome always gets the id and the tool name
        of the call the model made, and the tool runs under that id.
        The `metadata` of a result is ignored.

        Args:
            call_next: Runs the call, through the next hook. Pass it a changed
                copy of `call` to run the tool with other arguments.
            call: The call: `call.id`, `call.function.name` and
                `call.function.arguments`, a JSON string.
            ctx: Invocation context, or None if not available.

        Returns:
            The result message of the call, or a `ClarificationNeededOutput`,
            which asks the user its question and ends the run.
        """
        return await call_next(call, ctx)
