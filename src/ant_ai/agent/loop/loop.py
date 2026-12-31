from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import aclosing
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from ant_ai.agent.loop.runner import StepRunner
from ant_ai.hooks import HookLayer

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from ant_ai.core.events import BaseEvent
    from ant_ai.core.result import StepResult
    from ant_ai.core.types import InvocationContext, State
    from ant_ai.steps import Step
    from ant_ai.tools.registry import ToolRegistry


class BaseAgentLoop(ABC, BaseModel):
    """
    Base class for all agent loop implementations.

    Subclasses implement `stream()` to define their reasoning strategy, and
    run its steps through `runner`, which applies the hooks. Before each model
    step, but not its retries, call `hooks.run_before_model()`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    hooks: HookLayer = Field(default_factory=HookLayer)
    max_retries: int = Field(default=3, ge=1)
    agent_key: tuple[str, str] | None = Field(
        default=None,
        description="Name and system prompt of the agent that runs the loop, which sets it.",
    )

    @property
    def runner(self) -> StepRunner:
        """Runs this loop's steps under its hooks."""
        return StepRunner(
            hooks=self.hooks, max_retries=self.max_retries, agent_key=self.agent_key
        )

    @abstractmethod
    def stream(
        self,
        state: State,
        ctx: InvocationContext | None,
        *,
        max_steps: int = 10,
        response_schema: type[BaseModel] | None = None,
    ) -> AsyncIterator[BaseEvent]: ...

    @abstractmethod
    def register_tool(self, registry: ToolRegistry) -> None:
        """Update internal steps to reflect a newly registered tool in registry."""
        ...

    async def _run_model_with_hooks(
        self,
        step: Step,
        state: State,
        ctx: InvocationContext | None,
        *,
        allow_streaming: bool = True,
    ) -> AsyncIterator[BaseEvent | StepResult]:
        """Run a model step under the hooks; see `StepRunner.run_model`."""
        async with aclosing(
            self.runner.run_model(step, state, ctx, allow_streaming=allow_streaming)
        ) as items:
            async for item in items:
                yield item
