"""Nodes and edges for agents that hand the conversation to each other.

Each agent is a node named after it (`agent_node`), and each node's edge is a
`handoff_router` that follows the handoff its agent made, if any:

    wf = (
        Workflow()
        .add_node("triage", agent_node(triage))
        .add_node("billing", agent_node(billing))
        .add_edge(START, "triage")
        .add_conditional_edge("triage", handoff_router("billing"))
        .add_conditional_edge("billing", handoff_router("triage"))
    )

The agents share the workflow's `State`, so the agent handed to continues the
same conversation, under its own system prompt. The workflow's `max_steps`
bounds how often they can hand off back and forth.
"""

from __future__ import annotations

from contextlib import aclosing
from typing import TYPE_CHECKING

from ant_ai.core.message import ToolCallResultMessage
from ant_ai.workflow.workflow import END

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from ant_ai.agent.base import BaseAgent
    from ant_ai.core.events import BaseEvent
    from ant_ai.core.types import InvocationContext, State


def agent_node(
    agent: BaseAgent, *, max_steps: int = 10
) -> Callable[[BaseAgent, State, InvocationContext | None], AsyncIterator[BaseEvent]]:
    """A workflow node that runs `agent` on the workflow's state.

    The node streams the agent's events, and the agent adds its messages to the
    state as it goes. The agent the workflow was invoked with is not used.

    Args:
        agent: The agent to run.
        max_steps: Step budget of each run of the agent.

    Returns:
        A node action for `Workflow.add_node`.
    """

    async def node(
        _: BaseAgent, state: State, ctx: InvocationContext | None
    ) -> AsyncIterator[BaseEvent]:
        # aclosing: an early exit closes the run now, so its after_agent hooks run.
        async with aclosing(
            agent.stream(state, max_steps=max_steps, ctx=ctx)
        ) as events:
            async for event in events:
                yield event

    node.__name__ = agent.name
    return node


def handed_to(state: State) -> str | None:
    """The agent the last message hands the conversation to, if it is a handoff."""
    last = state.messages[-1] if state.messages else None
    if isinstance(last, ToolCallResultMessage) and not last.is_error:
        target = last.metadata.get("handoff")
        return target if isinstance(target, str) else None
    return None


class HandoffRouter:
    """A router that follows the handoff that ended the node, if any; see `handoff_router`."""

    def __init__(self, targets: tuple[str, ...], default: str) -> None:
        self.targets: tuple[str, ...] = targets
        self.default: str = default
        self.__name__: str = "handoff_router"

    @property
    def destinations(self) -> list[str]:
        """Every node the router can return, for `render_workflow`."""
        return list(dict.fromkeys([*self.targets, self.default]))

    def __call__(
        self, agent: BaseAgent, state: State, ctx: InvocationContext | None
    ) -> str:
        target = handed_to(state)
        if target is None:
            return self.default
        if target not in self.targets:
            raise RuntimeError(
                f"The conversation was handed to '{target}', which this router "
                f"does not route to: add it to handoff_router({', '.join(map(repr, self.targets))})."
            )
        return target


def handoff_router(*targets: str, default: str = END) -> HandoffRouter:
    """A router to the node of the agent the last node handed the conversation to.

    Nodes are named after their agents, as `transfer_to_<name>` names the
    agent. When the node ended without a handoff (an answer, a question for the
    user, out of steps), the router returns `default`.

    Args:
        targets: The agents the node's agent can hand off to.
        default: Where to go without a handoff, by default `END`.

    Returns:
        A router for `Workflow.add_conditional_edge`. A handoff to an agent not
        in `targets` raises `RuntimeError` when the workflow runs.
    """
    return HandoffRouter(targets, default)
