"""Workflows of agents that hand the conversation to each other.

`handoff_workflow(triage, billing)` builds the whole workflow from the agents'
`as_handoff()` tools. Its parts can also be wired by hand, next to other nodes.
Each agent is a node named after it (`agent_node`), each node's edge follows
the handoff its agent made (`handoff_router`), and the run starts at the agent
that holds the conversation (`current_agent_router`):

    wf = (
        Workflow(max_steps=10)
        .add_node("triage", agent_node(triage))
        .add_node("billing", agent_node(billing))
        .add_conditional_edge(START, current_agent_router("triage", "billing"))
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

from ant_ai.agent.handoff import HandoffTool
from ant_ai.core.message import ToolCallResultMessage, last_handoff
from ant_ai.workflow.workflow import END, START, Workflow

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
    state as it goes. The agent the workflow was invoked with runs in place of
    `agent` if it has the same name: a server may extend the agent it was given,
    as an ACP session does with the tools of its MCP servers.

    Args:
        agent: The agent to run.
        max_steps: Step budget of each run of the agent.

    Returns:
        A node action for `Workflow.add_node`.

    Raises:
        ValueError: `max_steps` is less than 1.
    """
    # An agent that adds no message would leave the handoff *to* it last, and
    # its router would take that for a handoff it made.
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    async def node(
        given: BaseAgent, state: State, ctx: InvocationContext | None
    ) -> AsyncIterator[BaseEvent]:
        runner = given if given.name == agent.name else agent
        # aclosing: an early exit closes the run now, so its after_agent hooks run.
        async with aclosing(
            runner.stream(state, max_steps=max_steps, ctx=ctx)
        ) as events:
            async for event in events:
                yield event

    node.__name__ = agent.name
    return node


def _handed_to(state: State) -> str | None:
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
        target = _handed_to(state)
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


class CurrentAgentRouter:
    """A router to the agent that holds the conversation; see `current_agent_router`."""

    def __init__(self, first: str, others: tuple[str, ...]) -> None:
        self.first: str = first
        self.destinations: list[str] = list(dict.fromkeys([first, *others]))
        self.__name__: str = "current_agent_router"

    def __call__(
        self, agent: BaseAgent, state: State, ctx: InvocationContext | None
    ) -> str:
        current = last_handoff(state.messages)
        return current if current in self.destinations else self.first


def current_agent_router(first: str, *others: str) -> CurrentAgentRouter:
    """A router to the agent the conversation was last handed to.

    Put it on `START`, so the user's next message goes to the agent that
    answered last (or that asked the user a question) instead of the first one:

        wf.add_conditional_edge(START, current_agent_router("triage", "billing"))

    Args:
        first: The agent that takes a conversation nobody handed off yet, or
            one handed to an agent that is not listed here.
        others: The other agents that can hold the conversation.

    Returns:
        A router for `Workflow.add_conditional_edge`.
    """
    return CurrentAgentRouter(first, others)


def handoff_workflow(
    first: BaseAgent,
    *others: BaseAgent,
    max_steps: int = 10,
    agent_max_steps: int = 10,
) -> Workflow:
    """A workflow of agents that hand the conversation to each other.

    Who can hand off to whom is read from the agents' `as_handoff()` tools, so
    add those before calling this. A new conversation starts at `first`, and
    the user's next messages go to the agent that holds it.

    Example:

        billing = Agent(name="billing", ...)
        triage = Agent(name="triage", ..., tools=[billing.as_handoff()])
        billing.add_tool(triage.as_handoff())

        workflow = handoff_workflow(triage, billing)
        state = await workflow.ainvoke(triage, state=state)

    Args:
        first: The agent that takes a new conversation.
        others: The agents it can be handed to.
        max_steps: How many agents can run, one after the other, for one
            message of the user; one more raises `RuntimeError`.
        agent_max_steps: Step budget of each run of an agent.

    Returns:
        The workflow, to run with `first` as its agent.

    Raises:
        ValueError: An agent hands off to one that was not passed, no agent
            hands off to one that was, or two agents have the same name.
    """
    agents: list[BaseAgent] = [first, *others]
    names: list[str] = [a.name for a in agents]
    targets: dict[str, list[str]] = {
        a.name: [t.target for t in a.registry.tools if isinstance(t, HandoffTool)]
        for a in agents
    }
    for name, handed in targets.items():
        if missing := [t for t in handed if t not in names]:
            raise ValueError(
                f"Agent '{name}' hands off to {', '.join(map(repr, missing))}, "
                "which is not in the workflow: pass it too."
            )
    for other in others:
        if not any(other.name in handed for handed in targets.values()):
            raise ValueError(
                f"No agent hands off to '{other.name}': add its `as_handoff()` "
                "to the tools of one that should."
            )

    workflow = Workflow(max_steps=max_steps)
    for a in agents:
        workflow.add_node(a.name, agent_node(a, max_steps=agent_max_steps))
        workflow.add_conditional_edge(a.name, handoff_router(*targets[a.name]))
    return workflow.add_conditional_edge(START, current_agent_router(*names))
