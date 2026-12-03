"""Small workflows shared by the unit and integration workflow tests."""

from __future__ import annotations

from ant_ai.core.types import State
from ant_ai.workflow.workflow import END, START, Workflow


class NamedAgent:
    """The workflow only reads the agent's name; nodes get it as is."""

    name = "dummy"


async def noop(agent, state: State, ctx) -> None:
    return None


def my_router(agent, state: State, ctx):
    if state.messages:
        return "B"
    return "END"


def linear_workflow() -> Workflow:
    """START -> A -> END."""
    return Workflow().add_node("A", noop).add_edge(START, "A").add_edge("A", END)


def conditional_workflow() -> Workflow:
    """START -> A -> <my_router> -> B or END; B -> END."""
    return (
        Workflow()
        .add_node("A", noop)
        .add_node("B", noop)
        .add_edge(START, "A")
        .add_conditional_edge("A", my_router)
        .add_edge("B", END)
    )
