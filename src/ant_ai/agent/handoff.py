from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ant_ai.agent.agent_tool import valid_tool_name
from ant_ai.core.result import HandoffOutput
from ant_ai.tools.tool import Tool

if TYPE_CHECKING:
    from ant_ai.agent.base import BaseAgent


class HandoffNote(BaseModel):
    note: str = Field(
        default="",
        description="What the next agent should know that the conversation "
        "does not already say. It sees the whole conversation.",
    )


class HandoffTool(Tool):
    """The tool `BaseAgent.as_handoff()` returns; calling it hands off to `target`."""

    target: str = Field(default="", description="Name of the agent that takes over.")


def agent_as_handoff(
    agent: BaseAgent, *, name: str | None, description: str | None
) -> HandoffTool:
    """Return a tool that hands the conversation to `agent`; see `BaseAgent.as_handoff()`."""
    target: str = agent.name
    tool_name = valid_tool_name(name or f"transfer_to_{target}", "as_handoff")

    async def run(note: str = "") -> HandoffOutput:
        return HandoffOutput(target=target, note=note)

    handoff = HandoffTool._from_function(
        run,
        name=tool_name,
        description=description
        or (
            f"Hand the conversation to {target}: {agent.description} "
            f"You stop here, and {target} answers from now on."
        ),
        args_model=HandoffNote,
    )
    assert isinstance(handoff, HandoffTool)
    handoff.target = target
    return handoff
