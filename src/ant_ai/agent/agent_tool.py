from __future__ import annotations

import re
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ant_ai.core.events import (
    ClarificationNeededEvent,
    FinalAnswerEvent,
    MaxStepsReachedEvent,
)
from ant_ai.core.message import Message
from ant_ai.core.types import InvocationContext, State
from ant_ai.tools.tool import Tool, ToolError, tool

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ant_ai.agent.base import BaseAgent

_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class SubagentTask(BaseModel):
    message: str = Field(
        description="The complete task. The subagent sees nothing else of the "
        "conversation, so include every detail it needs."
    )


@dataclass(frozen=True)
class AgentSource:
    """The agent a tool runs, and how `agent_as_tool` made the tool."""

    agent: BaseAgent
    name: str
    description: str
    max_steps: int

    def rebuild(self, agent: BaseAgent) -> Tool:
        """The same tool, running `agent` instead, such as a copy of this one."""
        return agent_as_tool(
            agent,
            name=self.name,
            description=self.description,
            max_steps=self.max_steps,
        )


def agent_tree(agent: BaseAgent) -> Iterator[BaseAgent]:
    """`agent` and the agents nested in it as tools, at any depth."""
    yield agent
    for nested in agent.registry.tools:
        if isinstance(nested._source, AgentSource):
            yield from agent_tree(nested._source.agent)


def agent_as_tool(
    agent: BaseAgent,
    *,
    name: str | None,
    description: str | None,
    max_steps: int,
) -> Tool:
    """Return `agent` as a tool of another agent; see `BaseAgent.as_tool()`."""
    if agent.planning:
        raise ValueError(
            f"Agent '{agent.name}' has planning=True: a subagent does not keep a plan."
        )
    tool_name: str = name or agent.name
    if not _TOOL_NAME.fullmatch(tool_name):
        raise ValueError(
            f"Tool name {tool_name!r} is not valid: use 1-64 letters, digits, "
            "`_` or `-`, e.g. `as_tool(name=...)`."
        )

    async def run(message: str, ctx: InvocationContext | None = None) -> str:
        state = State(messages=[Message(role="user", content=message)])
        # aclosing: an early exit closes the run now, so its after_agent hooks run.
        async with aclosing(
            agent.stream(state, max_steps=max_steps, ctx=ctx)
        ) as events:
            async for event in events:
                if isinstance(event, FinalAnswerEvent):
                    return event.content
                if isinstance(event, ClarificationNeededEvent):
                    raise ToolError(
                        f"{agent.name} needs more information: {event.content}"
                    )
                if isinstance(event, MaxStepsReachedEvent):
                    raise ToolError(
                        f"{agent.name} stopped after {max_steps} steps without an answer"
                    )
        raise ToolError(f"{agent.name} ended without an answer")

    tool_description: str = description or agent.description
    agent_tool: Tool = tool(
        name=tool_name, description=tool_description, args_model=SubagentTask
    )(run)
    agent_tool._source = AgentSource(agent, tool_name, tool_description, max_steps)
    return agent_tool
