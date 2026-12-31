from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pathlib import Path

    from ant_ai.core.message import BaseMessage
    from ant_ai.hooks import CallTool
    from ant_ai.llm.protocol import ChatLLM
    from ant_ai.tools.tool import Tool


@runtime_checkable
class ToolOwner(Protocol):
    """What a tool or a hook may know of its agent (see `Tool.bind_to`, `AgentHook.bind_to`)."""

    name: str
    llm: ChatLLM

    @property
    def readable_dirs(self) -> list[Path]:
        """Directories outside the workspace the agent's tools may read, such as its skills'."""
        ...

    def model_view(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """`messages` as the agent's hooks let the model see them."""
        ...

    def delegable_tools(self) -> dict[str, Tool]:
        """The tools the agent can hand to a subagent, by name."""
        ...

    def hooked(self, call_tool: CallTool) -> CallTool:
        """`call_tool` wrapped in the agent's `wrap_tool_call` hooks."""
        ...
