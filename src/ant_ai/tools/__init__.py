from importlib import import_module
from typing import TYPE_CHECKING, Any

from ant_ai.tools.owner import ToolOwner
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import Tool, ToolError, tool, truncate

if TYPE_CHECKING:
    from ant_ai.tools.mcp_tools import MCPStdioServer, mcp_tools_from_url
else:

    def __getattr__(name: str) -> Any:
        """Load the MCP names on first use, as importing `mcp` is slow."""
        if name in ("MCPStdioServer", "mcp_tools_from_url"):
            return getattr(import_module("ant_ai.tools.mcp_tools"), name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Tool",
    "ToolError",
    "tool",
    "mcp_tools_from_url",
    "MCPStdioServer",
    "ToolRegistry",
    "ToolOwner",
    "truncate",
]


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
