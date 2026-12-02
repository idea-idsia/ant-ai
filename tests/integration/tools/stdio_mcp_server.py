"""A stdio MCP server for the tests: keeps a counter and reports its cwd and env."""

import os
from typing import Any

from mcp.server.mcpserver import MCPServer

mcp: MCPServer[Any] = MCPServer("local")
calls: list[int] = []


@mcp.tool(name="count", description="Count the calls made to this process")
def count() -> int:
    calls.append(1)
    return len(calls)


@mcp.tool(name="where", description="The process's cwd and GREETING variable")
def where() -> str:
    return f"{os.getcwd()}|{os.environ.get('GREETING', '')}"


if __name__ == "__main__":
    mcp.run("stdio")
