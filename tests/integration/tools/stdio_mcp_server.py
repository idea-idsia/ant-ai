"""A stdio MCP server for the tests: keeps a counter and reports its cwd and env."""

import os
from typing import Any

from mcp.server.mcpserver import Context, MCPServer

mcp: MCPServer[Any] = MCPServer("local")
calls: list[int] = []


@mcp.tool(name="count", description="Count the calls made to this process")
def count() -> int:
    calls.append(1)
    return len(calls)


@mcp.tool(name="where", description="The process's cwd and GREETING variable")
def where() -> str:
    return f"{os.getcwd()}|{os.environ.get('GREETING', '')}"


@mcp.tool(name="protocol", description="The protocol version of the connection")
def protocol(ctx: Context) -> str:
    return ctx.protocol_version or ""


if __name__ == "__main__":
    mcp.run("stdio")
