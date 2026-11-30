from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
import uvicorn
from mcp.server.mcpserver import Context, MCPServer

from tests.integration.support import bound_socket, port_of, stop_server


def _server() -> MCPServer[Any]:
    mcp: MCPServer[Any] = MCPServer("remote")

    @mcp.tool(name="greet", description="Greet someone")
    def greet(name: str) -> str:
        return f"Hello, {name}!"

    @mcp.tool(name="note", description="Answer in plain text", structured_output=False)
    def note() -> str:
        return "plain"

    @mcp.tool(name="fail", description="Always fails")
    def fail() -> str:
        raise ValueError("nothing to see here")

    @mcp.tool(name="authorization", description="Echo the Authorization header")
    def authorization(ctx: Context) -> str:
        request = ctx.request_context.request
        return request.headers.get("authorization", "") if request else ""

    return mcp


@pytest.fixture(params=["http", "sse"])
async def mcp_server(request: pytest.FixtureRequest) -> AsyncIterator[tuple[str, str]]:
    """An in-process MCP server; yields `(url, transport)`."""
    transport: str = request.param
    mcp = _server()
    app = mcp.sse_app() if transport == "sse" else mcp.streamable_http_app()
    sock = bound_socket()
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    async with asyncio.timeout(5):
        while not server.started:
            await asyncio.sleep(0.02)
    path = "sse" if transport == "sse" else "mcp"
    yield f"http://127.0.0.1:{port_of(sock)}/{path}", transport
    await stop_server(server, task)
