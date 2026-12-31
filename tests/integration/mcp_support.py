"""An in-process MCP server for the integration tests, which records its requests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import uvicorn
from mcp import MCPError
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import (
    INVALID_PARAMS,
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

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

    @mcp.tool(name="refuse", description="Always answers with a protocol error")
    def refuse() -> str:
        raise MCPError(INVALID_PARAMS, "unknown city")

    @mcp.tool(name="report.full", description="Several blocks")
    def report() -> CallToolResult:
        return CallToolResult(
            content=[
                ImageContent(type="image", data="aGk=", mime_type="image/png"),
                TextContent(type="text", text="part 1"),
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(uri="file:///a.txt", text="part 2"),
                ),
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(uri="file:///b.bin", blob="aGk="),
                ),
                ResourceLink(type="resource_link", name="log", uri="file:///c.log"),
            ]
        )

    @mcp.tool(name="authorization", description="Echo the Authorization header")
    def authorization(ctx: Context) -> str:
        request = ctx.request_context.request
        return request.headers.get("authorization", "") if request else ""

    return mcp


@dataclass
class RemoteMCP:
    """A running server, and the MCP method and headers of each request it got.

    A request without a body, such as the GET of an SSE stream, has its HTTP method.
    """

    url: str
    transport: Literal["http", "sse"]
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list)

    @property
    def methods(self) -> list[str]:
        return [method for method, _ in self.requests]


def _recording(app: ASGIApp, remote: RemoteMCP, old_protocol: bool) -> ASGIApp:
    async def recorded(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await app(scope, receive, send)
        request = Request(scope, receive)
        body: bytes = await request.body() if request.method == "POST" else b""
        method: str = json.loads(body)["method"] if body else request.method
        remote.requests.append((method, dict(request.headers)))
        if old_protocol and method == "server/discover":
            # An SSE server accepts the message, and here never answers it.
            status: int = 202 if remote.transport == "sse" else 400
            return await PlainTextResponse("", status)(scope, receive, send)

        unread: list[Message] = [{"type": "http.request", "body": body}]

        async def replay() -> Message:
            return unread.pop() if unread else await receive()

        await app(scope, replay, send)

    return recorded


@asynccontextmanager
async def serving_mcp(
    transport: Literal["http", "sse"] = "http", *, old_protocol: bool = False
) -> AsyncGenerator[RemoteMCP]:
    """Serve the test tools; `old_protocol` does not know the 2026-07-28 one.

    It refuses a request for that one over HTTP, and ignores it over SSE.
    """
    mcp = _server()
    app = mcp.sse_app() if transport == "sse" else mcp.streamable_http_app()
    sock = bound_socket()
    path: str = "sse" if transport == "sse" else "mcp"
    remote = RemoteMCP(f"http://127.0.0.1:{port_of(sock)}/{path}", transport)
    server = uvicorn.Server(
        uvicorn.Config(
            _recording(app, remote, old_protocol),
            log_level="warning",
            lifespan="on",
        )
    )
    task = asyncio.create_task(server.serve(sockets=[sock]))
    async with asyncio.timeout(5):
        while not server.started:
            await asyncio.sleep(0.02)
    try:
        yield remote
    finally:
        await stop_server(server, task)
