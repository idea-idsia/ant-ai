from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import partial
from typing import Any, Literal

import anyio
import mcp
from loguru import logger
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from ant_ai.tools.tool import Tool, ToolError, to_tool_name

type _Connect = Callable[[], AbstractAsyncContextManager[mcp.Client]]


def _block_text(block: mcp.types.ContentBlock) -> str:
    """The text of an MCP content block, or a note of what it was if it has none."""
    match block:
        case mcp.types.TextContent():
            return block.text
        case mcp.types.EmbeddedResource(
            resource=mcp.types.TextResourceContents(text=text)
        ):
            return text
        case mcp.types.EmbeddedResource():
            return f"[resource left out: {block.resource.uri}]"
        case mcp.types.ResourceLink():
            return f"[resource: {block.name} {block.uri}]"
        case _:
            return f"[{block.type} left out: {block.mime_type}]"


def _to_tool(
    mcp_tool: mcp.types.Tool,
    connect: _Connect,
    namespace: str | None,
    unwrap_result: bool,
) -> Tool:
    """A `Tool` that calls `mcp_tool` on the client `connect` gives."""

    async def _call_mcp(**kwargs: Any) -> Any:
        result: mcp.types.CallToolResult | Exception
        async with connect() as client:
            # Raised in here, the error would be hidden in an `ExceptionGroup`.
            try:
                result = await client.call_tool(mcp_tool.name, arguments=kwargs)
            except Exception as exc:
                result = exc
        if isinstance(result, Exception):
            raise result

        if not unwrap_result:
            return result

        text: str = "\n".join(_block_text(b) for b in result.content)
        if result.is_error:
            raise ToolError(text or f"MCP tool '{mcp_tool.name}' failed")

        if result.structured_content not in (None, {}):
            return result.structured_content

        return text

    name: str = f"{namespace}_{mcp_tool.name}" if namespace else mcp_tool.name
    tool = Tool(
        name=to_tool_name(name),
        description=mcp_tool.description or "",
        parameters={"type": "object", **mcp_tool.input_schema},
    )
    tool._func = _call_mcp
    return tool


async def _list_tools(client: mcp.Client) -> list[mcp.types.Tool]:
    """The tools of all pages of the server's listing."""
    tools: list[mcp.types.Tool] = []
    cursor: str | None = None
    while True:
        page: mcp.types.ListToolsResult = await client.list_tools(cursor=cursor)
        tools += page.tools
        cursor = page.next_cursor
        if not cursor:
            return tools


@asynccontextmanager
async def _remote_client(
    url: str,
    transport: Literal["http", "sse"],
    headers: dict[str, str] | None,
    mode: str = "auto",
    discovered: mcp.types.DiscoverResult | None = None,
) -> AsyncGenerator[mcp.Client]:
    """A connected client that sends `headers` on every request.

    `mode` and `discovered` are the protocol an HTTP server speaks, if known.
    """
    if transport == "sse":
        # SSE belongs to the old protocol, and some servers never answer a
        # request for the new one.
        async with mcp.Client(
            sse_client(url, headers=headers),
            mode="legacy",
            validate_tool_results=False,
        ) as client:
            yield client
        return
    # Given a URL, `mcp.Client` takes no headers, so it gets the transport.
    async with (
        create_mcp_http_client(headers=headers) as http_client,
        mcp.Client(
            streamable_http_client(url, http_client=http_client),
            mode=mode,
            prior_discover=discovered,
            validate_tool_results=False,
        ) as client,
    ):
        yield client


async def mcp_tools_from_url(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    transport: Literal["http", "sse"] = "http",
    namespace: str | None = None,
    unwrap_result: bool = True,
) -> list[Tool]:
    """
    Connect to an MCP server and adapt its tools into `Tool` objects.

    - `url`: MCP server endpoint, e.g. "http://localhost:8000/mcp"
    - `headers`: Optional HTTP headers (useful for authentication).
    - `transport`: `"http"` (default, streamable HTTP) or `"sse"` (Server-Sent Events).
    - `namespace`: optional prefix for tool names, e.g. "weather" for "weather_get_forecast"
    - `unwrap_result`:
        * if True: return structuredContent or the text of all content blocks
        * if False: return the full `CallToolResult`

    Example:

        tools = await mcp_tools_from_url("http://localhost:8000/mcp", namespace="remote")
        agent = Agent(tools=tools, ...)  # your agent just sees Tool objects
    """
    async with _remote_client(url, transport, headers) as client:
        listed: list[mcp.types.Tool] = await _list_tools(client)
        discovered: mcp.types.DiscoverResult | None = client.session.discover_result
        mode: str = client.protocol_version if discovered else "legacy"
    # Each call opens a short-lived connection, so the tools stay self-contained.
    # It uses the protocol found here instead of asking the server again.
    connect = partial(_remote_client, url, transport, headers, mode, discovered)
    return [_to_tool(t, connect, namespace, unwrap_result) for t in listed]


def _is_protocol_refusal(exc: Exception) -> bool:
    """Whether the server answered that it does not speak the old protocol."""
    if isinstance(exc, ExceptionGroup):
        return any(_is_protocol_refusal(e) for e in exc.exceptions)
    return isinstance(exc, mcp.MCPError) and exc.code in (
        mcp.types.UNSUPPORTED_PROTOCOL_VERSION,
        mcp.types.METHOD_NOT_FOUND,
    )


class MCPStdioServer:
    """An MCP server run as a subprocess and spoken to over its stdin/stdout.

    The process starts with :meth:`open` and keeps running, so the server keeps
    its state between tool calls, until :meth:`close`. The command is run
    directly, without a shell.

    Example:

        server = MCPStdioServer("npx", ["-y", "@modelcontextprotocol/server-memory"])
        tools = await server.open()
        agent = Agent(tools=tools, ...)
        ...
        await server.close()
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        self._params = mcp.StdioServerParameters(
            command=command, args=args or [], env=env, cwd=cwd
        )
        self._client: mcp.Client | None = None
        self._scope = anyio.CancelScope()
        self._task: asyncio.Task[None] | None = None

    async def open(
        self, *, namespace: str | None = None, unwrap_result: bool = True
    ) -> list[Tool]:
        """Start the server and return its tools.

        Raises:
            OSError: If the command cannot be started.
        """
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        # The connection is entered and exited in a task of its own: its
        # transport must be closed by the task that opened it.
        self._scope = anyio.CancelScope()
        self._task = asyncio.create_task(self._run(ready))
        try:
            await ready
            async with self._live_client() as client:
                listed: list[mcp.types.Tool] = await _list_tools(client)
        except BaseException:
            await self.close()
            raise
        return [
            _to_tool(t, self._live_client, namespace, unwrap_result) for t in listed
        ]

    async def close(self) -> None:
        """Stop the server; its tools fail from then on."""
        if self._task is None:
            return
        # Not `Task.cancel`, which would also interrupt the stopping of the process.
        self._scope.cancel()
        # Unlike `await self._task`, does not cancel the task if `close` is cancelled.
        await asyncio.wait([self._task])
        try:
            self._task.result()
        except Exception:
            logger.exception(
                "mcp: stdio server '{}' did not stop cleanly", self._params.command
            )

    async def _run(self, ready: asyncio.Future[None]) -> None:
        with self._scope:
            await self._connect(ready)
        if not ready.done():
            ready.set_exception(
                ToolError(f"MCP server '{self._params.command}' was closed")
            )

    async def _connect(self, ready: asyncio.Future[None]) -> None:
        # The old protocol first: asked for the new one, some old servers exit
        # or never answer, while most new servers still speak the old.
        try:
            return await self._serve("legacy", ready)
        except Exception as exc:
            if ready.done():
                raise
            refusal: Exception = exc
        if _is_protocol_refusal(refusal):
            try:
                return await self._serve("auto", ready)
            except Exception:
                if ready.done():
                    raise
        ready.set_exception(refusal)

    async def _serve(self, mode: str, ready: asyncio.Future[None]) -> None:
        """Run the process and its client until cancelled, setting `ready` once connected."""
        try:
            async with mcp.Client(
                self._params, mode=mode, validate_tool_results=False
            ) as client:
                self._client = client
                ready.set_result(None)
                await anyio.sleep_forever()
        finally:
            self._client = None

    @asynccontextmanager
    async def _live_client(self) -> AsyncGenerator[mcp.Client]:
        if self._client is None:
            raise ToolError(f"MCP server '{self._params.command}' is not running")
        yield self._client
