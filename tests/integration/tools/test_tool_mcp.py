from __future__ import annotations

import asyncio

import mcp.types
import pytest
from mcp import MCPError
from mcp.server import Server

from ant_ai.tools import ToolError, mcp_tools_from_url
from ant_ai.tools.mcp_tools import _list_tools
from tests.integration.mcp_support import serving_mcp


async def test_discovers_and_calls_remote_tools(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(url, transport=transport)
    assert {t.name for t in tools} == {
        "greet",
        "note",
        "fail",
        "refuse",
        "report_full",
        "authorization",
    }
    greet = next(t for t in tools if t.name == "greet")
    assert greet.description == "Greet someone"
    assert greet.parameters["required"] == ["name"]
    assert await greet.ainvoke(name="Alice") == {"result": "Hello, Alice!"}


async def test_namespace_prefixes_tool_names(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(url, transport=transport, namespace="remote")
    assert {t.name for t in tools} == {
        "remote_greet",
        "remote_note",
        "remote_fail",
        "remote_refuse",
        "remote_report_full",
        "remote_authorization",
    }
    greet = next(t for t in tools if t.name == "remote_greet")
    assert await greet.ainvoke(name="Bo") == {"result": "Hello, Bo!"}


async def test_text_only_result_is_returned_as_text(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(url, transport=transport)
    note = next(t for t in tools if t.name == "note")
    assert await note.ainvoke() == "plain"


async def test_every_content_block_reaches_the_model(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(url, transport=transport)
    report = next(t for t in tools if t.name == "report_full")
    assert await report.ainvoke() == (
        "[image left out: image/png]\n"
        "part 1\n"
        "part 2\n"
        "[resource left out: file:///b.bin]\n"
        "[resource: log file:///c.log]"
    )


async def test_unwrap_result_false_returns_the_raw_result(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(url, transport=transport, unwrap_result=False)
    greet = next(t for t in tools if t.name == "greet")
    result = await greet.ainvoke(name="Alice")
    assert isinstance(result, mcp.types.CallToolResult)
    assert result.structured_content == {"result": "Hello, Alice!"}


async def test_server_side_error_raises_tool_error(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(url, transport=transport)
    fail = next(t for t in tools if t.name == "fail")
    with pytest.raises(ToolError, match="Error executing tool fail"):
        await fail.ainvoke()


async def test_a_protocol_error_keeps_its_message(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(url, transport=transport)
    refuse = next(t for t in tools if t.name == "refuse")
    with pytest.raises(MCPError, match="unknown city"):
        await refuse.ainvoke()


async def test_every_page_of_the_listing_is_read():
    async def list_tools(ctx, params):
        page = int(params.cursor or 0) if params else 0
        return mcp.types.ListToolsResult(
            tools=[mcp.types.Tool(name=f"t{page}", input_schema={"type": "object"})],
            next_cursor=str(page + 1) if page < 2 else None,
        )

    async with mcp.Client(Server("paged", on_list_tools=list_tools)) as client:
        assert [t.name for t in await _list_tools(client)] == ["t0", "t1", "t2"]


async def test_headers_reach_the_server(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(
        url, transport=transport, headers={"Authorization": "Bearer t"}
    )
    auth = next(t for t in tools if t.name == "authorization")
    assert await auth.ainvoke() == {"result": "Bearer t"}


@pytest.mark.parametrize(
    ("transport", "old_protocol"), [("http", False), ("http", True), ("sse", False)]
)
async def test_every_request_carries_the_headers(transport, old_protocol):
    async with serving_mcp(transport, old_protocol=old_protocol) as remote:
        tools = await mcp_tools_from_url(
            remote.url, transport=transport, headers={"X-Key": "k"}
        )
        await tools[0].ainvoke(name="Alice")

    assert "tools/call" in remote.methods
    assert {headers.get("x-key") for _, headers in remote.requests} == {"k"}


@pytest.mark.parametrize(
    ("old_protocol", "handshakes"), [(False, 0), (True, 3)], ids=["new", "old"]
)
async def test_the_protocol_is_looked_up_once(old_protocol, handshakes):
    async with serving_mcp(old_protocol=old_protocol) as remote:
        tools = await mcp_tools_from_url(remote.url)
        answers = [await tools[0].ainvoke(name=name) for name in ("Al", "Bo")]

    assert answers == [{"result": "Hello, Al!"}, {"result": "Hello, Bo!"}]
    assert remote.methods.count("server/discover") == 1
    # An old server needs one on every connection: the listing and the two calls.
    assert remote.methods.count("initialize") == handshakes


@pytest.mark.parametrize("mcp_transport", ["http", "sse"])
async def test_a_call_does_not_list_the_tools_again(mcp_transport):
    async with serving_mcp(mcp_transport) as remote:
        tools = await mcp_tools_from_url(remote.url, transport=mcp_transport)
        await tools[0].ainvoke(name="Al")

    assert remote.methods.count("tools/call") == 1
    assert remote.methods.count("tools/list") == 1


async def test_an_sse_server_is_only_asked_for_the_old_protocol():
    async with serving_mcp("sse", old_protocol=True) as remote:
        async with asyncio.timeout(5):
            tools = await mcp_tools_from_url(remote.url, transport="sse")
            assert await tools[0].ainvoke(name="Al") == {"result": "Hello, Al!"}

    assert "server/discover" not in remote.methods
    assert remote.methods.count("initialize") == 2


async def test_unreachable_server_raises():
    with pytest.raises(ExceptionGroup) as info:
        await mcp_tools_from_url("http://127.0.0.1:1/mcp")
    assert info.group_contains(Exception, match="connection")
