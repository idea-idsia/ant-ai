from __future__ import annotations

import asyncio

import mcp.types
import pytest

from ant_ai.tools import ToolError, mcp_tools_from_url
from tests.integration.mcp_support import serving_mcp


async def test_discovers_and_calls_remote_tools(mcp_server):
    url, transport = mcp_server
    tools = await mcp_tools_from_url(url, transport=transport)
    assert {t.name for t in tools} == {
        "greet",
        "note",
        "fail",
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
