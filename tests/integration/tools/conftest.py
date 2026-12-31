from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from tests.integration.mcp_support import serving_mcp


@pytest.fixture(params=["http", "sse"])
async def mcp_server(request: pytest.FixtureRequest) -> AsyncIterator[tuple[str, str]]:
    """An in-process MCP server; yields `(url, transport)`."""
    async with serving_mcp(request.param) as remote:
        yield remote.url, remote.transport
