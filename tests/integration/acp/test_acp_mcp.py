from __future__ import annotations

import pytest
from acp.schema import HttpHeader, HttpMcpServer, SseMcpServer

from ant_ai import Agent
from ant_ai.acp.server import ACPAdapter
from tests.fakes import ScriptedLLM, call
from tests.integration.mcp_support import serving_mcp
from tests.integration.support import single_node_workflow
from tests.unit.acp.support import FakeClient, new_session, prompt


@pytest.mark.parametrize(
    ("transport", "server_type"), [("http", HttpMcpServer), ("sse", SseMcpServer)]
)
async def test_the_headers_of_a_session_reach_its_mcp_server(transport, server_type):
    llm = ScriptedLLM(call("authorization"), "done")
    agent = Agent(name="a", system_prompt="s", llm=llm)
    adapter = ACPAdapter(agent=agent, workflow=single_node_workflow())
    adapter.on_connect(FakeClient())

    async with serving_mcp(transport) as remote:
        server = server_type(
            type=transport,
            name="m",
            url=remote.url,
            headers=[HttpHeader(name="Authorization", value="Bearer t")],
        )
        session_id = await new_session(adapter, mcp_servers=[server])
        await prompt(adapter, session_id, "who am I?")

    assert llm.requests[1].contents[-1] == '{"result": "Bearer t"}'
    assert {h.get("authorization") for _, h in remote.requests} == {"Bearer t"}
