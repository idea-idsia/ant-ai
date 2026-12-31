from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import httpx
import pytest
import websockets
from a2a.types import AgentCard
from starlette.applications import Starlette

from ant_ai import Agent, Workflow
from ant_ai.a2a import A2AServer
from ant_ai.acp.server import ACPServer, build_acp_ws_route
from ant_ai.core.events import FinalAnswerEvent
from ant_ai.workflow import END, START
from tests.fakes import ScriptedLLM
from tests.integration.support import bound_socket, serving


def _ws_app() -> Starlette:
    agent = MagicMock()
    agent.name = "TestAgent"
    agent.tools = []
    workflow = MagicMock()

    async def _stream(**_):
        yield FinalAnswerEvent(content="hi there")

    workflow.stream = _stream
    return Starlette(routes=[build_acp_ws_route(agent, workflow)])


@pytest.fixture
async def acp_ws_url() -> AsyncIterator[str]:
    async with serving(_ws_app(), bound_socket()) as port:
        yield f"ws://127.0.0.1:{port}/acp/ws"


async def _rpc(ws, request_id: int, method: str, params: dict) -> tuple[dict, list]:
    """Send a request; return its response and the notifications before it."""
    await ws.send(
        json.dumps(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
    )
    notifications: list[dict] = []
    while True:
        message = json.loads(await ws.recv())
        if message.get("id") == request_id:
            return message, notifications
        notifications.append(message)


async def test_a_prompt_over_websocket_streams_updates_before_its_response(
    acp_ws_url,
):
    async with websockets.connect(acp_ws_url) as ws:
        init, _ = await _rpc(
            ws, 1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}}
        )
        session, _ = await _rpc(ws, 2, "session/new", {"cwd": "/tmp", "mcpServers": []})
        response, notifications = await _rpc(
            ws,
            3,
            "session/prompt",
            {
                "sessionId": session["result"]["sessionId"],
                "prompt": [{"type": "text", "text": "hello"}],
            },
        )

    assert init["result"]["agentInfo"]["name"] == "TestAgent"
    assert response["result"]["stopReason"] == "end_turn"
    assert [n["params"]["update"] for n in notifications] == [
        {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": "hi there"},
        }
    ]


@pytest.mark.parametrize(
    "routes",
    [
        lambda agent: [build_acp_ws_route(agent)],
        lambda agent: ACPServer(agent=agent).starlette_app().routes,
    ],
    ids=["route", "server"],
)
async def test_an_agent_served_without_a_workflow_answers_a_prompt(routes):
    agent = Agent(name="a", system_prompt="s", llm=ScriptedLLM("hello"))
    async with (
        serving(Starlette(routes=routes(agent)), bound_socket()) as port,
        websockets.connect(f"ws://127.0.0.1:{port}/acp/ws") as ws,
    ):
        await _rpc(ws, 1, "initialize", {"protocolVersion": 1})
        session, _ = await _rpc(ws, 2, "session/new", {"cwd": "/tmp", "mcpServers": []})
        response, notifications = await _rpc(
            ws,
            3,
            "session/prompt",
            {
                "sessionId": session["result"]["sessionId"],
                "prompt": [{"type": "text", "text": "hi"}],
            },
        )

    assert response["result"]["stopReason"] == "end_turn"
    texts = [n["params"]["update"]["content"]["text"] for n in notifications]
    assert "".join(texts) == "hello"


async def test_websocket_closes_when_the_socket_bridge_cannot_start(
    acp_ws_url, monkeypatch
):
    async def _boom(**_):
        raise OSError("no file descriptors available")

    monkeypatch.setattr(asyncio, "open_connection", _boom)

    async with websockets.connect(acp_ws_url) as ws:
        with pytest.raises(websockets.exceptions.ConnectionClosed):
            await ws.recv()


@pytest.mark.parametrize("a2a_first", [True, False])
async def test_one_app_serves_acp_and_a2a(a2a_first):
    a2a = A2AServer(
        agent=Agent(name="a", system_prompt="", llm=ScriptedLLM()),
        workflow=Workflow().add_edge(START, END),
        agent_card=AgentCard(name="a"),
    )
    routes = [a2a.starlette_app().routes, _ws_app().routes]
    ordered = routes if a2a_first else routes[::-1]
    app = Starlette(routes=[route for part in ordered for route in part])
    async with serving(app, bound_socket()) as port:
        async with websockets.connect(f"ws://127.0.0.1:{port}/acp/ws") as ws:
            init, _ = await _rpc(
                ws, 1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}}
            )
        assert init["result"]["agentInfo"]["name"] == "TestAgent"
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            for path in ("/tasks/missing", "/tenant/tasks/missing"):
                response = await client.get(path, headers={"A2A-Version": "1.0"})
                assert response.json()["error"]["status"] == "NOT_FOUND"
