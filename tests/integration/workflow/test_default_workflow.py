from __future__ import annotations

import acp.core
import pytest
from a2a.types import AgentCard
from fastapi.testclient import TestClient

from ant_ai.a2a import A2AServer
from ant_ai.acp import ACPServer
from ant_ai.agent.agent import Agent
from tests.fakes import ScriptedLLM
from tests.unit.acp.support import FakeClient, new_session, prompt


def _ask_a2a(agent: Agent, monkeypatch: pytest.MonkeyPatch) -> str:
    server = A2AServer(agent=agent, workflow=None, agent_card=AgentCard(name="a"))
    message = {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "hi"}]}
    response = TestClient(server.starlette_app()).post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "SendMessage",
            "params": {"message": message},
        },
        headers={"A2A-Version": "1.0"},
    )
    (artifact,) = response.json()["result"]["task"]["artifacts"]
    return "".join(part["text"] for part in artifact["parts"])


def _ask_acp_over_stdio(agent: Agent, monkeypatch: pytest.MonkeyPatch) -> str:
    client = FakeClient()

    async def one_prompt(adapter, **_):
        adapter.on_connect(client)
        await prompt(adapter, await new_session(adapter), "hi")

    monkeypatch.setattr(acp.core, "run_agent", one_prompt)
    ACPServer(agent=agent, workflow=None).serve_stdio()
    return "".join(client.messages)


@pytest.mark.parametrize("ask", [_ask_a2a, _ask_acp_over_stdio], ids=["a2a", "acp"])
def test_a_server_given_none_as_workflow_runs_the_agent(monkeypatch, ask):
    agent = Agent(name="a", system_prompt="s", llm=ScriptedLLM("hello"))

    assert ask(agent, monkeypatch) == "hello"
