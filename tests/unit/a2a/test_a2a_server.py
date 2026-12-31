from __future__ import annotations

import sys
from typing import Any

import pytest
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.applications import Starlette

from ant_ai.a2a.protocol import EXTENSION_URI
from ant_ai.a2a.server import A2AServer
from ant_ai.agent.agent import Agent
from ant_ai.workflow.workflow import END, START, Workflow
from tests.fakes import ScriptedLLM


@pytest.fixture
def server() -> A2AServer:
    card = AgentCard(
        name="Remote",
        description="Echoes things.",
        capabilities=AgentCapabilities(streaming=True),
        version="1.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
    )
    card.supported_interfaces.append(
        AgentInterface(protocol_binding="JSONRPC", url="http://localhost:9000/")
    )
    card.skills.append(
        AgentSkill(id="echo", name="echo", description="Echo skill", tags=["test"])
    )
    workflow = Workflow(max_steps=5)
    workflow.add_edge(START, END)
    return A2AServer(
        agent=Agent(name="Remote", system_prompt="s", llm=ScriptedLLM()),
        workflow=workflow,
        agent_card=card,
        host="127.0.0.1",
        port=9000,
        task_store=InMemoryTaskStore(),
    )


def test_servers_without_a_workflow_do_not_share_the_default_one():
    agent = Agent(name="a", system_prompt="s", llm=ScriptedLLM())
    first, second = (A2AServer(agent=agent, agent_card=AgentCard()) for _ in range(2))

    first.workflow.add_node("extra", lambda *_: None)

    assert "extra" not in second.workflow.nodes


@pytest.mark.parametrize("app", ["fastapi_app", "starlette_app"])
def test_both_apps_serve_the_given_agent_card(server, app):
    response = TestClient(getattr(server, app)()).get("/.well-known/agent-card.json")

    assert response.status_code == 200
    data = response.json()
    assert (data["name"], data["description"], data["version"]) == (
        "Remote",
        "Echoes things.",
        "1.0",
    )
    assert [s["id"] for s in data["skills"]] == ["echo"]
    assert data["capabilities"]["streaming"] is True
    assert [e["uri"] for e in data["capabilities"]["extensions"]] == [EXTENSION_URI]
    assert data["defaultInputModes"] == data["defaultOutputModes"] == ["text"]


class _FakeUvicorn:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.runs: list[dict[str, Any]] = []

    def run(self, app, host, port) -> None:
        if self.error:
            raise self.error
        self.runs.append({"app": app, "host": host, "port": port})


@pytest.mark.parametrize(
    ("use_fastapi", "app_type"), [(True, FastAPI), (False, Starlette)]
)
def test_serve_runs_the_chosen_app_on_the_configured_address(
    monkeypatch, server, use_fastapi, app_type
):
    uvicorn = _FakeUvicorn()
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)

    server.serve(use_fastapi=use_fastapi)

    (run,) = uvicorn.runs
    assert isinstance(run["app"], app_type)
    assert (run["host"], run["port"]) == ("127.0.0.1", 9000)


def test_serve_raises_when_uvicorn_is_missing(monkeypatch, server):
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    with pytest.raises(ImportError, match="Uvicorn is not installed"):
        server.serve()


def test_serve_wraps_startup_failure_in_runtime_error(monkeypatch, server):
    monkeypatch.setitem(sys.modules, "uvicorn", _FakeUvicorn(OSError("port in use")))
    with pytest.raises(
        RuntimeError, match=r"Failed to start the server: .*port in use"
    ):
        server.serve()
