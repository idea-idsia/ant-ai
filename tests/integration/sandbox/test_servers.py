"""One app that serves an agent over A2A and ACP, with a container per session."""

from __future__ import annotations

import json
import subprocess
from typing import Any

import httpx
import pytest
import websockets
from a2a.types import AgentCapabilities, AgentCard, AgentInterface
from starlette.applications import Starlette

from ant_ai import Agent, Workflow
from ant_ai.a2a import A2AServer
from ant_ai.acp import ACPServer
from ant_ai.core.events import FinalAnswerEvent
from ant_ai.sandbox import Sandbox
from ant_ai.sandbox.integrations import DockerBackend
from ant_ai.sandbox.sessions import SandboxSession, SessionSandboxes
from ant_ai.tools.builtins import ShellTool
from ant_ai.workflow import END, START
from tests.fakes import ScriptedLLM
from tests.integration.support import bound_socket, serving

pytestmark = [pytest.mark.docker, pytest.mark.xdist_group("docker")]


async def _shell(agent: Any, state: Any, ctx: Any) -> Any:
    """Answer with the output of the message, run as a command."""
    command = state.messages[-1].content
    ran = await agent.registry["ShellTool_run"].ainvoke(command=command)
    yield FinalAnswerEvent(content=ran["stdout"])


def _running(name: str) -> bool:
    ran = subprocess.run(
        ["docker", "ps", "--quiet", "--filter", f"name={name}"], capture_output=True
    )
    return bool(ran.stdout)


async def _over_a2a(client: httpx.AsyncClient, context_id: str, command: str) -> str:
    response = await client.post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "SendMessage",
            "params": {
                "message": {
                    "messageId": command,
                    "contextId": context_id,
                    "role": "ROLE_USER",
                    "parts": [{"text": command}],
                }
            },
        },
        headers={"A2A-Version": "1.0"},
    )
    history = response.json()["result"]["task"]["history"]
    return history[-1]["parts"][0]["text"]


async def _over_acp(url: str, command: str) -> str:
    async with websockets.connect(url) as ws:

        async def rpc(method: str, params: dict[str, Any]) -> tuple[Any, str]:
            request = {"jsonrpc": "2.0", "id": method, "method": method}
            await ws.send(json.dumps({**request, "params": params}))
            said = ""
            while (message := json.loads(await ws.recv())).get("id") != method:
                said += message["params"]["update"]["content"]["text"]
            return message["result"], said

        await rpc("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        session, _ = await rpc("session/new", {"cwd": "/tmp", "mcpServers": []})
        prompt = [{"type": "text", "text": command}]
        _, said = await rpc(
            "session/prompt", {"sessionId": session["sessionId"], "prompt": prompt}
        )
        return said


async def test_sessions_have_files_of_their_own_until_the_server_stops():
    backends: list[DockerBackend] = []

    def make(session: SandboxSession) -> Sandbox:
        backends.append(DockerBackend("ubuntu:24.04"))
        return Sandbox(backends[-1])

    sandboxes = SessionSandboxes(make)
    agent = Agent(
        name="coder", system_prompt="p", llm=ScriptedLLM(), tools=[ShellTool()]
    )
    workflow = (
        Workflow()
        .add_node("shell", _shell)
        .add_edge(START, "shell")
        .add_edge("shell", END)
    )
    card = AgentCard(
        name="coder",
        version="1.0",
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", url="http://coder/")
        ],
    )
    a2a = A2AServer(agent=agent, workflow=workflow, agent_card=card, sandbox=sandboxes)
    acp = ACPServer(agent=agent, workflow=workflow, sandbox=sandboxes)
    app = Starlette(
        routes=[*a2a.starlette_app().routes, *acp.starlette_app().routes],
        lifespan=sandboxes.lifespan,
    )
    write = "uname -s; echo {0} >> {0}; ls"
    # `serving` does not run it.
    lifespan = app.router.lifespan_context(app)
    async with lifespan, serving(app, bound_socket()) as port:
        base = f"127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=f"http://{base}", timeout=60) as client:
            assert await _over_a2a(client, "1", write.format("one")) == "Linux\none\n"
            assert await _over_a2a(client, "2", write.format("two")) == "Linux\ntwo\n"
            said = await _over_acp(f"ws://{base}/acp/ws", write.format("three"))
            assert said == "Linux\nthree\n"
            assert await _over_a2a(client, "1", "ls; true") == "one\n"
            assert len(backends) == 3

            subprocess.run(["docker", "kill", backends[0].name], capture_output=True)
            assert await _over_a2a(client, "1", "ls; echo new") == "new\n"
            assert await _over_a2a(client, "2", "ls; echo kept") == "two\nkept\n"
    assert len(backends) == 4
    assert not any(_running(backend.name) for backend in backends)
