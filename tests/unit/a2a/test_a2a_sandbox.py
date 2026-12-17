"""A server whose conversations each have a sandbox."""

from __future__ import annotations

from typing import Any

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
)
from fastapi.testclient import TestClient
from starlette.authentication import (
    AuthCredentials,
    AuthenticationBackend,
    SimpleUser,
)
from starlette.requests import HTTPConnection

from ant_ai import Agent, Workflow
from ant_ai.a2a import A2AServer, Colony
from ant_ai.core.events import FinalAnswerEvent
from ant_ai.workflow import END, START
from tests.fakes import ScriptedLLM
from tests.unit.sandbox._sessions import FakeSandboxes


class _ByName(AuthenticationBackend):
    async def authenticate(
        self, conn: HTTPConnection
    ) -> tuple[AuthCredentials, SimpleUser] | None:
        name = conn.headers.get("Authorization")
        return (AuthCredentials(), SimpleUser(name)) if name else None


def _card(name: str = "a", *, secured: bool = False) -> AgentCard:
    card = AgentCard(
        name=name,
        version="1.0",
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", url=f"http://{name}/")
        ],
    )
    if secured:
        card.security_schemes["key"].CopyFrom(
            SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer")
            )
        )
        card.security_requirements.append(SecurityRequirement(schemes={"key": {}}))
    return card


def _agent() -> Agent:
    return Agent(name="a", system_prompt="p", llm=ScriptedLLM())


def _workflow() -> Workflow:
    async def answer(agent: Any, state: Any, ctx: Any) -> Any:
        yield FinalAnswerEvent(content="done")

    return (
        Workflow()
        .add_node("answer", answer)
        .add_edge(START, "answer")
        .add_edge("answer", END)
    )


def _send(client: TestClient, context_id: str, caller: str = "") -> None:
    response = client.post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "SendMessage",
            "params": {
                "message": {
                    "messageId": f"{caller}-{context_id}",
                    "contextId": context_id,
                    "role": "ROLE_USER",
                    "parts": [{"text": "hi"}],
                }
            },
        },
        headers={"A2A-Version": "1.0", "Authorization": caller},
    )
    state = response.json()["result"]["task"]["status"]["state"]
    assert state == "TASK_STATE_COMPLETED", response.text


def test_no_caller_enters_the_sandbox_of_another():
    pool = FakeSandboxes()
    server = A2AServer(
        agent=_agent(),
        workflow=_workflow(),
        agent_card=_card(secured=True),
        auth=_ByName(),
        sandbox=pool,
    )
    with TestClient(server.starlette_app()) as client:
        for caller in ("alice", "bob", "alice"):
            _send(client, "../shared", caller)
        alice, bob = (fake.session for fake in pool.made)
        assert (alice.user_id, bob.user_id) == ("alice", "bob")
        assert alice.id != bob.id
        # Safe to mount a directory of that name.
        assert alice.id.isalnum()
        assert len(pool.open) == 2
    assert pool.open == []


def test_a_function_makes_a_sandbox_for_each_conversation():
    pool = FakeSandboxes()
    server = A2AServer(
        agent=_agent(), workflow=_workflow(), agent_card=_card(), sandbox=pool._make
    )
    with TestClient(server.fastapi_app()) as client:
        for context_id in ("one", "two", "one"):
            _send(client, context_id)
        assert len(pool.open) == 2
    assert pool.open == []
    assert {fake.session.user_id for fake in pool.made} == {None}


def test_calls_to_the_agents_of_a_colony_stay_on_the_host():
    pool = FakeSandboxes()
    workflow = _workflow()
    colony = (
        Colony()
        .agent("a", agent=_agent(), workflow=workflow, card=_card(), sandbox=pool)
        .agent("b", agent=_agent(), workflow=workflow, card=_card("b"))
        .collab("a", "b")
    )
    with TestClient(colony.asgi(agent_name="a")) as client:
        _send(client, "one")
    [(_, host_tools)] = pool.made[0].placed
    assert host_tools == ["b"]
