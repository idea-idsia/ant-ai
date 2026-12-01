from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest
from a2a.client.auth import CredentialService
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    Task,
    TaskState,
    TaskStatus,
)
from fastapi.testclient import TestClient
from google.protobuf import json_format
from starlette.applications import Starlette
from starlette.authentication import (
    AuthCredentials,
    AuthenticationBackend,
    AuthenticationError,
    SimpleUser,
)
from starlette.requests import HTTPConnection
from starlette.routing import Mount

from ant_ai.a2a.client import A2AClient
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.server import A2AServer
from ant_ai.agent.agent import Agent
from ant_ai.llm import ChatLLM
from ant_ai.workflow.workflow import END, START, Workflow

TOKEN = "s3cret"


class _TokenBackend(AuthenticationBackend):
    async def authenticate(
        self, conn: HTTPConnection
    ) -> tuple[AuthCredentials, SimpleUser] | None:
        if conn.headers.get("Authorization") == "malformed":
            raise AuthenticationError("bad token")
        if conn.headers.get("Authorization") != f"Bearer {TOKEN}":
            return None
        return AuthCredentials(["authenticated"]), SimpleUser("alice")


class _Token(CredentialService):
    async def get_credentials(self, security_scheme_name, context) -> str:
        return TOKEN


def _card(*, secured: bool) -> AgentCard:
    card = AgentCard(
        name="remote",
        version="1.0",
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", url="http://remote/")
        ],
    )
    if secured:
        card.security_schemes["bearer"].CopyFrom(
            SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer")
            )
        )
        card.security_requirements.append(SecurityRequirement(schemes={"bearer": {}}))
    return card


def _server(*, secured: bool = True, auth: bool = True) -> A2AServer:
    workflow = Workflow()
    workflow.add_edge(START, END)
    return A2AServer(
        agent=Agent(name="remote", system_prompt="", llm=MagicMock(spec=ChatLLM)),
        workflow=workflow,
        agent_card=_card(secured=secured),
        auth=_TokenBackend() if auth else None,
    )


def _get_task(client: TestClient, headers: dict[str, str] | None = None):
    return client.post(
        "/",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "GetTask",
            "params": {"id": "missing"},
        },
        headers={"A2A-Version": "1.0", **(headers or {})},
    )


@pytest.mark.unit
@pytest.mark.parametrize("use_fastapi", [True, False])
def test_unauthenticated_calls_are_rejected_but_the_card_stays_public(use_fastapi):
    server = _server()
    app = server.fastapi_app() if use_fastapi else server.starlette_app()
    client = TestClient(app)

    assert client.get("/.well-known/agent-card.json").status_code == 200
    assert _get_task(client).status_code == 401
    assert _get_task(client, {"Authorization": "Bearer wrong"}).status_code == 401

    response = _get_task(client, {"Authorization": f"Bearer {TOKEN}"})
    assert response.status_code == 200
    assert response.json()["error"]["message"]  # task not found, past auth


@pytest.mark.unit
def test_without_auth_calls_need_no_credentials():
    client = TestClient(_server(secured=False, auth=False).starlette_app())

    response = _get_task(client)
    assert response.status_code == 200
    assert "error" in response.json()


@pytest.mark.unit
def test_auth_requires_the_card_to_declare_security():
    with pytest.raises(ValueError, match="security_requirements"):
        _server(secured=False)


@pytest.mark.unit
def test_auth_requires_the_required_schemes_to_be_declared():
    workflow = Workflow()
    workflow.add_edge(START, END)
    card = _card(secured=False)
    card.security_requirements.append(SecurityRequirement(schemes={"bearer": {}}))

    with pytest.raises(ValueError, match="bearer"):
        A2AServer(
            agent=Agent(name="remote", system_prompt="", llm=MagicMock(spec=ChatLLM)),
            workflow=workflow,
            agent_card=card,
            auth=_TokenBackend(),
        )


@pytest.mark.unit
def test_the_card_stays_public_under_a_mount_prefix():
    app = Starlette(routes=[Mount("/agents/x", app=_server().starlette_app())])
    client = TestClient(app)

    assert client.get("/agents/x/.well-known/agent-card.json").status_code == 200
    assert client.get("/agents/x/tasks/missing").status_code == 401


@pytest.mark.unit
def test_a_backend_error_is_answered_with_401():
    client = TestClient(_server().starlette_app())

    assert _get_task(client, {"Authorization": "malformed"}).status_code == 401


@pytest.mark.unit
def test_public_requests_skip_the_backend():
    client = TestClient(_server().starlette_app())
    malformed = {"Authorization": "malformed"}

    assert (
        client.get("/.well-known/agent-card.json", headers=malformed).status_code == 200
    )
    assert client.options("/", headers=malformed).status_code != 401


@pytest.mark.unit
async def test_client_sends_credentials_for_the_scheme_the_card_declares():
    seen: list[httpx.Request] = []
    task = Task(
        id="t-1",
        context_id="c-1",
        status=TaskStatus(state=TaskState.TASK_STATE_CANCELED),
    )

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": json_format.MessageToDict(task),
            },
        )

    real_client = httpx.AsyncClient

    def mocked_client(**kwargs) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handle), **kwargs)

    client = A2AClient(
        A2AConfig(endpoint="http://remote/", credentials=_Token()),
        agent_card=_card(secured=True),
    )
    with patch("ant_ai.a2a.client.connection.AsyncClient", mocked_client):
        async with client:
            await client.cancel_task("t-1")

    assert seen[0].headers["Authorization"] == f"Bearer {TOKEN}"


@pytest.mark.unit
def test_rest_binding_is_served_behind_the_same_auth():
    client = TestClient(_server().starlette_app())
    headers = {"A2A-Version": "1.0"}

    assert client.get("/tasks/missing", headers=headers).status_code == 401

    response = client.get(
        "/tasks/missing", headers={**headers, "Authorization": f"Bearer {TOKEN}"}
    )
    assert response.status_code == 404
