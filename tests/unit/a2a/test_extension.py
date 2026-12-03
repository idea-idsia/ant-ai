from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from a2a.types import AgentCard, AgentExtension
from fastapi.testclient import TestClient

from ant_ai.a2a.protocol import EXTENSION_URI, with_extension
from ant_ai.a2a.server import A2AServer
from ant_ai.agent.agent import Agent
from ant_ai.llm import ChatLLM
from ant_ai.workflow.workflow import END, START, Workflow


def _server(card: AgentCard) -> A2AServer:
    workflow = Workflow()
    workflow.add_edge(START, END)
    return A2AServer(
        agent=Agent(name="remote", system_prompt="", llm=MagicMock(spec=ChatLLM)),
        workflow=workflow,
        agent_card=card,
    )


def _uris(card: AgentCard) -> list[str]:
    return [ext.uri for ext in card.capabilities.extensions]


@pytest.mark.unit
def test_served_card_declares_the_extension_as_optional():
    client = TestClient(_server(AgentCard(name="remote")).starlette_app())

    served = client.get("/.well-known/agent-card.json").json()

    [extension] = served["capabilities"]["extensions"]
    assert extension["uri"] == EXTENSION_URI
    assert not extension.get("required", False)


@pytest.mark.unit
def test_the_given_card_is_left_unchanged():
    card = AgentCard(name="remote")

    server = _server(card)

    assert _uris(card) == []
    assert _uris(server.agent_card) == [EXTENSION_URI]


@pytest.mark.unit
def test_a_card_that_already_declares_it_is_kept_as_is():
    card = AgentCard(name="remote")
    card.capabilities.extensions.append(
        AgentExtension(uri=EXTENSION_URI, description="mine")
    )

    assert with_extension(card) is card
