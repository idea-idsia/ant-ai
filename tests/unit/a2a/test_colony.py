from __future__ import annotations

import pytest
from a2a.types import AgentCard, AgentInterface
from fastapi import FastAPI
from starlette.applications import Starlette

from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.client.tool import A2AAgentTool
from ant_ai.a2a.colony import Colony
from ant_ai.agent.agent import Agent
from ant_ai.workflow.workflow import END, START, Workflow
from tests.fakes import ScriptedLLM


def _card(name: str, url: str | None) -> AgentCard:
    card = AgentCard(name=name, description=f"{name} agent")
    if url:
        card.supported_interfaces.append(
            AgentInterface(protocol_binding="JSONRPC", url=url)
        )
    return card


def _workflow() -> Workflow:
    wf = Workflow()
    wf.add_edge(START, END)
    return wf


def _register(colony: Colony, name: str, url: str | None) -> Agent:
    agent = Agent(name=name, system_prompt="s", llm=ScriptedLLM())
    colony.agent(name, agent=agent, workflow=_workflow(), card=_card(name, url))
    return agent


def _remote_tools(agent: Agent) -> dict[str, str | None]:
    return {
        t.name: t.config.endpoint
        for t in agent.registry.tools
        if isinstance(t, A2AAgentTool)
    }


@pytest.fixture
def colony() -> Colony:
    return Colony()


def test_registered_agents_are_served_where_their_card_says(colony):
    assert _register(colony, "alpha", "http://127.0.0.1:1111/") is not None
    _register(colony, "beta", "http://beta/")

    assert colony.get_agent_host("alpha") == ("127.0.0.1", 1111)
    assert colony.get_agent_host("beta") == ("beta", 80)


@pytest.mark.parametrize(
    ("setup", "error", "match"),
    [
        (
            lambda c: [
                _register(c, "a", "http://a:1/"),
                _register(c, "a", "http://a:1/"),
            ],
            ValueError,
            r"Agent 'a' already registered\.",
        ),
        (lambda c: _register(c, "a", None), ValueError, "has no supported interfaces"),
        (
            lambda c: [_register(c, "b", "http://b:2/"), c.collab("a", "b")],
            KeyError,
            r"Unknown agent 'a' in collaboration\.",
        ),
        (
            lambda c: [_register(c, "a", "http://a:1/"), c.collab("a", "b")],
            KeyError,
            r"Unknown agent 'b' in collaboration\.",
        ),
        (lambda c: c.asgi(agent_name="missing"), KeyError, "not registered in Colony"),
        (
            lambda c: c.get_agent_host("missing"),
            KeyError,
            "not registered in the colony",
        ),
    ],
    ids=[
        "duplicate-agent",
        "card-without-url",
        "unknown-source",
        "unknown-target",
        "asgi-unknown",
        "host-unknown",
    ],
)
def test_misconfiguration_is_refused(colony, setup, error, match):
    with pytest.raises(error, match=match):
        setup(colony)


@pytest.mark.parametrize(
    ("use_fastapi", "app_type"), [(True, FastAPI), (False, Starlette)]
)
def test_asgi_wires_collaborators_as_remote_agent_tools(colony, use_fastapi, app_type):
    alpha = _register(colony, "alpha", "http://alpha:1111/")
    _register(colony, "beta", "http://beta:2222/")
    colony.collab("alpha", "beta")

    app = colony.asgi(agent_name="alpha", use_fastapi=use_fastapi)

    assert isinstance(app, app_type)
    assert _remote_tools(alpha) == {"beta": "http://beta:2222/"}


def test_mutual_collab_wires_both_agents(colony):
    alpha = _register(colony, "alpha", "http://alpha:1111/")
    beta = _register(colony, "beta", "http://beta:2222/")
    colony.collab("alpha", "beta", mutual=True)

    colony.asgi(agent_name="alpha")
    colony.asgi(agent_name="beta")

    assert _remote_tools(alpha) == {"beta": "http://beta:2222/"}
    assert _remote_tools(beta) == {"alpha": "http://alpha:1111/"}


def test_the_last_collab_config_wins(colony):
    alpha = _register(colony, "alpha", "http://alpha:1111/")
    _register(colony, "beta", "http://beta:2222/")
    colony.collab("alpha", "beta", config=A2AConfig(endpoint="http://old/"))
    colony.collab("alpha", "beta", config=A2AConfig(endpoint="http://proxy/"))

    colony.asgi(agent_name="alpha")

    assert _remote_tools(alpha) == {"beta": "http://proxy/"}


def test_an_agent_already_holding_a_tool_for_the_peer_gets_no_second_one(colony):
    beta_card = _card("beta", "http://beta:2222/")
    existing = A2AAgentTool.from_config(
        A2AConfig(endpoint="http://beta:2222"), agent_card=beta_card
    )
    alpha = Agent(name="alpha", system_prompt="s", llm=ScriptedLLM(), tools=[existing])
    colony.agent(
        "alpha", agent=alpha, workflow=_workflow(), card=_card("alpha", "http://a:1/")
    )
    colony.agent(
        "beta",
        agent=Agent(name="beta", system_prompt="s", llm=ScriptedLLM()),
        workflow=_workflow(),
        card=beta_card,
    )
    colony.collab("alpha", "beta")

    colony.asgi(agent_name="alpha")

    assert [t.name for t in alpha.registry.tools] == ["beta"]


def test_an_agent_without_collaborators_gets_no_remote_tools(colony):
    alpha = _register(colony, "alpha", "http://alpha:1111/")
    colony.asgi(agent_name="alpha")
    assert _remote_tools(alpha) == {}
