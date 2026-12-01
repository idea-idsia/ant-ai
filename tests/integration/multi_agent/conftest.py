from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import pytest

from ant_ai.a2a.colony import Colony
from ant_ai.agent.agent import Agent
from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from tests.integration.support import (
    agent_card,
    bound_socket,
    single_node_workflow,
    start_server,
    stop_server,
)


@pytest.fixture
async def two_agent_hive(scripted_llm: Any) -> AsyncGenerator[dict]:
    """
    In-process colony with two agents:
      'caller'    – has an A2AAgentTool wired to 'responder'
      'responder' – answers directly

    System-prompt substrings for dispatch:
      caller    → "You are a caller"
      responder → "You are a responder"

    Yields {"ports": {"caller": int, "responder": int}}.
    """
    caller_sock = bound_socket()
    responder_sock = bound_socket()
    caller_port = caller_sock.getsockname()[1]
    responder_port = responder_sock.getsockname()[1]

    caller_agent = Agent(
        name="Caller",
        llm=LiteLLMChat("test-model"),
        system_prompt="You are a caller. You may delegate to the responder agent.",
        description="A caller agent",
    )
    responder_agent = Agent(
        name="Responder",
        llm=LiteLLMChat("test-model"),
        system_prompt="You are a responder. Answer questions directly.",
        description="A responder agent",
    )

    caller_card = agent_card(
        "caller", caller_port, description="A caller agent", skill="call"
    )
    responder_card = agent_card(
        "responder", responder_port, description="A responder agent", skill="respond"
    )

    colony = Colony()  # db_url=None → InMemoryTaskStore
    colony.agent(
        "caller",
        agent=caller_agent,
        workflow=single_node_workflow(),
        card=caller_card,
    )
    colony.agent(
        "responder",
        agent=responder_agent,
        workflow=single_node_workflow(),
        card=responder_card,
    )
    colony.collab("caller", "responder")  # auto-endpoint: responder_card.url

    servers_tasks = []
    for name, sock in [("caller", caller_sock), ("responder", responder_sock)]:
        app = colony.asgi(agent_name=name, use_fastapi=True)
        server, task = await start_server(app, sock)
        servers_tasks.append((server, task))

    yield {"ports": {"caller": caller_port, "responder": responder_port}}

    for server, task in servers_tasks:
        await stop_server(server, task)
