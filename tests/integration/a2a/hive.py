"""A single-agent Colony served in-process, for the A2A history tests."""

from __future__ import annotations

import asyncio
import gc
import socket

from ant_ai.a2a.client import A2AClient
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.colony import Colony
from ant_ai.agent.agent import Agent
from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from ant_ai.llm.protocol import ChatLLM
from tests.integration.support import (
    agent_card,
    bound_socket,
    port_of,
    single_node_workflow,
)

STICKY_AGENT_SYS = "You are a history test agent."


def make_colony(
    db_url: str | None = None,
    *,
    stream_artifacts: bool = False,
    llm: ChatLLM | None = None,
    **agent_fields,
) -> tuple[Colony, Agent, socket.socket]:
    """A Colony serving one agent named "sticky"; the server is not started.

    Returns the bound socket to serve on, so the port stays reserved.
    """
    sock = bound_socket()
    agent = Agent(
        name="sticky",
        llm=llm or LiteLLMChat("test-model"),
        system_prompt=STICKY_AGENT_SYS,
        description="Sticky history test agent",
        **agent_fields,
    )
    colony = Colony(db_url=db_url)
    colony.agent(
        "sticky",
        agent=agent,
        workflow=single_node_workflow(),
        card=agent_card("sticky", port_of(sock)),
        stream_artifacts=stream_artifacts,
    )
    return colony, agent, sock


async def drain_loop() -> None:
    """Run asyncpg finalizers on this loop after `colony.aclose()`.

    Pools hold reference cycles; collecting them now keeps their finalizers
    from running on a later test's loop.
    """
    gc.collect()
    await asyncio.sleep(0.1)


def a2a_client(port: int) -> A2AClient:
    return A2AClient(config=A2AConfig(endpoint=f"http://127.0.0.1:{port}/"))
