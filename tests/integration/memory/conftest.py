from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import pytest

from ant_ai.a2a.colony import Colony
from ant_ai.agent.agent import Agent
from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from ant_ai.memory.backends.mem0 import Mem0Memory
from tests.integration.support import (
    agent_card,
    bound_socket,
    single_node_workflow,
    start_server,
    stop_server,
)

_MODEL = os.environ.get("MODEL", "gpt-5-mini")


@pytest.fixture
async def memory_agent_server() -> AsyncGenerator[dict]:
    """Colony server with Mem0Memory on a free port. Yields {"url", "user_id"}."""
    import uuid

    user_id = f"test-{uuid.uuid4().hex[:8]}"
    sock = bound_socket()
    port = sock.getsockname()[1]

    agent = Agent(
        name="memory-agent",
        llm=LiteLLMChat(_MODEL),
        system_prompt=(
            "You are a helpful assistant with persistent memory, exposed via "
            "the Mem0Memory_search and Mem0Memory_add tools. Whenever the "
            "user shares a fact, preference, or personal detail, call "
            "Mem0Memory_add to save it immediately — do not wait to be "
            "asked. Before answering questions that depend on something you "
            "might already know about the user, call Mem0Memory_search "
            "first. Use what you know about the user to give personalised "
            "responses."
        ),
        description="An agent with persistent mem0 memory",
        memory=Mem0Memory(),
    )
    colony = Colony()
    colony.agent(
        "memory-agent",
        agent=agent,
        workflow=single_node_workflow(),
        card=agent_card(
            "memory-agent",
            port,
            description="An agent with persistent mem0 memory",
            skill="chat",
        ),
    )
    app = colony.asgi(agent_name="memory-agent", use_fastapi=True)

    server, task = await start_server(app, sock)
    yield {"url": f"http://127.0.0.1:{port}/", "user_id": user_id}
    await stop_server(server, task)
