"""An agent calling another over A2A: `A2AAgentTool` against a live server."""

from __future__ import annotations

import litellm
import pytest

from ant_ai.a2a.client import AgentClientError
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.client.tool import A2AAgentTool


def _config(hive: dict) -> A2AConfig:
    return A2AConfig(endpoint=f"http://127.0.0.1:{hive['port']}/", timeout=10)


async def test_a_remote_agent_answers_through_the_tool(single_agent_hive, scripted_llm):
    async def dispatch(*, messages, **_):
        return scripted_llm.make_text_response(f"pong to {messages[-1]['content']}")

    scripted_llm.install(dispatch)

    tool = await A2AAgentTool.from_config(_config(single_agent_hive))

    assert tool.model_dump()["function"]["name"] == "sticky"
    assert await tool.ainvoke(message="ping") == "pong to ping"


@pytest.mark.parametrize(
    ("raised", "heard"),
    [
        (RuntimeError("secret path /etc/x"), "Internal error"),
        (
            litellm.ContextWindowExceededError(
                message="too long", model="test-model", llm_provider="openai"
            ),
            "context window",
        ),
    ],
    ids=["hidden-crash", "context-window"],
)
async def test_a_failing_remote_run_reaches_the_caller(
    single_agent_hive, scripted_llm, raised, heard
):
    async def dispatch(**_):
        raise raised

    scripted_llm.install(dispatch)
    tool = await A2AAgentTool.from_config(_config(single_agent_hive))

    with pytest.raises(AgentClientError) as info:
        await tool.ainvoke(message="ping")

    assert heard in str(info.value)
    assert "secret" not in str(info.value)
