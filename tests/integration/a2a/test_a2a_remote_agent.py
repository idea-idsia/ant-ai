"""An agent calling another over A2A: `A2AAgentTool` against a live server."""

from __future__ import annotations

import litellm
import pytest

from ant_ai.a2a.client import AgentClientError
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.client.tool import A2AAgentTool
from ant_ai.a2a.colony import Colony
from ant_ai.a2a.server import A2AServer
from ant_ai.agent.agent import Agent
from ant_ai.core.message import Message
from ant_ai.core.types import State
from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from ant_ai.tools.tool import ToolError, tool
from ant_ai.workflow import END, START, Workflow
from tests.fakes import ScriptedLLM, call
from tests.integration.a2a.hive import make_colony
from tests.integration.support import agent_card, bound_socket, port_of, serving


def _config(hive: dict) -> A2AConfig:
    return A2AConfig(endpoint=f"http://127.0.0.1:{hive['port']}/", timeout=10)


async def test_a_remote_agent_answers_through_the_tool(single_agent_hive, scripted_llm):
    async def dispatch(*, messages, **_):
        return scripted_llm.make_text_response(f"pong to {messages[-1]['content']}")

    scripted_llm.install(dispatch)

    tool = await A2AAgentTool.connect(_config(single_agent_hive))

    assert tool.model_dump()["function"]["name"] == "sticky"
    assert await tool.ainvoke(message="ping") == "pong to ping"


@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "whole-task"])
async def test_a_remote_agent_out_of_steps_fails_the_call(scripted_llm, streaming):
    @tool
    def look() -> str:
        """Look again."""
        return "nothing yet"

    async def dispatch(**_):
        return scripted_llm.make_tool_response("look", "{}")

    scripted_llm.install(dispatch)
    colony, _, sock = make_colony(tools=[look])
    async with serving(
        colony.asgi(agent_name="sticky", use_fastapi=True), sock
    ) as port:
        config = _config({"port": port}).model_copy(update={"streaming": streaming})
        remote = await A2AAgentTool.connect(config)

        with pytest.raises(ToolError, match="sticky stopped after its step limit"):
            await remote.ainvoke(message="ping")


@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "whole-task"])
async def test_a_workflow_without_an_agent_answers_with_its_final_message(streaming):
    def shout(agent, state: State, ctx) -> State:
        return State(
            messages=[*state.messages, Message(role="assistant", content="PING!")]
        )

    workflow = Workflow()
    workflow.add_node("shout", shout)
    workflow.add_edge(START, "shout")
    workflow.add_edge("shout", END)
    sock = bound_socket()
    colony = Colony()
    colony.agent(
        "shouter",
        agent=Agent(name="shouter", llm=LiteLLMChat("test-model"), system_prompt=""),
        workflow=workflow,
        card=agent_card("shouter", port_of(sock)),
    )
    async with serving(
        colony.asgi(agent_name="shouter", use_fastapi=True), sock
    ) as port:
        config = _config({"port": port}).model_copy(update={"streaming": streaming})
        remote = await A2AAgentTool.connect(config)

        assert await remote.ainvoke(message="ping") == "PING!"


def _server_app(agent, card, **kwargs):
    return A2AServer(agent=agent, agent_card=card, **kwargs).starlette_app()


def _colony_app(agent, card, **kwargs):
    colony = Colony().agent("a", agent=agent, card=card, **kwargs)
    return colony.asgi(agent_name="a")


@pytest.mark.parametrize("app", [_server_app, _colony_app], ids=["server", "colony"])
async def test_an_agent_served_without_a_workflow_runs_once_per_request(app):
    llm = ScriptedLLM("first", "second")
    agent = Agent(name="a", system_prompt="s", llm=llm)
    sock = bound_socket()
    async with serving(app(agent, agent_card("a", port_of(sock))), sock) as port:
        remote = await A2AAgentTool.connect(_config({"port": port}))

        assert await remote.ainvoke(message="ping") == "first"
        assert await remote.ainvoke(message="ping") == "second"

    assert len(llm.requests) == 2


@pytest.mark.parametrize("app", [_server_app, _colony_app], ids=["server", "colony"])
async def test_the_step_limit_of_a_served_agent_needs_no_node(app):
    @tool
    def look() -> str:
        """Look again."""
        return "nothing yet"

    llm = ScriptedLLM(respond=lambda _: call("look"))
    agent = Agent(name="a", system_prompt="s", llm=llm, tools=[look])
    sock = bound_socket()
    served = app(
        agent,
        agent_card("a", port_of(sock)),
        workflow=Workflow.of_agent(max_steps=2),
    )
    async with serving(served, sock) as port:
        remote = await A2AAgentTool.connect(_config({"port": port}))

        with pytest.raises(ToolError, match="stopped after its step limit"):
            await remote.ainvoke(message="ping")

    assert len(llm.requests) == 2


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
    tool = await A2AAgentTool.connect(_config(single_agent_hive))

    with pytest.raises(AgentClientError) as info:
        await tool.ainvoke(message="ping")

    assert heard in str(info.value)
    assert "secret" not in str(info.value)
