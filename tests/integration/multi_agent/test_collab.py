from __future__ import annotations

import json

import pytest

from ant_ai.a2a.client import A2AClient
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.core.events import FinalAnswerEvent

pytestmark = pytest.mark.multi_agent

CALLER_SYS = "You are a caller"


async def ask(port: int, text: str) -> list:
    client = A2AClient(config=A2AConfig(endpoint=f"http://127.0.0.1:{port}/"))
    try:
        return [ev async for ev in client.send_message(text)]
    finally:
        await client.aclose()


def final(events: list) -> str:
    return [e for e in events if isinstance(e, FinalAnswerEvent)][-1].content


async def test_caller_delegates_to_responder_and_answers_with_its_reply(
    two_agent_hive, scripted_llm
):
    log: list[str] = []

    async def dispatch(*, messages, **_):
        if CALLER_SYS not in messages[0].get("content", ""):
            log.append("responder")
            return scripted_llm.make_text_response("Paris.")
        log.append("caller")
        history = " ".join(m.get("content") or "" for m in messages)
        if "Paris." in history:
            return scripted_llm.make_text_response("The responder told me: Paris.")
        return scripted_llm.make_tool_response(
            "responder", json.dumps({"message": "Capital of France?"})
        )

    scripted_llm.install(dispatch)

    events = await ask(two_agent_hive["ports"]["caller"], "Capital of France?")

    assert log == ["caller", "responder", "caller"]
    assert final(events) == "The responder told me: Paris."


async def test_caller_answering_directly_never_reaches_the_responder(
    two_agent_hive, scripted_llm
):
    log: list[str] = []

    async def dispatch(*, messages, **_):
        log.append("caller" if CALLER_SYS in messages[0].get("content", "") else "x")
        return scripted_llm.make_text_response("2+2=4.")

    scripted_llm.install(dispatch)

    events = await ask(two_agent_hive["ports"]["caller"], "What is 2+2?")

    assert log == ["caller"]
    assert final(events) == "2+2=4."


async def test_responder_answers_on_its_own_server(two_agent_hive, scripted_llm):
    async def dispatch(**_):
        return scripted_llm.make_text_response("The answer is 42.")

    scripted_llm.install(dispatch)

    events = await ask(two_agent_hive["ports"]["responder"], "What is the answer?")

    assert final(events) == "The answer is 42."
