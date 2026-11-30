from __future__ import annotations

from pydantic import BaseModel

from ant_ai.agent.agent import Agent
from ant_ai.core.events import FinalAnswerEvent
from ant_ai.core.message import Message
from ant_ai.core.types import State
from ant_ai.tools.tool import tool
from tests.fakes import ScriptedLLM, call

TOKYO = '{"city": "Tokyo", "country": "Japan"}'


class Location(BaseModel):
    city: str
    country: str


@tool
def lookup() -> str:
    """Look something up."""
    return "result"


def _agent(llm: ScriptedLLM, *, with_tool: bool = False) -> Agent:
    tools = [lookup] if with_tool else []
    return Agent(name="test-agent", system_prompt="sys", llm=llm, tools=tools)


def _state(content: str = "question") -> State:
    return State(messages=[Message(role="user", content=content)])


async def test_without_schema_the_answer_is_returned_as_is():
    llm = ScriptedLLM("plain text answer")
    assert await _agent(llm).ainvoke(_state()) == "plain text answer"
    assert len(llm.requests) == 1
    assert llm.requests[0].response_format is None


async def test_without_tools_the_schema_is_sent_natively_in_one_call():
    llm = ScriptedLLM(TOKYO)
    result = await _agent(llm).ainvoke(_state(), response_schema=Location)

    assert Location.model_validate_json(result) == Location(
        city="Tokyo", country="Japan"
    )
    assert [r.response_format for r in llm.requests] == [Location]


async def test_with_tools_a_free_text_answer_is_structured_by_a_separate_call():
    llm = ScriptedLLM(
        call("lookup"),
        "The answer is Tokyo, Japan.",
        TOKYO,
    )
    result = await _agent(llm, with_tool=True).ainvoke(
        _state("What city?"), response_schema=Location
    )

    assert Location.model_validate_json(result).city == "Tokyo"
    assert len(llm.requests) == 3
    assert "What city?" in llm.requests[1].contents
    structuring = llm.requests[2]
    assert "The answer is Tokyo, Japan." in structuring.contents
    assert "What city?" not in structuring.contents
    assert not structuring.tools
    assert structuring.response_format is Location


async def test_with_tools_a_valid_json_answer_needs_no_structuring_call():
    llm = ScriptedLLM(call("lookup"), TOKYO)
    result = await _agent(llm, with_tool=True).ainvoke(
        _state(), response_schema=Location
    )
    assert result == TOKYO
    assert len(llm.requests) == 2


async def test_final_answer_event_carries_the_structured_json():
    llm = ScriptedLLM('{"city": "Rome", "country": "Italy"}')
    events = [e async for e in _agent(llm).stream(_state(), response_schema=Location)]
    final = next(e for e in events if isinstance(e, FinalAnswerEvent))
    assert final.content == '{"city": "Rome", "country": "Italy"}'
    assert len(llm.requests) == 1
