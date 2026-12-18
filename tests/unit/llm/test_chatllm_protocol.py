from __future__ import annotations

import pytest

from ant_ai.core.message import Message
from ant_ai.llm.protocol import ChatLLM
from tests.fakes import ScriptedLLM, answer, calls

PROMPT = [Message(role="user", content="hi")]


class _NoOverridesLLM(ChatLLM):
    """Implements none of invoke/ainvoke/stream."""


def test_context_window_defaults_to_none():
    assert _NoOverridesLLM().context_window is None


def test_a_backend_can_set_its_context_window():
    llm = _NoOverridesLLM()
    llm.context_window = 8_000
    assert llm.context_window == 8_000


async def test_stream_default_replays_ainvoke_as_one_chunk():
    llm = ScriptedLLM(answer("hello", reasoning="thinking"))
    chunks = [c async for c in llm.stream(PROMPT)]

    assert [(c.delta.delta, c.reasoning_delta, c.tool_calls) for c in chunks] == [
        ("hello", "thinking", None)
    ]


async def test_stream_default_emits_one_chunk_per_tool_call():
    llm = ScriptedLLM(calls(("echo", {"x": 1}, "call_1"), ("echo", {"x": 2}, "call_2")))
    chunks = [c async for c in llm.stream(PROMPT)]

    assert [c.tool_calls for c in chunks] == [
        {"index": 0, "id": "call_1", "name": "echo", "arguments": '{"x": 1}'},
        {"index": 1, "id": "call_2", "name": "echo", "arguments": '{"x": 2}'},
    ]


async def test_a_backend_implementing_nothing_fails_fast():
    """invoke/ainvoke have no default, so stream's default cannot recurse."""
    llm = _NoOverridesLLM()
    with pytest.raises(NotImplementedError):
        llm.invoke([])
    with pytest.raises(NotImplementedError):
        await llm.ainvoke([])
    with pytest.raises(NotImplementedError):
        [_ async for _ in llm.stream([])]
