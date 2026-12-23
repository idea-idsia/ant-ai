"""Behavior both chat backends share, run against each."""

from __future__ import annotations

import httpx
import litellm
import openai
import pytest

from ant_ai.core.message import Message
from ant_ai.core.response import TokenUsage
from ant_ai.llm import ContextWindowExceededError
from tests.unit.llm.support import (
    MESSAGES,
    Backend,
    chunk,
    completion,
    function_call,
    respond,
    tool_fragment,
)

MODES = ["invoke", "ainvoke"]
TOOLS = [{"type": "function", "function": {"name": "hello", "parameters": {}}}]


async def _stream(backend: Backend, **kwargs) -> list:
    return [c async for c in backend.llm.stream(MESSAGES, **kwargs)]


@pytest.mark.parametrize("mode", MODES)
async def test_text_answer(backend: Backend, mode: str):
    backend.reply = completion("Hi there!")
    result = await respond(backend.llm, mode)

    assert result.message == Message(role="assistant", content="Hi there!")
    assert result.tool_calls == []
    assert result.usage == TokenUsage(input_tokens=5, output_tokens=7)
    assert backend.sent[0]["model"] == "m"
    assert backend.sent[0]["messages"] == [m.to_provider_dict() for m in MESSAGES]
    assert "tools" not in backend.sent[0]


@pytest.mark.parametrize("mode", MODES)
async def test_tool_calls_and_reasoning(backend: Backend, mode: str):
    backend.reply = completion(
        "",
        tool_calls=[function_call("call_1", "get_weather", '{"city": "Rome"}')],
        reasoning_content="thinking",
    )
    result = await respond(backend.llm, mode, tools=TOOLS)

    assert [
        (tc.id, tc.function.name, tc.function.arguments) for tc in result.tool_calls
    ] == [("call_1", "get_weather", '{"city": "Rome"}')]
    assert result.reasoning == "thinking"
    assert result.usage == TokenUsage(input_tokens=5, output_tokens=7)
    assert backend.sent[0]["tools"] == TOOLS


@pytest.mark.parametrize("mode", MODES)
async def test_usage_tells_cached_and_reasoning_tokens(backend: Backend, mode: str):
    usage = {
        "prompt_tokens": 50,
        "completion_tokens": 9,
        "total_tokens": 59,
        "prompt_tokens_details": {"cached_tokens": 40},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    backend.reply = {**completion("Hi"), "usage": usage}

    result = await respond(backend.llm, mode)
    assert result.usage == TokenUsage(
        input_tokens=50, output_tokens=9, cache_read_tokens=40, reasoning_tokens=3
    )


@pytest.mark.parametrize("mode", MODES)
async def test_no_usage_when_the_server_reports_none(backend: Backend, mode: str):
    backend.reply = {**completion("Hi"), "usage": None}
    result = await respond(backend.llm, mode)

    assert result.usage is None


async def test_stream_yields_text_and_skips_empty_deltas(backend: Backend):
    backend.reply = [chunk(p) for p in ["Hel", None, "", "lo ", "world", None]]
    chunks = await _stream(backend)

    assert [c.delta.delta for c in chunks] == ["Hel", "lo ", "world"]
    assert {c.delta.role for c in chunks} == {"assistant"}
    assert backend.sent[0]["stream"] is True


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
async def test_stream_yields_reasoning_deltas(backend: Backend, field: str):
    backend.reply = [chunk(None, **{field: "thinking "}), chunk("answer")]
    chunks = await _stream(backend)

    assert [(c.reasoning_delta, c.delta.delta) for c in chunks] == [
        ("thinking ", ""),
        (None, "answer"),
    ]


@pytest.mark.parametrize("content", ["hi", None])
async def test_stream_requests_and_yields_usage_once(
    backend: Backend, content: str | None
):
    usage = {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
    backend.reply = [
        {
            **chunk(content),
            "usage": {**usage, "completion_tokens": 0, "total_tokens": 8},
        },
        {**chunk(), "choices": [], "usage": usage},
    ]

    *text, last = await _stream(backend)

    assert backend.sent[0]["stream_options"] == {"include_usage": True}
    assert [(c.delta.delta, c.usage) for c in text] == (
        [(content, None)] if content else []
    )
    assert last.delta.delta == ""
    assert last.usage == TokenUsage(input_tokens=8, output_tokens=2)


async def test_stream_yields_tool_call_fragments_in_order(backend: Backend):
    backend.reply = [
        tool_fragment(0, "call-1", "my_tool", '{"a"'),
        tool_fragment(0, arguments=": 1}"),
    ]
    chunks = await _stream(backend, tools=TOOLS)

    assert [c.tool_calls for c in chunks] == [
        {"index": 0, "id": "call-1", "name": "my_tool", "arguments": '{"a"'},
        {"index": 0, "id": None, "name": None, "arguments": ": 1}"},
    ]
    assert backend.sent[0]["tools"] == TOOLS


@pytest.mark.parametrize("mode", [*MODES, "stream"])
async def test_dict_response_format_is_passed_through(backend: Backend, mode: str):
    response_format = {"type": "json_object"}
    if mode == "stream":
        await _stream(backend, response_format=response_format)
    else:
        await respond(backend.llm, mode, response_format=response_format)
    assert backend.sent[0]["response_format"] == response_format


def _overflow(backend: Backend) -> Exception:
    if backend.name == "litellm":
        return litellm.ContextWindowExceededError(
            message="prompt is 200001 tokens", model="m", llm_provider="openai"
        )
    return _openai_bad_request("context_length_exceeded")


def _other_bad_request(backend: Backend) -> Exception:
    if backend.name == "litellm":
        return litellm.BadRequestError(
            message="unknown parameter", model="m", llm_provider="openai"
        )
    return _openai_bad_request("invalid_value")


def _openai_bad_request(code: str) -> Exception:
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://api.openai.com/v1/chat")
    )
    return openai.BadRequestError(
        "provider text with the prompt 200001 in it",
        response=response,
        body={"code": code, "message": "provider text", "type": "invalid_request"},
    )


@pytest.mark.parametrize("mode", [*MODES, "stream"])
async def test_context_window_overflow_raises_the_library_exception(
    backend: Backend, mode: str
):
    backend.reply = _overflow(backend)
    with pytest.raises(ContextWindowExceededError) as info:
        if mode == "stream":
            await _stream(backend)
        else:
            await respond(backend.llm, mode)
    assert info.value.model == "m"
    assert info.value.__cause__ is backend.reply
    assert "200001" not in str(info.value)


async def test_other_bad_requests_pass_through_untouched(backend: Backend):
    backend.reply = error = _other_bad_request(backend)
    with pytest.raises(type(error)) as info:
        backend.llm.invoke(MESSAGES)
    assert info.value is error
