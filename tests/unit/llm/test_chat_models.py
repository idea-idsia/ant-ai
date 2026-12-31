"""Behavior both chat backends share, run against each."""

from __future__ import annotations

import httpx
import litellm
import openai
import pytest
from pydantic import BaseModel

from ant_ai.core.message import Message, ToolCallMessage, ToolCallResultMessage
from ant_ai.core.response import TokenUsage
from ant_ai.llm import ContextWindowExceededError
from ant_ai.llm.integrations import LiteLLMChat, OpenAIChat
from tests.fakes import tool_call
from tests.unit.llm.support import (
    MESSAGES,
    Backend,
    chunk,
    completion,
    function_call,
    install_litellm,
    install_openai,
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


THOUGHTFUL = [
    Message(role="user", content="q"),
    ToolCallMessage(tool_calls=[tool_call("t", None, "c1")], reasoning="first"),
    ToolCallResultMessage(tool_call_id="c1", name="t", content="r"),
    ToolCallMessage(tool_calls=[tool_call("t", None, "c2")], reasoning="second"),
    ToolCallResultMessage(tool_call_id="c2", name="t", content="r"),
    Message(role="assistant", content="a", reasoning="third"),
    Message(role="assistant", content="b"),
]


@pytest.mark.parametrize("send_reasoning", [False, True])
@pytest.mark.parametrize("mode", ["ainvoke", "stream"])
async def test_reasoning_is_sent_back_only_when_asked(
    backend: Backend, mode: str, send_reasoning: bool
):
    backend.llm.send_reasoning = send_reasoning
    if mode == "stream":
        [_ async for _ in backend.llm.stream(THOUGHTFUL)]
    else:
        await backend.llm.ainvoke(THOUGHTFUL)

    sent = backend.sent[0]["messages"]
    plain = [m.to_provider_dict() for m in THOUGHTFUL]
    assert [
        {k: v for k, v in m.items() if k != "reasoning_content"} for m in sent
    ] == plain
    assert [m.get("reasoning_content") for m in sent] == (
        [None, "first", None, "second", None, "third", None]
        if send_reasoning
        else [None] * 7
    )
    assert all("reasoning_content" not in sent[i] for i in (0, 2, 4, 6))


async def test_reasoning_is_sent_under_the_field_name_given(backend: Backend):
    backend.llm.send_reasoning = "reasoning"
    await backend.llm.ainvoke(THOUGHTFUL)

    sent = backend.sent[0]["messages"]
    assert [m.get("reasoning") for m in sent] == [
        *(None, "first", None, "second", None, "third", None)
    ]
    assert all("reasoning_content" not in m for m in sent)


@pytest.mark.parametrize("chat", [LiteLLMChat, OpenAIChat])
def test_send_reasoning_is_off_unless_given(chat: type[LiteLLMChat | OpenAIChat]):
    assert chat("m", api_key="k").send_reasoning is False
    assert chat("m", api_key="k", send_reasoning=True).send_reasoning is True
    named = chat("m", api_key="k", send_reasoning="reasoning")
    assert named.send_reasoning == "reasoning"


def _with_default_params(
    monkeypatch: pytest.MonkeyPatch, name: str, default_params: dict
) -> Backend:
    if name == "litellm":
        return install_litellm(
            monkeypatch, LiteLLMChat("m", default_params=default_params)
        )
    return install_openai(
        monkeypatch, OpenAIChat("m", api_key="k", default_params=default_params)
    )


async def _call(backend: Backend, mode: str, **kwargs) -> dict:
    """Call the model the way `mode` names and return the request it sent."""
    if mode == "stream":
        await _stream(backend, **kwargs)
    else:
        await respond(backend.llm, mode, **kwargs)
    return backend.sent[-1]


@pytest.mark.parametrize("name", ["litellm", "openai"])
@pytest.mark.parametrize("mode", [*MODES, "stream"])
async def test_default_params_are_sent_with_every_request(
    monkeypatch: pytest.MonkeyPatch, name: str, mode: str
):
    params = {"temperature": 0.2, "extra_body": {"top_k": 5}}
    backend = _with_default_params(monkeypatch, name, params)

    for _ in range(2):
        sent = await _call(backend, mode)
        assert (sent["temperature"], sent["extra_body"]) == (0.2, {"top_k": 5})


@pytest.mark.parametrize("name", ["litellm", "openai"])
@pytest.mark.parametrize("mode", [*MODES, "stream"])
async def test_what_the_call_sets_wins_over_default_params(
    monkeypatch: pytest.MonkeyPatch, name: str, mode: str
):
    params = {
        "model": "other",
        "messages": [],
        "tools": [],
        "response_format": {"type": "text"},
        "stream": mode != "stream",
        "stream_options": {"include_usage": False, "include_obfuscation": False},
    }
    backend = _with_default_params(monkeypatch, name, params)
    response_format = {"type": "json_object"}
    sent = await _call(backend, mode, tools=TOOLS, response_format=response_format)

    assert sent["model"] == "m"
    assert sent["messages"] == [m.to_provider_dict() for m in MESSAGES]
    assert sent["tools"] == TOOLS
    assert sent["response_format"] == response_format
    assert sent["stream"] is (mode == "stream")
    assert sent.get("stream_options") == (
        {"include_usage": True, "include_obfuscation": False}
        if mode == "stream"
        else None
    )


@pytest.mark.parametrize("name", ["litellm", "openai"])
def test_changing_the_dict_given_as_default_params_has_no_effect(
    monkeypatch: pytest.MonkeyPatch, name: str
):
    params = {"temperature": 0.2, "extra_body": {"top_k": 5}, "stop": ["a"]}
    backend = _with_default_params(monkeypatch, name, params)
    params["temperature"] = 1.0
    params["extra_body"]["top_k"] = 50
    params["stop"].append("b")
    backend.llm.invoke(MESSAGES)

    sent = backend.sent[0]
    assert sent["temperature"] == 0.2
    assert sent["extra_body"] == {"top_k": 5}
    assert sent["stop"] == ["a"]


def test_default_params_can_be_set_as_an_attribute(backend: Backend):
    backend.llm.default_params = {"temperature": 0.2}
    backend.llm.default_params["seed"] = 1
    backend.llm.invoke(MESSAGES)

    assert backend.sent[0]["temperature"] == 0.2
    assert backend.sent[0]["seed"] == 1


@pytest.mark.parametrize("name", ["litellm", "openai"])
@pytest.mark.parametrize("mode", [*MODES, "stream"])
@pytest.mark.parametrize(
    ("default_tools", "tools", "sent_with_tools"),
    [({}, None, False), ({}, TOOLS, True), ({"tools": TOOLS}, None, True)],
    ids=["no-tools", "call-tools", "default-tools"],
)
async def test_tool_params_are_sent_only_with_tools(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    mode: str,
    default_tools: dict,
    tools: list | None,
    sent_with_tools: bool,
):
    tool_params = {"tool_choice": "auto", "parallel_tool_calls": False}
    backend = _with_default_params(monkeypatch, name, {**tool_params, **default_tools})
    sent = await _call(backend, mode, tools=tools)

    assert {k: v for k, v in sent.items() if k in tool_params} == (
        tool_params if sent_with_tools else {}
    )


@pytest.mark.parametrize("name", ["litellm", "openai"])
@pytest.mark.parametrize("mode", [*MODES, "stream"])
@pytest.mark.parametrize("empty", [None, []])
async def test_empty_default_tools_and_response_format_are_left_out(
    monkeypatch: pytest.MonkeyPatch, name: str, mode: str, empty: list | None
):
    params = {"tools": empty, "tool_choice": "auto", "response_format": None}
    backend = _with_default_params(monkeypatch, name, params)
    sent = await _call(backend, mode)

    assert not sent.keys() & params.keys()


def test_what_the_sdk_writes_into_a_request_stays_out_of_the_next(backend: Backend):
    backend.llm.default_params = {"metadata": {"a": "b"}}
    backend.llm.invoke(MESSAGES)
    backend.sent[0]["metadata"]["written"] = True
    backend.llm.invoke(MESSAGES)

    assert backend.sent[1]["metadata"] == {"a": "b"}


@pytest.mark.parametrize("name", ["litellm", "openai"])
@pytest.mark.parametrize("mode", [*MODES, "stream"])
async def test_default_pydantic_response_format_is_sent_like_one_given_to_the_call(
    monkeypatch: pytest.MonkeyPatch, name: str, mode: str
):
    class Verdict(BaseModel):
        ok: bool

    default = _with_default_params(monkeypatch, name, {"response_format": Verdict})
    by_default = await _call(default, mode)
    plain = _with_default_params(monkeypatch, name, {})
    by_call = await _call(plain, mode, response_format=Verdict)

    assert by_default["response_format"] == by_call["response_format"]


def test_default_params_can_hold_an_sdk_client(monkeypatch: pytest.MonkeyPatch):
    client = openai.OpenAI(api_key="k")
    backend = _with_default_params(monkeypatch, "litellm", {"client": client})
    backend.llm.invoke(MESSAGES)
    assert backend.sent[0]["client"] is client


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
