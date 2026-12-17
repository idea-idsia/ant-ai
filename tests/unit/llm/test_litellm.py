from __future__ import annotations

import pytest
from pydantic import BaseModel

from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from tests.unit.llm.support import (
    MESSAGES,
    Backend,
    chunk,
    completion,
    function_call,
    install_litellm,
    tool_fragment,
)


def test_custom_tool_calls_are_dropped(litellm_backend: Backend):
    custom = {"id": "call_c", "type": "custom", "custom": {"name": "g", "input": "T"}}
    litellm_backend.reply = completion(
        "", tool_calls=[custom, function_call("call_f", "do_thing", "{}")]
    )
    result = litellm_backend.llm.invoke(MESSAGES)
    assert [tc.id for tc in result.tool_calls] == ["call_f"]


async def test_stream_drops_custom_tool_call_fragments(litellm_backend: Backend):
    custom = {
        "index": 0,
        "id": "call_c",
        "type": "custom",
        "custom": {"name": "grep", "input": "TODO"},
    }
    litellm_backend.reply = [
        chunk(tool_calls=[custom]),
        tool_fragment(1, "call_f", "my_tool", "{}"),
    ]
    chunks = [c async for c in litellm_backend.llm.stream(MESSAGES)]
    assert [c.tool_calls["id"] for c in chunks if c.tool_calls] == ["call_f"]


async def test_stream_yields_reasoning_delta(litellm_backend: Backend):
    litellm_backend.reply = [
        chunk(None, reasoning_content="thinking "),
        chunk("answer"),
    ]
    chunks = [c async for c in litellm_backend.llm.stream(MESSAGES)]
    assert [(c.reasoning_delta, c.delta.delta) for c in chunks] == [
        ("thinking ", ""),
        (None, "answer"),
    ]


def test_pydantic_response_format_is_passed_to_litellm(litellm_backend: Backend):
    class Verdict(BaseModel):
        ok: bool

    litellm_backend.llm.invoke(MESSAGES, response_format=Verdict)
    assert litellm_backend.sent[0]["response_format"] is Verdict


def test_default_params_are_sent_with_every_request(litellm_backend: Backend):
    llm = litellm_backend.llm
    assert isinstance(llm, LiteLLMChat)
    llm.default_params = {"temperature": 0.2}
    llm.invoke(MESSAGES)
    assert litellm_backend.sent[0]["temperature"] == 0.2


@pytest.mark.parametrize(
    ("ctor", "env", "expected"),
    [
        pytest.param(
            {"api_key": "ctor-key", "api_base": "http://ctor:2/v1"},
            True,
            ("ctor-key", "http://ctor:2/v1"),
            id="constructor-wins",
        ),
        pytest.param({}, True, ("env-key", "http://env:1/v1"), id="environment"),
        pytest.param({}, False, (None, None), id="neither"),
    ],
)
def test_credentials(
    monkeypatch: pytest.MonkeyPatch, ctor: dict, env: bool, expected: tuple
):
    for var, value in (
        ("LITELLM_API_KEY", "env-key"),
        ("LITELLM_API_BASE", "http://env:1/v1"),
    ):
        if env:
            monkeypatch.setenv(var, value)
        else:
            monkeypatch.delenv(var, raising=False)
    backend = install_litellm(monkeypatch, LiteLLMChat("m", **ctor))
    backend.llm.invoke(MESSAGES)
    assert (backend.sent[0]["api_key"], backend.sent[0]["api_base"]) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [("gpt-4o-mini", 128_000), ("no-such-provider/no-such-model", None)],
)
def test_context_window_uses_the_litellm_registry(model: str, expected: int | None):
    assert LiteLLMChat(model).context_window == expected


def test_context_window_given_wins_over_the_registry():
    assert LiteLLMChat("gpt-4o-mini", context_window=32_000).context_window == 32_000


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("anthropic/claude-sonnet-4-5", "anthropic"),
        ("gpt-4o", "openai"),
        ("hosted_vllm/org/model", "hosted_vllm"),
        ("my-model", None),
    ],
)
def test_provider_comes_from_the_model_name(model: str, provider: str | None):
    assert LiteLLMChat(model).provider == provider
