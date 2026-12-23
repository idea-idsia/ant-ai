from __future__ import annotations

import pytest
from pydantic import BaseModel

from ant_ai.llm.integrations.openai_llm import OpenAIChat
from tests.unit.llm.support import MESSAGES, Backend, completion


async def test_pydantic_response_format_is_sent_as_json_schema(
    openai_backend: Backend,
):
    class Verdict(BaseModel):
        ok: bool

    llm = openai_backend.llm
    llm.invoke(MESSAGES, response_format=Verdict)
    await llm.ainvoke(MESSAGES, response_format=Verdict)
    [_ async for _ in llm.stream(MESSAGES, response_format=Verdict)]

    assert len(openai_backend.sent) == 3
    for kwargs in openai_backend.sent:
        assert kwargs["response_format"]["type"] == "json_schema"
        assert kwargs["response_format"]["json_schema"]["name"] == "Verdict"
        assert kwargs["response_format"]["json_schema"]["strict"] is True


def test_reasoning_is_read_under_the_name_vllm_gives_it(openai_backend: Backend):
    openai_backend.reply = completion("4", reasoning="2+2")
    assert openai_backend.llm.invoke(MESSAGES).reasoning == "2+2"


@pytest.mark.parametrize(
    ("ctor", "expected"),
    [
        pytest.param(
            {"api_key": "ctor-key", "api_base": "http://ctor:2/v1"},
            ("ctor-key", "http://ctor:2/v1/"),
            id="constructor-wins",
        ),
        pytest.param({}, ("env-key", "http://env:1/v1/"), id="environment"),
    ],
)
def test_credentials_reach_both_clients(
    monkeypatch: pytest.MonkeyPatch, ctor: dict, expected: tuple
):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://env:1/v1")
    chat = OpenAIChat("m", **ctor)
    for client in (chat.client, chat.async_client):
        assert (client.api_key, str(client.base_url)) == expected


def test_api_base_none_uses_the_sdk_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    chat = OpenAIChat("m", api_key="dummy")
    assert str(chat.client.base_url) == "https://api.openai.com/v1/"


def test_context_window_is_unknown_unless_given():
    assert OpenAIChat("gpt-4o-mini", api_key="dummy").context_window is None


def test_context_window_is_the_given_value():
    llm = OpenAIChat("my-vllm-model", api_key="dummy", context_window=32_000)
    assert llm.context_window == 32_000
