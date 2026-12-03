"""Chat backends with the SDK call patched at the boundary to return real
SDK response objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import litellm
import pytest
from litellm.types.utils import ModelResponseStream
from openai.types.chat import ChatCompletion, ChatCompletionChunk

import ant_ai.llm.integrations.lite_llm as lite_llm_module
from ant_ai.core.message import Message
from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from ant_ai.llm.integrations.openai_llm import OpenAIChat
from ant_ai.llm.protocol import ChatLLM

MESSAGES = [
    Message(role="system", content="You are a test system."),
    Message(role="user", content="Hello!"),
]


def function_call(call_id: str, name: str, arguments: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def completion(
    content: str | None = "", *, tool_calls: list[dict] | None = None, **message: Any
) -> dict:
    """A chat completion as the wire format has it."""
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                    **message,
                },
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
    }


def chunk(content: str | None = None, **delta: Any) -> dict:
    """A streamed chunk as the wire format has it."""
    return {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": {"content": content, **delta}}],
    }


def tool_fragment(
    index: int, call_id: str | None = None, name: str | None = None, arguments=None
) -> dict:
    function = {k: v for k, v in (("name", name), ("arguments", arguments)) if v}
    return chunk(
        tool_calls=[
            {"index": index, "id": call_id, "type": "function", "function": function}
        ]
    )


Reply = dict | list[dict] | BaseException


@dataclass
class Backend:
    """A chat backend whose SDK call answers with `reply` and records its kwargs."""

    name: str
    llm: ChatLLM
    sent: list[dict] = field(default_factory=list)
    reply: Reply = field(default_factory=completion)

    def _answer(self, kwargs: dict) -> Any:
        self.sent.append(kwargs)
        if isinstance(self.reply, BaseException):
            raise self.reply
        if kwargs.get("stream"):
            chunks = self.reply if isinstance(self.reply, list) else []
            return _aiter([self._chunk_type(c) for c in chunks])
        assert isinstance(self.reply, dict)
        return self._completion_type(self.reply)

    def _chunk_type(self, data: dict) -> Any:
        if self.name == "litellm":
            return ModelResponseStream(**data)
        return ChatCompletionChunk.model_validate(data)

    def _completion_type(self, data: dict) -> Any:
        if self.name == "litellm":
            return litellm.ModelResponse(**data)
        return ChatCompletion.model_validate(data)

    def sync(self, **kwargs: Any) -> Any:
        return self._answer(kwargs)

    async def async_(self, **kwargs: Any) -> Any:
        return self._answer(kwargs)


async def _aiter(items: list):
    for item in items:
        yield item


def install_litellm(monkeypatch: pytest.MonkeyPatch, llm: LiteLLMChat) -> Backend:
    backend = Backend("litellm", llm)
    monkeypatch.setattr(lite_llm_module, "completion", backend.sync)
    monkeypatch.setattr(lite_llm_module, "acompletion", backend.async_)
    return backend


def install_openai(monkeypatch: pytest.MonkeyPatch, llm: OpenAIChat) -> Backend:
    backend = Backend("openai", llm)
    monkeypatch.setattr(llm.client.chat.completions, "create", backend.sync)
    monkeypatch.setattr(llm.async_client.chat.completions, "create", backend.async_)
    return backend


async def respond(llm: ChatLLM, mode: str, **kwargs: Any) -> Any:
    """Call `llm` the way `mode` names: `invoke` or `ainvoke`."""
    if mode == "invoke":
        return llm.invoke(MESSAGES, **kwargs)
    return await llm.ainvoke(MESSAGES, **kwargs)
