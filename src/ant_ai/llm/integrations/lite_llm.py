from __future__ import annotations

import os
from collections.abc import AsyncIterator, Generator, Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any, cast

import litellm
from litellm import CustomStreamWrapper, ModelResponse, acompletion, completion
from litellm.types.utils import (
    ChatCompletionDeltaCustomToolCall,
    ChatCompletionMessageCustomToolCall,
    Choices,
)
from loguru import logger
from pydantic import BaseModel

from ant_ai.core.message import BaseMessage, Message, MessageChunk, ToolFunction
from ant_ai.core.response import (
    ChatLLMResponse,
    ChatLLMStreamChunk,
    ToolCall,
)
from ant_ai.core.types import InvocationContext
from ant_ai.llm.exceptions import ContextWindowExceededError
from ant_ai.llm.integrations._usage import token_usage
from ant_ai.llm.protocol import ChatLLM


def _provider(model: str) -> str | None:
    """The provider `model` names: its prefix, or the one the registry lists."""
    prefix, slash, _ = model.partition("/")
    if slash and prefix in litellm.provider_list:
        return prefix
    provider = litellm.model_cost.get(model, {}).get("litellm_provider")
    # Gemini models are listed under "vertex_ai-language-models" and the like.
    return provider.partition("-")[0] if provider else None


@cache
def _registry_context_window(model: str) -> int | None:
    try:
        return litellm.get_model_info(model).get("max_input_tokens")
    except Exception:
        return None


def _skip_custom_call(call_id: str | None) -> None:
    # Only function tools are declared, so a custom (free-form) call has no tool
    # to run. It is dropped rather than passed off as a function call; its ID
    # never enters the history, so no tool result is owed for it.
    logger.warning(f"Dropping custom tool call {call_id}: only function tools run")


def to_chatllm_response(
    resp: ModelResponse,
) -> ChatLLMResponse:
    choice: Choices = resp.choices[0]

    message = Message(
        role=choice.message.role,
        content=choice.message.get("content", ""),
    )

    tool_calls: list[ToolCall] = []
    for tc in choice.message.tool_calls or []:
        if isinstance(tc, ChatCompletionMessageCustomToolCall):
            _skip_custom_call(tc.id)
            continue
        tool_calls.append(
            ToolCall(
                id=tc.id,
                function=ToolFunction(
                    name=tc.function.name or "",
                    arguments=tc.function.arguments or "",
                ),
            )
        )

    reasoning = getattr(choice.message, "reasoning_content", None) or None

    return ChatLLMResponse(
        message=message,
        tool_calls=tool_calls,
        usage=token_usage(getattr(resp, "usage", None)),
        reasoning=reasoning,
    )


def _delta_chunks(choice_delta: Any) -> Iterator[ChatLLMStreamChunk]:
    """The text, reasoning and tool-call fragments of one streamed delta."""
    delta = choice_delta.content or ""
    reasoning_delta = getattr(choice_delta, "reasoning_content", None) or None
    if delta or reasoning_delta:
        yield ChatLLMStreamChunk(
            delta=MessageChunk(role="assistant", delta=delta),
            reasoning_delta=reasoning_delta,
        )

    for tc in getattr(choice_delta, "tool_calls", None) or []:
        if isinstance(tc, ChatCompletionDeltaCustomToolCall):
            if tc.id:  # only the first fragment carries the ID
                _skip_custom_call(tc.id)
            continue
        yield ChatLLMStreamChunk(
            delta=MessageChunk(role="assistant", delta=""),
            tool_calls={
                "index": tc.index,
                "id": tc.id,
                "name": getattr(tc.function, "name", None),
                "arguments": getattr(tc.function, "arguments", None) or "",
            },
        )


@contextmanager
def _translate_errors(model: str) -> Generator[None]:
    """Raise the library's own exception for conditions callers may act on."""
    try:
        yield
    except litellm.ContextWindowExceededError as exc:
        raise ContextWindowExceededError(model) from exc


class LiteLLMChat(ChatLLM):
    """LiteLLM-based chat model. Supports multiple endpoints via LiteLLM.

    Args:
        model: Any model string LiteLLM accepts (e.g. `"gpt-4o"`,
            `"gemini/gemini-2.0-flash"`).
        api_key: Credential for the endpoint. Falls back to the `LITELLM_API_KEY`
            environment variable when not given, so a deployment can keep its
            secret under its own name and pass it here.
        api_base: Endpoint URL. Falls back to `LITELLM_API_BASE`.
        context_window: Maximum input tokens of the model. Falls back to
            LiteLLM's model registry, which does not know every model (a local
            vLLM name, for example).
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        context_window: int | None = None,
    ) -> None:
        self.model: str = model
        self.provider: str | None = _provider(model)
        self.context_window: int | None = (
            context_window
            if context_window is not None
            else _registry_context_window(model)
        )
        self.api_key: str | None = (
            api_key if api_key is not None else os.getenv("LITELLM_API_KEY")
        )
        self.api_base: str | None = (
            api_base if api_base is not None else os.getenv("LITELLM_API_BASE")
        )
        self.default_params: dict = {}

    @staticmethod
    def _to_litellm_messages(messages: list[BaseMessage]) -> list[dict[str, str]]:
        """Convert Message objects into LiteLLM-compatible dicts."""
        return [m.to_provider_dict() for m in messages]

    def _build_completion_kwargs(
        self,
        messages: list[BaseMessage],
        *,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
        stream: bool = False,
    ) -> dict:
        """Build kwargs for LiteLLM completion/acompletion calls."""
        kwargs: dict = {
            "model": self.model,
            "messages": self._to_litellm_messages(messages),
            "api_base": self.api_base,
            "api_key": self.api_key,
            **self.default_params,
        }

        kwargs["stream"] = stream
        if stream:
            kwargs["stream_options"] = {
                **(kwargs.get("stream_options") or {}),
                "include_usage": True,
            }
        if tools:
            kwargs["tools"] = tools
        if response_format is not None:
            kwargs["response_format"] = response_format

        return kwargs

    @contextmanager
    def _completion(
        self,
        messages: list[BaseMessage],
        tools: list | None,
        response_format: dict | type[BaseModel] | None,
        stream: bool = False,
    ) -> Generator[dict]:
        """Yield the completion kwargs, translating errors raised while they are used."""
        kwargs = self._build_completion_kwargs(
            messages, tools=tools, response_format=response_format, stream=stream
        )
        with _translate_errors(self.model):
            yield kwargs

    def invoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        with self._completion(messages, tools, response_format) as kwargs:
            return to_chatllm_response(cast(ModelResponse, completion(**kwargs)))

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        with self._completion(messages, tools, response_format) as kwargs:
            return to_chatllm_response(cast(ModelResponse, await acompletion(**kwargs)))

    def stream(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> AsyncIterator[ChatLLMStreamChunk]:
        async def gen() -> AsyncIterator[ChatLLMStreamChunk]:
            with self._completion(
                messages, tools, response_format, stream=True
            ) as kwargs:
                stream = cast(CustomStreamWrapper, await acompletion(**kwargs))
                usage = None
                async for chunk in stream:
                    if chunk.choices:
                        for item in _delta_chunks(chunk.choices[0].delta):
                            yield item
                    usage = token_usage(getattr(chunk, "usage", None)) or usage
                if usage is not None:
                    yield ChatLLMStreamChunk(
                        delta=MessageChunk(role="assistant", delta=""),
                        usage=usage,
                    )

        return gen()
