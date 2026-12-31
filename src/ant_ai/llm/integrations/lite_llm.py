from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from typing import Any, ClassVar, cast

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
from ant_ai.llm._usage import token_usage
from ant_ai.llm.base import BaseChatLLM, ReasoningField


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


class LiteLLMChat(BaseChatLLM):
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
        send_reasoning: Send the reasoning of past assistant messages back to the
            model, as `reasoning_content`, or under the field name given, such as
            `"reasoning"` for Ollama's `/v1` endpoint. For models that expect it,
            such as Qwen3.5 and later; off by default.
        default_params: Parameters sent with every request, such as
            `{"temperature": 0.2}`. The model, messages, tools, response format
            and streaming of a call win over them.
    """

    api_key_env: ClassVar[str] = "LITELLM_API_KEY"
    api_base_env: ClassVar[str] = "LITELLM_API_BASE"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        context_window: int | None = None,
        send_reasoning: bool | ReasoningField = False,
        default_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            model,
            api_key=api_key,
            api_base=api_base,
            context_window=context_window
            if context_window is not None
            else _registry_context_window(model),
            send_reasoning=send_reasoning,
            default_params=default_params,
        )
        self.provider: str | None = _provider(model)

    def _request_kwargs(
        self,
        messages: list[BaseMessage],
        tools: list | None,
        response_format: dict | type[BaseModel] | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "api_base": self.api_base,
            "api_key": self.api_key,
            **self._default_kwargs(tools, stream=stream),
            "model": self.model,
            "messages": [self._provider_message(m) for m in messages],
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        return kwargs

    def _send(self, kwargs: dict[str, Any]) -> ModelResponse:
        return cast(ModelResponse, completion(**kwargs))

    async def _asend(
        self, kwargs: dict[str, Any]
    ) -> ModelResponse | CustomStreamWrapper:
        return await acompletion(**kwargs)

    def _to_response(self, reply: ModelResponse) -> ChatLLMResponse:
        return to_chatllm_response(reply)

    def _delta_chunks(self, delta: Any) -> Iterator[ChatLLMStreamChunk]:
        return _delta_chunks(delta)

    def _is_context_overflow(self, exc: Exception) -> bool:
        return isinstance(exc, litellm.ContextWindowExceededError)
