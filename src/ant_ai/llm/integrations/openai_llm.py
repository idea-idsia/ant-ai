from collections.abc import Iterator
from typing import Any, ClassVar, cast

import openai
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from pydantic import BaseModel

from ant_ai.core.message import BaseMessage, Message, MessageChunk, ToolFunction
from ant_ai.core.response import (
    ChatLLMResponse,
    ChatLLMStreamChunk,
    ToolCall,
)
from ant_ai.llm._usage import token_usage
from ant_ai.llm.base import BaseChatLLM, ReasoningField


def _drop_none(**kwargs) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if v is not None}


def _to_response_format(
    response_format: dict | type[BaseModel] | None,
) -> dict | None:
    """`create()` rejects Pydantic classes, so send them as the JSON schema `parse()` would.

    The strict schema comes from the public `pydantic_function_tool`; the helper
    `parse()` itself uses lives in a private SDK module.
    """
    if isinstance(response_format, type) and issubclass(response_format, BaseModel):
        function = openai.pydantic_function_tool(response_format)["function"]
        return {
            "type": "json_schema",
            "json_schema": {
                "schema": function["parameters"],
                "name": function["name"],
                "strict": True,
            },
        }
    return response_format


def _reasoning(message: Any) -> str | None:
    """The reasoning of a message or delta, under the name the server gives it.

    vLLM calls it `reasoning`; older versions and other servers, `reasoning_content`.
    """
    return (
        getattr(message, "reasoning", None)
        or getattr(message, "reasoning_content", None)
        or None
    )


def _to_chatllm_response(response: ChatCompletion) -> ChatLLMResponse:
    message = response.choices[0].message
    tool_calls: list[ToolCall] = [
        ToolCall(
            id=tc.id,
            function=ToolFunction(
                name=tc.function.name, arguments=tc.function.arguments
            ),
        )
        for tc in (message.tool_calls or [])
        if tc.type == "function"
    ]
    return ChatLLMResponse(
        message=Message(role="assistant", content=message.content or ""),
        tool_calls=tool_calls,
        usage=token_usage(response.usage),
        reasoning=_reasoning(message),
    )


def _delta_chunks(choice_delta: Any) -> Iterator[ChatLLMStreamChunk]:
    """The text, reasoning and tool-call fragments of one streamed delta."""
    delta = choice_delta.content or ""
    reasoning_delta = _reasoning(choice_delta)
    if delta or reasoning_delta:
        yield ChatLLMStreamChunk(
            delta=MessageChunk(role="assistant", delta=delta),
            reasoning_delta=reasoning_delta,
        )

    for tc in getattr(choice_delta, "tool_calls", None) or []:
        yield ChatLLMStreamChunk(
            delta=MessageChunk(role="assistant", delta=""),
            tool_calls={
                "index": tc.index,
                "id": tc.id,
                "name": getattr(tc.function, "name", None),
                "arguments": getattr(tc.function, "arguments", None) or "",
            },
        )


class OpenAIChat(BaseChatLLM):
    """Chat model backed by the OpenAI Python SDK.

    Args:
        model: Any model the endpoint serves (e.g. `"gpt-5-nano"`).
        api_key: Credential for the endpoint. Falls back to the `OPENAI_API_KEY`
            environment variable when not given, so a deployment can keep its
            secret under its own name and pass it here.
        api_base: Endpoint URL, for any OpenAI-compatible server (vLLM, a
            proxy, …). Falls back to `OPENAI_BASE_URL`, then to the SDK's
            default of `https://api.openai.com/v1`.
        context_window: Maximum input tokens of the model, when known. Left
            unknown by default: the SDK has no registry of model sizes.
        send_reasoning: Send the reasoning of past assistant messages back to the
            model, as `reasoning_content`, or under the field name given, such as
            `"reasoning"` for Ollama's `/v1` endpoint. For models that expect it,
            such as Qwen3.5 and later; off by default.
        default_params: Parameters sent with every request, such as
            `{"temperature": 0.2}`. Those the SDK does not know go in its
            `extra_body`. The model, messages, tools, response format and
            streaming of a call win over them.
    """

    api_key_env: ClassVar[str] = "OPENAI_API_KEY"
    api_base_env: ClassVar[str] = "OPENAI_BASE_URL"

    def __init__(
        self,
        model: str = "gpt-5-nano",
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
            context_window=context_window,
            send_reasoning=send_reasoning,
            default_params=default_params,
        )
        self.provider: str | None = "openai"
        self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        self.async_client = AsyncOpenAI(api_key=self.api_key, base_url=self.api_base)

    def _request_kwargs(
        self,
        messages: list[BaseMessage],
        tools: list | None,
        response_format: dict | type[BaseModel] | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        kwargs = self._default_kwargs(tools, stream=stream)
        if response_format is None:
            response_format = kwargs.get("response_format")
        return {
            **kwargs,
            "model": self.model,
            "messages": cast(
                list[ChatCompletionMessageParam],
                [self._provider_message(m) for m in messages],
            ),
            **_drop_none(response_format=_to_response_format(response_format)),
        }

    def _send(self, kwargs: dict[str, Any]) -> ChatCompletion:
        return self.client.chat.completions.create(**kwargs)

    async def _asend(self, kwargs: dict[str, Any]) -> Any:
        return await self.async_client.chat.completions.create(**kwargs)

    def _to_response(self, reply: ChatCompletion) -> ChatLLMResponse:
        return _to_chatllm_response(reply)

    def _delta_chunks(self, delta: Any) -> Iterator[ChatLLMStreamChunk]:
        return _delta_chunks(delta)

    def _is_context_overflow(self, exc: Exception) -> bool:
        return (
            isinstance(exc, openai.BadRequestError)
            and exc.code == "context_length_exceeded"
        )
