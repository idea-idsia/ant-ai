import os
from collections.abc import AsyncIterator, Generator, Iterator
from contextlib import contextmanager
from typing import Any, cast

import openai
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from pydantic import BaseModel

from ant_ai.core.message import BaseMessage, Message, MessageChunk, ToolFunction
from ant_ai.core.response import (
    ChatLLMResponse,
    ChatLLMStreamChunk,
    TokenUsage,
    ToolCall,
)
from ant_ai.core.types import InvocationContext
from ant_ai.llm.exceptions import ContextWindowExceededError
from ant_ai.llm.protocol import ChatLLM


def _token_usage(usage: Any) -> TokenUsage | None:
    """The usage of an OpenAI-shaped response, in the library's own type."""
    if usage is None or usage.prompt_tokens is None or usage.completion_tokens is None:
        return None
    return TokenUsage(
        input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens
    )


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
        usage=_token_usage(response.usage),
        reasoning=getattr(message, "reasoning_content", None) or None,
    )


def _delta_chunks(choice_delta: Any) -> Iterator[ChatLLMStreamChunk]:
    """The text and tool-call fragments of one streamed delta."""
    if choice_delta.content:
        yield ChatLLMStreamChunk(
            delta=MessageChunk(role="assistant", delta=choice_delta.content)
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


@contextmanager
def _translate_errors(model: str) -> Generator[None]:
    """Raise the library's own exception for conditions callers may act on."""
    try:
        yield
    except openai.BadRequestError as exc:
        if exc.code == "context_length_exceeded":
            raise ContextWindowExceededError(model) from exc
        raise


class OpenAIChat(ChatLLM):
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
    """

    def __init__(
        self,
        model: str = "gpt-5-nano",
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        context_window: int | None = None,
    ) -> None:
        self.model: str = model
        self._context_window: int | None = context_window
        self.api_key: str | None = (
            api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        )
        self.api_base: str | None = (
            api_base if api_base is not None else os.getenv("OPENAI_BASE_URL")
        )
        self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        self.async_client = AsyncOpenAI(api_key=self.api_key, base_url=self.api_base)

    @property
    def context_window(self) -> int | None:
        return self._context_window

    @staticmethod
    def _to_openai_messages(
        messages: list[BaseMessage], tools: list | None = None
    ) -> list[ChatCompletionMessageParam]:
        """Converts the internal Message objects into the shape expected by the OpenAI Python SDK. Casting just to make hinters happy."""
        return cast(
            list[ChatCompletionMessageParam],
            [m.to_provider_dict() for m in messages],
        )

    @contextmanager
    def _request(
        self,
        messages: list[BaseMessage],
        tools: list | None,
        response_format: dict | type[BaseModel] | None,
    ) -> Generator[dict[str, Any]]:
        """Yield the `create()` kwargs, translating errors raised while they are used."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_openai_messages(messages),
            **_drop_none(
                tools=tools, response_format=_to_response_format(response_format)
            ),
        }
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
        with self._request(messages, tools, response_format) as kwargs:
            return _to_chatllm_response(self.client.chat.completions.create(**kwargs))

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        with self._request(messages, tools, response_format) as kwargs:
            return _to_chatllm_response(
                await self.async_client.chat.completions.create(**kwargs)
            )

    def stream(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> AsyncIterator[ChatLLMStreamChunk]:
        openai_messages = self._to_openai_messages(messages)

        async def gen() -> AsyncIterator[ChatLLMStreamChunk]:
            with _translate_errors(self.model):
                stream = await self.async_client.chat.completions.create(
                    model=self.model,
                    messages=openai_messages,
                    stream=True,
                    stream_options={"include_usage": True},
                    **_drop_none(
                        tools=tools,
                        response_format=_to_response_format(response_format),
                    ),
                )

                usage = None
                async for chunk in stream:
                    if chunk.choices:
                        for item in _delta_chunks(chunk.choices[0].delta):
                            yield item
                    usage = _token_usage(chunk.usage) or usage
                if usage is not None:
                    yield ChatLLMStreamChunk(
                        delta=MessageChunk(role="assistant", delta=""),
                        usage=usage,
                    )

        return gen()
