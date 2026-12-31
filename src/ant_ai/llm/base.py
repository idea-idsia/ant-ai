from __future__ import annotations

import os
from abc import abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from ant_ai.core.message import MessageChunk
from ant_ai.core.response import ChatLLMStreamChunk
from ant_ai.llm._usage import token_usage
from ant_ai.llm.exceptions import ContextWindowExceededError
from ant_ai.llm.protocol import ChatLLM

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Generator, Iterator

    from pydantic import BaseModel

    from ant_ai.core.message import BaseMessage
    from ant_ai.core.response import ChatLLMResponse
    from ant_ai.core.types import InvocationContext

type ReasoningField = Literal["reasoning_content", "reasoning"]
"""The request field a server reads an assistant message's reasoning from."""


def _copy_containers(value: Any) -> Any:
    """A copy of nested dicts and lists that keeps other values, such as an SDK client."""
    if isinstance(value, dict):
        return {k: _copy_containers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_containers(v) for v in value]
    return value


class BaseChatLLM(ChatLLM):
    """A `ChatLLM` over an SDK with an OpenAI-shaped chat completions API.

    Runs every call the same way: build the request, send it, and turn the
    reply into the library's own types, raising `ContextWindowExceededError`
    when the prompt does not fit. A backend says only how each step is done
    with its SDK, and which environment variables hold its credential and
    endpoint.
    """

    api_key_env: ClassVar[str]
    """Environment variable read when no `api_key` is given."""
    api_base_env: ClassVar[str]
    """Environment variable read when no `api_base` is given."""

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
        self.model: str = model
        self.send_reasoning: bool | ReasoningField = send_reasoning
        self.context_window: int | None = context_window
        self.default_params: dict[str, Any] = _copy_containers(default_params or {})
        self.api_key: str | None = (
            api_key if api_key is not None else os.getenv(self.api_key_env)
        )
        self.api_base: str | None = (
            api_base if api_base is not None else os.getenv(self.api_base_env)
        )

    @abstractmethod
    def _send(self, kwargs: dict[str, Any]) -> Any:
        """Send a request and return the SDK's reply."""

    @abstractmethod
    async def _asend(self, kwargs: dict[str, Any]) -> Any:
        """Send a request asynchronously and return the SDK's reply or stream."""

    @abstractmethod
    def _to_response(self, reply: Any) -> ChatLLMResponse:
        """The library's response for a complete SDK reply."""

    @abstractmethod
    def _delta_chunks(self, delta: Any) -> Iterator[ChatLLMStreamChunk]:
        """The chunks of one streamed delta."""

    @abstractmethod
    def _is_context_overflow(self, exc: Exception) -> bool:
        """Whether the SDK raised `exc` because the prompt does not fit."""

    def _request_kwargs(
        self,
        messages: list[BaseMessage],
        tools: list | None,
        response_format: dict | type[BaseModel] | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """The keyword arguments of one completion request.

        What the call sets wins over `default_params`. Servers reject
        `stream_options` without a stream, and `tool_choice` and
        `parallel_tool_calls` without tools, so these are left out then. The
        containers are copied because LiteLLM writes into `metadata`.
        """
        kwargs: dict[str, Any] = {
            **_copy_containers(self.default_params),
            "model": self.model,
            "messages": [self._provider_message(m) for m in messages],
            "stream": stream,
        }
        if tools:
            kwargs["tools"] = tools
        if not kwargs.get("tools"):
            for name in ("tools", "tool_choice", "parallel_tool_calls"):
                kwargs.pop(name, None)
        if response_format is not None:
            kwargs["response_format"] = response_format
        if kwargs.get("response_format") is None:
            kwargs.pop("response_format", None)
        stream_options = kwargs.pop("stream_options", None) or {}
        if stream:
            kwargs["stream_options"] = {**stream_options, "include_usage": True}
        return kwargs

    def _provider_message(self, message: BaseMessage) -> dict[str, Any]:
        """`message` as the request carries it, with its reasoning if that is sent.

        The reasoning of every assistant message is sent, not only the latest: which
        turns keep it differs by model, and the model's chat template decides.
        """
        data = message.to_provider_dict()
        reasoning = getattr(message, "reasoning", None)
        if self.send_reasoning and message.role == "assistant" and reasoning:
            field = (
                "reasoning_content"
                if self.send_reasoning is True
                else self.send_reasoning
            )
            data[field] = reasoning
        return data

    @contextmanager
    def _translated_errors(self) -> Generator[None]:
        try:
            yield
        except Exception as exc:
            if self._is_context_overflow(exc):
                raise ContextWindowExceededError(self.model) from exc
            raise

    def invoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        kwargs = self._request_kwargs(messages, tools, response_format, stream=False)
        with self._translated_errors():
            return self._to_response(self._send(kwargs))

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        kwargs = self._request_kwargs(messages, tools, response_format, stream=False)
        with self._translated_errors():
            return self._to_response(await self._asend(kwargs))

    def stream(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> AsyncIterator[ChatLLMStreamChunk]:
        async def gen() -> AsyncIterator[ChatLLMStreamChunk]:
            kwargs = self._request_kwargs(messages, tools, response_format, stream=True)
            with self._translated_errors():
                usage = None
                async for chunk in await self._asend(kwargs):
                    if chunk.choices:
                        for item in self._delta_chunks(chunk.choices[0].delta):
                            yield item
                    usage = token_usage(getattr(chunk, "usage", None)) or usage
                if usage is not None:
                    yield ChatLLMStreamChunk(
                        delta=MessageChunk(role="assistant", delta=""),
                        usage=usage,
                    )

        return gen()
