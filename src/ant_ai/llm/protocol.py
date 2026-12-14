from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel

from ant_ai.core.message import BaseMessage, MessageChunk
from ant_ai.core.response import ChatLLMResponse, ChatLLMStreamChunk

if TYPE_CHECKING:
    from ant_ai.core.types import InvocationContext


class ChatLLM(Protocol):
    """Interface for a language model that generates chat responses.

    Every backend is constructed as `Backend(model, *, api_key=None,
    api_base=None, context_window=None)` and exposes the first three as
    attributes. A caller can therefore
    point any backend at its own deployment (a vLLM server, a proxy, …) without
    knowing which one it holds, and keep the secret under its own name instead
    of the one the provider's SDK reads from the environment.

    Attributes:
        model: Model identifier in the backend's own naming scheme.
        api_key: Credential for the endpoint, or None to let the backend fall
            back to its provider's environment variable.
        api_base: Endpoint URL, or None for the provider's default.
    """

    model: str
    api_key: str | None
    api_base: str | None

    @property
    def context_window(self) -> int | None:
        """Maximum input tokens, when known."""
        return None

    def invoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        """Send messages and return a complete response synchronously.

        Args:
            messages: Conversation history to send to the model.
            ctx: Invocation context, or None if not available.
            tools: Tool schemas to expose to the model, or None for no tools.
            response_format: Constrain the output to a JSON schema or Pydantic model.

        Returns:
            The complete model response.
        """
        raise NotImplementedError

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        """Send messages and return a complete response asynchronously.

        Args:
            messages: Conversation history to send to the model.
            ctx: Invocation context, or None if not available.
            tools: Tool schemas to expose to the model, or None for no tools.
            response_format: Constrain the output to a JSON schema or Pydantic model.

        Returns:
            The complete model response.
        """
        raise NotImplementedError

    def stream(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> AsyncIterator[ChatLLMStreamChunk]:
        """Send messages and stream the response as chunks.

        Backends that generate tokens incrementally (e.g. OpenAI, LiteLLM)
        override this for true token-by-token delivery. The default here
        falls back to `ainvoke()` and re-emits its result as a single chunk,
        so any `ChatLLM` implementation — including test doubles and
        backends with no incremental API — supports `.stream()` without
        extra work, just without the live granularity.

        Args:
            messages: Conversation history to send to the model.
            ctx: Invocation context, or None if not available.
            tools: Tool schemas to expose to the model, or None for no tools.
            response_format: Constrain the output to a JSON schema or Pydantic model.

        Returns:
            An async iterator of response chunks.
        """

        async def gen() -> AsyncIterator[ChatLLMStreamChunk]:
            response: ChatLLMResponse = await self.ainvoke(
                messages, ctx=ctx, tools=tools, response_format=response_format
            )
            reasoning = getattr(response, "reasoning", None)
            if response.message.content or reasoning:
                yield ChatLLMStreamChunk(
                    delta=MessageChunk(
                        role=response.message.role,
                        delta=response.message.content or "",
                    ),
                    reasoning_delta=reasoning,
                )
            for i, tool_call in enumerate(response.tool_calls or []):
                yield ChatLLMStreamChunk(
                    delta=MessageChunk(role="assistant", delta=""),
                    tool_calls={
                        "index": i,
                        "id": tool_call.id,
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                )
            if response.usage:
                yield ChatLLMStreamChunk(
                    delta=MessageChunk(role="assistant", delta=""),
                    usage=response.usage,
                )

        return gen()
