from pydantic import BaseModel, Field

from ant_ai.core.message import Message, MessageChunk, ToolCall


class TokenUsage(BaseModel):
    """The tokens of one model call, in the same shape for every backend."""

    input_tokens: int = Field(description="Tokens of the prompt sent to the model.")
    output_tokens: int = Field(description="Tokens the model generated.")
    cache_read_tokens: int = Field(
        default=0, description="Input tokens read from the provider's cache."
    )
    reasoning_tokens: int = Field(
        default=0, description="Output tokens the model spent on reasoning."
    )

    @property
    def total_tokens(self) -> int:
        """Tokens of the call: the prompt and all that the model generated."""
        return self.input_tokens + self.output_tokens

    def context_tokens(self, *, with_reasoning: bool = False) -> int:
        """Tokens this call leaves in the conversation: the prompt and the reply.

        The reasoning counts only `with_reasoning`, when the LLM sends it back.
        """
        reply: int = self.output_tokens
        if not with_reasoning:
            # Some servers do not include the reasoning in the output tokens.
            reply = max(0, reply - self.reasoning_tokens)
        return self.input_tokens + reply

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )


class ChatLLMResponse(BaseModel):
    """Response from a chat-based LLM. It follows a OpenAI-like structure."""

    message: Message = Field(
        description="The assistant message returned by the model.",
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="Tool calls requested by the model. Empty when the model produced a text answer.",
    )
    finish_reason: str | None = Field(
        default=None,
        description="The reason the model stopped generating (e.g. 'stop', 'tool_calls').",
    )
    usage: TokenUsage | None = Field(
        default=None,
        description="Tokens of the call, when the model reports them.",
    )
    reasoning: str | None = Field(
        default=None,
        description="Reasoning/thinking content produced by the model, if supported.",
    )


class ChatLLMStreamChunk(BaseModel):
    """A chunk of a streaming response from a chat-based LLM."""

    delta: MessageChunk = Field(
        description="Newly streamed text fragment, not the accumulated response so far.",
    )
    reasoning_delta: str | None = Field(
        default=None,
        description="Reasoning/thinking text fragment, if the provider streams it.",
    )
    tool_calls: dict | None = Field(
        default=None,
        description="Partial tool call data streamed incrementally alongside the delta.",
    )
    usage: TokenUsage | None = Field(
        default=None,
        description="Tokens of the whole response, on the chunk that reports them (usually the last).",
    )
