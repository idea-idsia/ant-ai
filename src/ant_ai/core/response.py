from pydantic import BaseModel, Field

from ant_ai.core.message import Message, MessageChunk, ToolCall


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
    usage: dict | None = Field(
        default=None,
        description="Token usage statistics reported by the model.",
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
    usage: dict | None = Field(
        default=None,
        description="Token usage statistics of the whole response, on the chunk that reports them (usually the last).",
    )


class TokenUsage(BaseModel):
    """The tokens of one model call, and the size of the model's context window."""

    input_tokens: int = Field(description="Tokens of the prompt sent to the model.")
    output_tokens: int = Field(description="Tokens the model generated.")
    context_window: int | None = Field(
        default=None,
        description="Maximum input tokens of the model, when known.",
    )

    @property
    def used(self) -> int:
        """Tokens in the conversation after this call: the prompt and the reply."""
        return self.input_tokens + self.output_tokens
