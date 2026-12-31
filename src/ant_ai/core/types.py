from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field

from ant_ai.core.message import BaseMessage
from ant_ai.core.response import TokenUsage


class InvocationContext(BaseModel):
    """Request-scoped execution context. Treat as read-only during a request.

    Subclass to carry deployment-specific fields through a run -- tools that
    declare a `ctx` parameter receive the instance, and the A2A/ACP entry
    points build it for you via `from_metadata`:

        class MyContext(InvocationContext):
            tenant: str = ""
            tags: list[str] | None = None

            def trace_attributes(self) -> dict[str, Any]:
                return {**super().trace_attributes(), "tags": self.tags}

        A2AServer(..., context_class=MyContext)
    """

    model_config = ConfigDict(frozen=True)

    session_id: str
    user_id: str | None = Field(default=None)
    llm_settings: dict[str, Any] | None = Field(default=None)
    workflow_settings: dict[str, Any] | None = Field(default=None)

    @classmethod
    def from_metadata(
        cls, *, session_id: str, metadata: Mapping[str, Any] | None = None
    ) -> Self:
        """Build a context from request metadata (e.g. an A2A message's `metadata`).

        Fields are matched by name -- a `user_id` key fills `user_id`, and any field
        a subclass declares is filled the same way. Unknown keys are ignored.
        `session_id` always comes from the argument, never from the metadata.
        Override to map a different wire shape onto your fields.
        """
        return cls.model_validate({**(metadata or {}), "session_id": session_id})

    def outbound_metadata(self) -> dict[str, Any]:
        """What this context forwards when the run calls another agent over A2A.

        Only sent to agents whose `A2AConfig.trusted` is on -- whether a callee
        is trusted is decided per agent, not here. The default is
        every set field except `session_id` (it travels as the A2A `context_id`)
        and `llm_settings` / `workflow_settings`, which are the callee's own.
        Override to withhold more; the callee's `from_metadata` rebuilds it.
        """
        return self.model_dump(
            exclude={"session_id", "llm_settings", "workflow_settings"},
            exclude_none=True,
        )

    def trace_attributes(self) -> dict[str, Any]:
        """Fields bound to the run's trace and sent with `workflow.start`.

        Sinks read these by name: the Langfuse sink, for instance, forwards
        `session_id`, `user_id` and `tags`. Override to add your own; keep
        secrets out, since these end up in whatever observability backend is
        configured.
        """
        return {"session_id": self.session_id, "user_id": self.user_id}


class ContextUsage(BaseModel):
    """The tokens the model reported for a conversation, and the messages they cover."""

    model_config = ConfigDict(frozen=True)

    agent: tuple[str, str] | None = Field(
        default=None,
        description="Name and system prompt of the agent that made the call.",
    )
    input_tokens: int = Field(
        description="Tokens of the last prompt: the system prompt, the tools and the covered messages.",
    )
    reply: TokenUsage | None = Field(
        default=None,
        description="Tokens of the call that wrote the message after the covered ones, when reported.",
    )
    message_count: int = Field(
        description="How many messages, from the first, the prompt held.",
    )
    message_size: int = Field(
        description="Characters of those messages, which tell whether they were changed since.",
    )
    compressed_tokens: int = Field(
        default=0,
        description="Tokens of the first prompt after the last compression, 0 if there was none.",
    )

    @classmethod
    def of(
        cls,
        messages: list[BaseMessage],
        prompt: TokenUsage,
        reply: TokenUsage | None,
        agent: tuple[str, str] | None = None,
        compressed_tokens: int = 0,
    ) -> Self:
        """The usage of a call on `messages`, answered by the call that used `reply`."""
        return cls(
            agent=agent,
            input_tokens=prompt.input_tokens,
            reply=reply,
            message_count=len(messages),
            message_size=_size(messages),
            compressed_tokens=compressed_tokens,
        )

    def covers(self, messages: list[BaseMessage]) -> bool:
        """Whether `messages` still starts with the messages of the prompt."""
        return (
            len(messages) >= self.message_count
            and _size(messages[: self.message_count]) == self.message_size
        )


def _size(messages: list[BaseMessage]) -> int:
    return sum(len(str(m.to_provider_dict())) for m in messages)


class State(BaseModel):
    """Shared mutable state passed through agent steps and workflow nodes.

    Subclass to add domain-specific fields:

        class MyState(State):
            user_id: str = ""
    """

    messages: list[BaseMessage] = Field(default_factory=list)
    artefacts: list[Any] = Field(default_factory=list)
    compression_context: list[BaseMessage] | None = Field(
        default=None,
        exclude=True,
        description="The compressed conversation baseline, set when history compression fires this turn, so a transport can persist it.",
    )
    context_usage: ContextUsage | None = Field(
        default=None,
        exclude=True,
        description="Tokens of the agent's last model call on this conversation, when the model reports them.",
    )

    @property
    def last_message(self) -> BaseMessage:
        """Returns the last message in the conversation, if any."""
        if not self.messages:
            raise ValueError("No messages in conversation")
        return self.messages[-1]

    def add_message(self, message: BaseMessage) -> None:
        self.messages.append(message)
