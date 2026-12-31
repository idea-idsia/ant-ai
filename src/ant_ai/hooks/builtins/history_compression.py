from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SkipValidation,
    model_validator,
)

from ant_ai.core.message import (
    BaseMessage,
    Message,
    ToolCallMessage,
    ToolCallResultMessage,
    sanitize_messages,
)
from ant_ai.core.tokens import estimate_tokens
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks.protocol import AgentHook
from ant_ai.steps.tracing import generation_span, record_response

if TYPE_CHECKING:
    from ant_ai.llm.protocol import ChatLLM
    from ant_ai.tools.owner import ToolOwner

_SUMMARY_PREFIX = "[Conversation summary] "
_NO_WINDOW = (
    "HistoryCompressionHook needs a context window for max_token_ratio, and the "
    "agent's LLM does not know its own: set context_window on the hook or on the LLM."
)
# Share of the context window the conversation must grow by between two summaries.
_MIN_GAIN = 0.1
# Between a kept user message and the summary added to it.
_SUMMARY_SEPARATOR = f"\n\n{_SUMMARY_PREFIX}"
_SUMMARISE_PROMPT = (
    "Summarise the following conversation history concisely, "
    "preserving key facts, decisions, and context:\n\n"
)


def _message_text(m: BaseMessage) -> str:
    """Return a human-readable single-line representation of a message.

    Plain messages use ``role: content``.  Tool calls list function names and
    their arguments so the summariser sees what was invoked, not an empty line.
    Tool results prefix the tool name so the summariser can match call to result.
    """
    if isinstance(m, ToolCallMessage):
        calls = "; ".join(
            f"{tc.function.name}({tc.function.arguments})" for tc in m.tool_calls
        )
        prefix = f"{m.content} " if m.content else ""
        return f"assistant: {prefix}[tool calls]: {calls}"
    if isinstance(m, ToolCallResultMessage):
        return f"tool [{m.name}]: {m.content or ''}"
    return f"{m.role}: {m.content or ''}"


def _prompt_limit(llm: ChatLLM | None, window: int, ratio: float) -> float:
    """`ratio` of `window`, or less when `llm` needs more room for its `max_tokens`."""
    params: dict[str, Any] = getattr(llm, "default_params", None) or {}
    reply: int = params.get("max_completion_tokens") or params.get("max_tokens") or 0
    # A reply as large as the window cannot be meant to share it with the prompt.
    return min(ratio * window, window - reply) if reply < window else ratio * window


def _split_summary(message: BaseMessage) -> tuple[BaseMessage, list[BaseMessage]]:
    """Take the summary an earlier compression added to `message` back out of it."""
    content, found, summary = (message.content or "").partition(_SUMMARY_SEPARATOR)
    if not found:
        return message, []
    return message.model_copy(update={"content": content}), [
        Message(role="user", content=f"{_SUMMARY_PREFIX}{summary}")
    ]


class HistoryCompressionHook(AgentHook, BaseModel):
    """Monitors conversation history in ``State`` and compresses older messages via LLM summarisation when a configurable threshold is exceeded.

    The compressed summary replaces the older messages as a single ``user``
    message, keeping the context window manageable for long-running agents. It is
    not a ``system`` message: the agent's system prompt is sent first, and many chat
    templates (Qwen3.5's, for one) reject a system message anywhere else.
    Triggers in ``before_model`` (once per outer loop step, never on retries);
    preserves the most recent ``keep_last`` messages verbatim, and the reply before
    them when they start with a user message, and the first ``keep_first`` ahead of
    the summary (none by default). When those end with a user message, the summary is
    added to the end of it, so that no two user messages follow each other. The internal
    summarisation LLM call does not go through hooks to avoid infinite recursion.

    At least one of ``max_messages`` or ``max_token_ratio`` must be provided.
    ``max_token_ratio`` uses the tokens the model reported for its last call, which
    include the system prompt and the tools, and estimates only the messages it has not
    received yet: all of them when it reported none, or when the messages of that call
    were changed. ``context_window`` defaults to that of the agent's LLM; building the
    agent fails when neither is known. It compresses sooner to leave room for the
    ``max_tokens`` in the ``default_params`` of the LLM, or when the window of ``llm`` is
    smaller. After a compression, the conversation must grow by a tenth of the window,
    or fill it, before the next.

    The summary is made from the messages as the model received them (see
    ``AgentHook.model_view``), so it fits where the last prompt did.

    Example:

        ```python
        hook = HistoryCompressionHook(
            llm=llm,
            max_messages=30,
            max_token_ratio=0.75,
        )
        agent = Agent(llm=llm, tools=[...], hooks=[hook])
        ```
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: ClassVar[str] = "history_compression"
    llm: SkipValidation[Any] = Field(
        description="Language model used to produce the history summary.",
    )
    max_messages: int | None = Field(
        default=None,
        description="Compress when the conversation reaches this many messages.",
    )
    max_token_ratio: float | None = Field(
        default=None,
        description=(
            "Compress when the tokens of the conversation reach this fraction of ``context_window`` (e.g. ``0.75`` triggers at 75 %)."
        ),
    )
    context_window: int | None = Field(
        default=None,
        description="Total token capacity of the agent's model; by default the ``context_window`` of the agent's LLM.",
    )
    keep_last: int = Field(
        default=4,
        description="Number of most-recent messages always preserved verbatim.",
    )
    keep_first: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of first messages always preserved verbatim, ahead of the summary: "
            "``1`` keeps the task of an agent given one as its first message."
        ),
    )
    count_reasoning: bool = Field(
        default=False,
        description=(
            "Count the reasoning of assistant messages towards ``max_token_ratio``, "
            "as is always done when the agent's LLM has ``send_reasoning``. "
            "Reasoning is never part of the summary."
        ),
    )

    _owner: ToolOwner | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Self:
        if self.max_messages is None and self.max_token_ratio is None:
            raise ValueError(
                "At least one of max_messages or max_token_ratio must be set."
            )
        return self

    def bind_to(self, owner: ToolOwner) -> AgentHook:
        """Return this hook with the context window of the agent's LLM, if it has none.

        Raises:
            ValueError: If the window is needed and the LLM does not know it either.
        """
        window: int | None = self.context_window
        if window is None:
            window = getattr(owner.llm, "context_window", None)
        if window is None and self.max_token_ratio is not None:
            raise ValueError(_NO_WINDOW)
        bound: Self = self.model_copy(update={"context_window": window})
        bound._owner = owner
        return bound

    def _view(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """`messages` as the model receives them."""
        return messages if self._owner is None else self._owner.model_view(messages)

    def _limit(self, ratio: float) -> float:
        """Most tokens the conversation may take: `ratio` of the window, or less.

        The summariser has to fit the conversation too, so its window counts as well.
        """
        if self.context_window is None:
            raise ValueError(_NO_WINDOW)
        agent_llm = None if self._owner is None else self._owner.llm
        limit: float = _prompt_limit(agent_llm, self.context_window, ratio)
        window: int | None = getattr(self.llm, "context_window", None)
        if window is None or self.llm is agent_llm:
            return limit
        return min(limit, _prompt_limit(self.llm, window, ratio))

    def _counts_reasoning(self) -> bool:
        llm = None if self._owner is None else self._owner.llm
        return self.count_reasoning or bool(getattr(llm, "send_reasoning", False))

    def _estimate_unread(self, messages: list[BaseMessage]) -> int:
        """Tokens of messages the model has not received yet."""
        chars: int = sum(len(_message_text(m)) for m in messages)
        if self._counts_reasoning():
            chars += sum(len(getattr(m, "reasoning", None) or "") for m in messages)
        return estimate_tokens(chars)

    def _context_tokens(self, state: State, view: list[BaseMessage]) -> int:
        """Tokens of the conversation: as reported, plus an estimate of what is unread."""
        last = state.context_usage
        if last is None or not last.covers(state.messages):
            return self._estimate_unread(view)
        tokens: int = last.input_tokens
        unread: list[BaseMessage] = view[last.message_count :]
        if last.reply is not None and unread and unread[0].role == "assistant":
            reply = last.reply.model_copy(update={"input_tokens": tokens})
            tokens = reply.context_tokens(with_reasoning=self._counts_reasoning())
            unread = unread[1:]
        return tokens + self._estimate_unread(unread)

    def _should_compress(self, state: State, view: list[BaseMessage]) -> bool:
        """Whether a threshold is reached and a summary would make enough room.

        A summary does not shrink the system prompt, the tools or the kept messages:
        when these alone reach the threshold, each step would summarise the summary of
        the one before. So the conversation must have grown since the last one, the
        less the nearer the window is to full.
        """
        if self.max_messages is not None and len(view) >= self.max_messages:
            return True
        if self.max_token_ratio is None:
            return False
        tokens: int = self._context_tokens(state, view)
        if tokens < self._limit(self.max_token_ratio):
            return False
        last = state.context_usage
        growth: int = tokens - (0 if last is None else last.compressed_tokens)
        full: float = self._limit(1)
        return growth >= min(_MIN_GAIN * full, full - tokens)

    def _sanitize(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        messages = sanitize_messages(messages)
        # Checkpoints of 1.18 and earlier hold the summary as a system message.
        if (
            messages
            and messages[0].role == "system"
            and (messages[0].content or "").startswith(_SUMMARY_PREFIX)
        ):
            messages[0] = Message(role="user", content=messages[0].content)
        return messages

    async def before_model(self, state: State, ctx: InvocationContext | None) -> None:
        """Sanitize history and compress when a threshold is exceeded.

        Args:
            state: Current agent state whose ``messages`` may be compressed.
            ctx: Invocation context, or None if not available.
        """
        state.messages = self._sanitize(state.messages)

        messages: list[BaseMessage] = state.messages
        view: list[BaseMessage] = self._view(messages)
        if len(messages) <= self.keep_last or not self._should_compress(state, view):
            return

        # messages[:-0] is [] in Python, so handle keep_last=0 ("compress all") explicitly.
        keep_from: int = (
            len(messages) - self.keep_last if self.keep_last > 0 else len(messages)
        )

        # Slide left: never bisect a tool-result group at the boundary.  A tool
        # role message must always be preceded by its ToolCallMessage; slide left
        # until the boundary lands on the call or on a non-tool message.
        # After _sanitize every ToolCallMessage in the list has complete results,
        # so no slide-right is needed.
        while 0 < keep_from < len(messages) and messages[keep_from].role == "tool":
            keep_from -= 1

        # Slide right: the kept head takes the results of a call it ends with.
        head_end: int = min(self.keep_first, len(messages))
        while head_end < len(messages) and messages[head_end].role == "tool":
            head_end += 1

        # The summary goes into a user message the kept head ends with.
        merge: bool = head_end > 0 and messages[head_end - 1].role == "user"

        # Keep the reply before a leading user message too: some chat templates
        # reject two user messages in a row, and the summary is one.
        if (
            head_end + (0 if merge else 1) < keep_from < len(messages)
            and messages[keep_from].role == "user"
            and messages[keep_from - 1].role == "assistant"
        ):
            keep_from -= 1

        head: list[BaseMessage] = messages[:head_end]
        to_compress: list[BaseMessage] = view[head_end:keep_from]
        keep: list[BaseMessage] = messages[max(keep_from, head_end) :]

        # Nothing compressible after boundary adjustment (e.g. history starts with a
        # tool-call group that would be broken by any split, or head and tail meet).
        # A summary alone is not summarised again.
        if all((m.content or "").startswith(_SUMMARY_PREFIX) for m in to_compress):
            return

        if merge:
            head[-1], earlier = _split_summary(head[-1])
            to_compress = earlier + to_compress

        history_text: str = "\n".join(_message_text(m) for m in to_compress)
        summary_request: list[BaseMessage] = [
            Message(role="user", content=f"{_SUMMARISE_PROMPT}{history_text}")
        ]

        async with generation_span(
            self.llm, summary_request, metadata={"message_count": len(to_compress)}
        ) as span:
            response = await self.llm.ainvoke(summary_request, ctx=ctx)
            record_response(span, response)
        summary = response.message.content or ""

        if merge:
            content = f"{head[-1].content or ''}{_SUMMARY_SEPARATOR}{summary}"
            head[-1] = head[-1].model_copy(update={"content": content})
        else:
            head.append(Message(role="user", content=f"{_SUMMARY_PREFIX}{summary}"))
        state.messages = [*head, *keep]
        state.context_usage = None
        # Record the compressed baseline (everything before the current trigger message)
        # so transport layers can persist it for durability across turns.
        # sanitize_messages removes any tool-call group whose result is the trigger
        # (the last message), which would otherwise leave an orphaned ToolCallMessage
        # in the persisted checkpoint and cause a 400 on the next turn.
        state.compression_context = sanitize_messages(list(state.messages[:-1]))
