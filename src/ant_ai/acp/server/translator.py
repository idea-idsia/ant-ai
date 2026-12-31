from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from acp.interfaces import Client
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    SessionUpdateTokenUsage,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    Usage,
    UsageUpdate,
    UserMessageChunk,
)

from ant_ai.core.events import (
    BaseEvent,
    ClarificationNeededEvent,
    CompletedEvent,
    ContentDeltaEvent,
    FinalAnswerEvent,
    MaxStepsReachedEvent,
    ReasoningEvent,
    StartEvent,
    ToolCallingEvent,
    ToolResultEvent,
    UpdateEvent,
)
from ant_ai.core.message import (
    BaseMessage,
    Message,
    ToolCall,
    ToolCallMessage,
    ToolCallResultMessage,
)

type SessionUpdate = (
    UserMessageChunk | AgentMessageChunk | ToolCallStart | ToolCallProgress
)

type Handler = Callable[[BaseEvent, Client, str], Awaitable[None]]
type UnboundHandler = Callable[
    ["HVEventToACP", BaseEvent, Client, str], Awaitable[None]
]


def handler(*event_types: type[BaseEvent]):
    """Marks a method as the handler for the given event types."""

    def decorator(fn: UnboundHandler) -> UnboundHandler:
        fn._event_types = event_types  # ty:ignore[missing-attribute]
        return fn

    return decorator


def _text_block(text: str) -> TextContentBlock:
    return TextContentBlock(type="text", text=text)


def _message_chunk(text: str) -> AgentMessageChunk:
    return AgentMessageChunk(
        session_update="agent_message_chunk", content=_text_block(text)
    )


def _thought_chunk(text: str) -> AgentThoughtChunk:
    return AgentThoughtChunk(
        session_update="agent_thought_chunk", content=_text_block(text)
    )


async def _send_unstreamed(
    event: BaseEvent,
    client: Client,
    session_id: str,
    chunk: Callable[[str], AgentMessageChunk | AgentThoughtChunk],
) -> None:
    # If the text was already streamed token-by-token as ContentDeltaEvents (stream_id set on the terminal event), re-sending the whole thing would uplicate it in the client; the deltas already delivered the message.
    if getattr(event, "stream_id", None):
        return
    await client.session_update(session_id=session_id, update=chunk(event.content))


async def _send_usage(event: BaseEvent, client: Client, session_id: str) -> None:
    """Tell the client how full the context is, when the model reported its usage."""
    usage = getattr(event, "usage", None)
    context_window = getattr(event, "context_window", None)
    if usage is None or not context_window:
        return
    context_tokens: int | None = getattr(event, "context_tokens", None)
    if context_tokens is None:
        context_tokens = usage.context_tokens()
    await client.session_update(
        session_id=session_id,
        update=UsageUpdate(
            session_update="usage_update",
            used=context_tokens,
            size=context_window,
        ),
    )


def token_usage_update(event: BaseEvent) -> SessionUpdateTokenUsage | None:
    """The tokens of the model call behind `event`, when the model reported them."""
    if not isinstance(event, (ToolCallingEvent, FinalAnswerEvent)):
        return None
    if (usage := event.usage) is None:
        return None
    return SessionUpdateTokenUsage(
        session_update="token_usage",
        usage=Usage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
            # 0 is also what a model that does not count these reports.
            cached_read_tokens=usage.cache_read_tokens or None,
            thought_tokens=usage.reasoning_tokens or None,
        ),
    )


def _arguments(raw: str) -> Any:
    """Tool call arguments as JSON when they parse, the raw string otherwise."""
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return raw


def _tool_call_start(tool_call: ToolCall) -> ToolCallStart:
    return ToolCallStart(
        session_update="tool_call",
        tool_call_id=tool_call.id,
        title=tool_call.function.name,
        status="in_progress",
        raw_input=_arguments(tool_call.function.arguments),
    )


def _tool_call_done(
    tool_call_id: str, content: str | None, is_error: bool
) -> ToolCallProgress:
    return ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=tool_call_id,
        status="failed" if is_error else "completed",
        raw_output=content or None,
    )


def history_updates(history: list[BaseMessage]) -> list[SessionUpdate]:
    """The session updates that replay a stored conversation, as `session/load` must."""
    updates: list[SessionUpdate] = []
    for message in history:
        if isinstance(message, ToolCallMessage):
            updates.append(_message_chunk(message.content or ""))
            updates.extend(_tool_call_start(tc) for tc in message.tool_calls)
        elif isinstance(message, ToolCallResultMessage):
            updates.append(
                _tool_call_done(message.tool_call_id, message.content, message.is_error)
            )
        elif isinstance(message, Message) and message.content:
            if message.role == "user":
                updates.append(
                    UserMessageChunk(
                        session_update="user_message_chunk",
                        content=_text_block(message.content),
                    )
                )
            elif message.role == "assistant":
                updates.append(_message_chunk(message.content))
    return updates


class HVEventToACP:
    """Translates internal HV events into ACP session-update calls.

    Mirrors :class:`ant_ai.a2a.server.translator.EventToA2A` but targets the ACP
    protocol, using semantic ACP types (AgentMessageChunk, AgentThoughtChunk,
    ToolCallStart, ToolCallProgress) instead of a flat text stream.
    """

    def __init__(self) -> None:
        self._handlers: dict[type[BaseEvent], Handler] = {}
        self._register_handlers()

    def _register_handlers(self) -> None:
        for attr_name in dir(self):
            method = getattr(self, attr_name)
            types = getattr(method, "_event_types", None)
            if types:
                for t in types:
                    self._handlers[t] = method

    async def apply(self, event: BaseEvent, client: Client, session_id: str) -> None:
        """Dispatch *event* to its registered handler.

        Raises:
            ValueError: If no handler is registered for the event type.
        """
        event_handler = self._handlers.get(type(event))
        if event_handler is None:
            raise ValueError(
                f"No handler registered for event type: {type(event).__name__}"
            )
        await event_handler(event, client, session_id)

    @handler(StartEvent, UpdateEvent, MaxStepsReachedEvent, CompletedEvent)
    async def _noop(self, event: BaseEvent, client: Client, session_id: str) -> None:
        pass

    @handler(FinalAnswerEvent, ClarificationNeededEvent)
    async def _agent_message(
        self, event: BaseEvent, client: Client, session_id: str
    ) -> None:
        await _send_unstreamed(event, client, session_id, _message_chunk)
        await _send_usage(event, client, session_id)

    @handler(ReasoningEvent)
    async def _agent_thought(
        self, event: BaseEvent, client: Client, session_id: str
    ) -> None:
        await _send_unstreamed(event, client, session_id, _thought_chunk)

    @handler(ContentDeltaEvent)
    async def _content_delta(
        self, event: BaseEvent, client: Client, session_id: str
    ) -> None:
        assert isinstance(event, ContentDeltaEvent)
        if not event.delta:
            return
        if event.target_kind == "reasoning":
            update = _thought_chunk(event.delta)
        elif event.target_kind == "content":
            update = _message_chunk(event.delta)
        else:
            # tool-calling fragments are surfaced via ToolCallingEvent instead
            return
        await client.session_update(session_id=session_id, update=update)

    @handler(ToolCallingEvent)
    async def _tool_call_start(
        self, event: BaseEvent, client: Client, session_id: str
    ) -> None:
        assert isinstance(event, ToolCallingEvent)
        # acp-ui only attaches tool_call updates to an existing assistant message; if none exists yet the update is silently dropped. The chunk creates it, and carries the text the model wrote before the calls unless it was already streamed.
        reason = "" if event.stream_id else event.content
        await client.session_update(
            session_id=session_id, update=_message_chunk(reason)
        )
        for tool_call in event.tool_calls:
            await client.session_update(
                session_id=session_id, update=_tool_call_start(tool_call)
            )
        await _send_usage(event, client, session_id)

    @handler(ToolResultEvent)
    async def _tool_call_done(
        self, event: BaseEvent, client: Client, session_id: str
    ) -> None:
        assert isinstance(event, ToolResultEvent)
        await client.session_update(
            session_id=session_id,
            update=_tool_call_done(event.tool_call_id, event.content, event.is_error),
        )
