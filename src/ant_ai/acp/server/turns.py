from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import TYPE_CHECKING, Any

from acp.schema import (
    EmbeddedResourceContentBlock,
    PromptResponse,
    StopReason,
    TextContentBlock,
    TextResourceContents,
)
from loguru import logger

from ant_ai.acp.server.translator import HVEventToACP, token_usage_update
from ant_ai.acp.tools import (
    _acp_capabilities,
    _acp_client,
    _acp_cwd,
    _acp_permissions,
    _acp_session_id,
)
from ant_ai.core.events import MaxStepsReachedEvent, events_to_messages
from ant_ai.core.message import Message, hash_messages

if TYPE_CHECKING:
    from acp.interfaces import Client
    from acp.schema import ClientCapabilities

    from ant_ai.acp.server.sessions import ACPSessions
    from ant_ai.core.events import BaseEvent
    from ant_ai.core.message import BaseMessage
    from ant_ai.core.types import ContextUsage, InvocationContext, State
    from ant_ai.workflow.workflow import Workflow


def prompt_text(prompt: list[Any]) -> str:
    """The text of a prompt's text blocks and embedded text resources."""
    parts = []
    for block in prompt:
        if isinstance(block, TextContentBlock):
            if block.text:
                parts.append(block.text)
        elif isinstance(block, EmbeddedResourceContentBlock):
            r = block.resource
            if isinstance(r, TextResourceContents) and r.text:
                parts.append(f"[File: {r.uri}]\n{r.text}")
    return "\n".join(parts)


def bind_turn(
    session_id: str,
    sessions: ACPSessions,
    client: Client | None,
    capabilities: ClientCapabilities | None,
) -> None:
    """Expose the session to the ACP tools for the prompt turn being handled."""
    _acp_client.set(client)
    _acp_session_id.set(session_id)
    _acp_capabilities.set(capabilities)
    _acp_permissions.set(sessions.permissions.setdefault(session_id, {}))
    cwd: str | None = sessions.cwds.get(session_id)
    _acp_cwd.set(cwd)
    logger.debug(
        "acp: prompt session={} cwd='{}' fs_read={} fs_write={} terminal={}",
        session_id[:8],
        cwd,
        bool(capabilities and capabilities.fs and capabilities.fs.read_text_file),
        bool(capabilities and capabilities.fs and capabilities.fs.write_text_file),
        bool(capabilities and capabilities.terminal),
    )


class ACPTurnRunner:
    """Runs a session's prompts, model turns and code commands, one cancellable task each."""

    def __init__(
        self, workflow: Workflow[State], context_class: type[InvocationContext]
    ) -> None:
        self._workflow: Workflow[State] = workflow
        self._context_class: type[InvocationContext] = context_class
        self._running: dict[str, asyncio.Task[PromptResponse]] = {}
        self._translator = HVEventToACP()

    async def run(
        self,
        session_id: str,
        text: str,
        sessions: ACPSessions,
        client: Client | None,
        capabilities: ClientCapabilities | None = None,
    ) -> PromptResponse:
        """Run one turn for the user's `text` and record it in the session."""
        question = Message(role="user", content=text)
        start: str = hash_messages(sessions.histories.get(session_id, []))

        ctx: InvocationContext = self._context_class.from_metadata(
            session_id=session_id
        )
        agent = sessions.agent(session_id)
        state: State = self._workflow.create_state(
            messages=[*sessions.context(session_id), question]
        )
        reported: ContextUsage | None = sessions.usages.get(session_id)
        if reported is not None and reported.covers(state.messages):
            state.context_usage = reported

        # The turn is kept as the model saw it (tool calls and their results
        # included), so a turn that stopped on a clarification still holds the
        # question when the user's reply arrives as the next prompt.
        events: list[BaseEvent] = []
        session_caps = capabilities.session if capabilities else None
        wants_usage = bool(session_caps and session_caps.token_usage is not None)

        async def run() -> PromptResponse:
            stop_reason: StopReason = "end_turn"
            compressed: list[BaseMessage] | None = None
            compressed_events: int = 0
            async for event in self._workflow.stream(agent=agent, ctx=ctx, state=state):
                if state.compression_context is not compressed:
                    compressed = state.compression_context
                    compressed_events = len(events)
                if isinstance(event, MaxStepsReachedEvent):
                    stop_reason = "max_turn_requests"
                if client:
                    # Before the event's own updates, so that a cancel while they
                    # are sent does not lose tokens already spent.
                    if wants_usage and (usage := token_usage_update(event)):
                        await client.session_update(session_id=session_id, update=usage)
                    await self._translator.apply(event, client, session_id)
                events.append(event)
            if session_id in sessions.histories:
                history = sessions.histories[session_id]
                # Not when a command or another turn changed it during this one.
                unchanged: bool = hash_messages(history) == start
                before = events_to_messages(events[:compressed_events])
                count: int = len(history) + 1 + len(before)
                history.extend([question, *events_to_messages(events)])
                if unchanged:
                    if compressed is not None:
                        covered: str = hash_messages(history[:count])
                        sessions.compressed[session_id] = compressed, count, covered
                    if state.context_usage is not None:
                        sessions.usages[session_id] = state.context_usage
                    else:
                        sessions.usages.pop(session_id, None)
                sessions.touch(session_id)
            return PromptResponse(stop_reason=stop_reason)

        return await self.cancellable(session_id, run())

    async def cancellable(
        self, session_id: str, work: Coroutine[Any, Any, PromptResponse]
    ) -> PromptResponse:
        """Run a prompt's `work` so that `cancel` can stop it."""
        # A task of its own, so that `cancel` can stop it without stopping the
        # connection that is waiting for the prompt's response.
        task = asyncio.ensure_future(work)
        self._running[session_id] = task
        try:
            return await task
        except asyncio.CancelledError:
            # Only a `cancel` from the client ends the prompt normally; a
            # cancellation of the prompt itself goes on up.
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            return PromptResponse(stop_reason="cancelled")
        finally:
            if self._running.get(session_id) is task:
                del self._running[session_id]

    def cancel(self, session_id: str) -> None:
        task = self._running.get(session_id)
        if task is not None:
            task.cancel()
