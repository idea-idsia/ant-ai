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
    Usage,
)
from loguru import logger

from ant_ai.acp.server.translator import HVEventToACP
from ant_ai.acp.tools import (
    _acp_capabilities,
    _acp_client,
    _acp_cwd,
    _acp_permissions,
    _acp_session_id,
)
from ant_ai.core.events import (
    FinalAnswerEvent,
    MaxStepsReachedEvent,
    ToolCallingEvent,
    events_to_messages,
)
from ant_ai.core.message import Message
from ant_ai.core.response import TokenUsage

if TYPE_CHECKING:
    from acp.interfaces import Client
    from acp.schema import ClientCapabilities

    from ant_ai.acp.server.sessions import ACPSessions
    from ant_ai.core.events import BaseEvent
    from ant_ai.core.message import BaseMessage
    from ant_ai.core.types import InvocationContext, State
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
    ) -> PromptResponse:
        """Run one turn for the user's `text` and record it in the session."""
        history: list[BaseMessage] = list(sessions.histories.get(session_id, []))
        history.append(Message(role="user", content=text))

        ctx: InvocationContext = self._context_class.from_metadata(
            session_id=session_id
        )
        agent = sessions.agent(session_id)
        state: State = self._workflow.create_state(messages=history)

        # The turn is kept as the model saw it (tool calls and their results
        # included), so a turn that stopped on a clarification still holds the
        # question when the user's reply arrives as the next prompt.
        events: list[BaseEvent] = []
        used: TokenUsage | None = None

        async def run() -> PromptResponse:
            nonlocal used
            stop_reason: StopReason = "end_turn"
            async for event in self._workflow.stream(agent=agent, ctx=ctx, state=state):
                if isinstance(event, MaxStepsReachedEvent):
                    stop_reason = "max_turn_requests"
                if (
                    isinstance(event, (ToolCallingEvent, FinalAnswerEvent))
                    and event.usage is not None
                ):
                    used = event.usage if used is None else used + event.usage
                if client:
                    await self._translator.apply(event, client, session_id)
                events.append(event)
            if session_id in sessions.histories:
                sessions.histories[session_id].extend(
                    [Message(role="user", content=text), *events_to_messages(events)]
                )
                sessions.touch(session_id)
            return PromptResponse(stop_reason=stop_reason)

        response = await self.cancellable(session_id, run())
        if used is not None:
            response.usage = Usage(
                input_tokens=used.input_tokens,
                output_tokens=used.output_tokens,
                total_tokens=used.total_tokens,
            )
        return response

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
