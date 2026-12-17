from __future__ import annotations

from contextlib import aclosing
from typing import ClassVar, Literal

from a2a.types import AgentCard
from pydantic import Field, PrivateAttr

from ant_ai.a2a.client.client import A2AClient
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.client.connection import AgentClientError
from ant_ai.a2a.protocol import current_session_id
from ant_ai.core.events import (
    ClarificationNeededEvent,
    CompletedEvent,
    FinalAnswerEvent,
    MaxStepsReachedEvent,
)
from ant_ai.core.types import InvocationContext
from ant_ai.tools.tool import Tool, ToolError

_MAX_PENDING_TASKS = 1024


class A2AAgentTool(Tool):
    """
    A tool that provides an interface to interact with the Agent via the A2A protocol.

    Build it with `from_card` when the remote agent's card is known, or with
    `await A2AAgentTool.connect(config)` to fetch it.
    """

    host_only: ClassVar[bool] = True

    config: A2AConfig = Field(..., description="Configuration for the A2A client.")
    agent_input_description: str = Field(
        default="Message to send to the agent. Contains all the necessary information to answer the question in a clear way.",
        description="Description of the input to the agent. This description will be used by the agent to generate the prompt for remote agent request.",
    )

    _client: A2AClient | None = PrivateAttr(default=None)
    # Remote tasks waiting on an answer, by caller session. The tool instance is
    # shared by every session, so one slot would hand a task to the wrong one.
    _pending_tasks: dict[str, str] = PrivateAttr(default_factory=dict)

    @classmethod
    def from_card(
        cls,
        config: A2AConfig,
        agent_card: AgentCard,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> A2AAgentTool:
        """Build a tool that calls the agent `agent_card` describes.

        Args:
            config: How to reach the remote agent.
            agent_card: The remote agent's card.
            name: The tool's name; the card's name by default.
            description: The tool's description; built from the card by default.

        Returns:
            The tool.
        """
        return cls._for(
            A2AClient(config, agent_card=agent_card), agent_card, name, description
        )

    @classmethod
    async def connect(
        cls,
        config: A2AConfig,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> A2AAgentTool:
        """Fetch the card of the agent at `config.endpoint` and build a tool calling it.

        Args:
            config: How to reach the remote agent.
            name: The tool's name; the card's name by default.
            description: The tool's description; built from the card by default.

        Returns:
            The tool.

        Raises:
            AgentClientError: The card could not be fetched.
        """
        client = A2AClient(config)
        return cls._for(client, await client.get_agent_card(), name, description)

    @classmethod
    def _for(
        cls,
        client: A2AClient,
        agent_card: AgentCard,
        name: str | None,
        description: str | None,
    ) -> A2AAgentTool:
        tool = cls(
            name=name or agent_card.name,
            description=description or _describe(agent_card),
            config=client.config,
        )
        tool.parameters = {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": tool.agent_input_description,
                }
            },
            "required": ["message"],
        }
        tool._client = client
        tool._func = tool._call_remote
        tool._wants_ctx = True
        return tool

    @property
    def is_namespace(self) -> Literal[False]:
        return False

    async def _call_remote(
        self, message: str, ctx: InvocationContext | None = None
    ) -> str:
        """Send `message` to the remote agent and return its answer.

        When the remote agent asks a question instead (its task ends
        `input-required`), the call fails with a `ToolError` carrying the
        question, as `as_tool()` does: the calling model answers it or
        asks the user. The next call in the same session continues that
        task (its `task_id`), so the remote agent resumes with its own
        history and reads the message as the answer.
        """
        if self._client is None:
            raise RuntimeError(
                "A2AAgentTool has no client: build it with `from_card` or `connect`."
            )

        # The A2A executor sets the ambient session; a caller run anywhere
        # else (in-process, ACP) carries it only in its `ctx`.
        session_id: str | None = current_session_id.get(None) or (
            ctx.session_id if ctx else None
        )
        # Without a session there is nothing to keep a waiting task for:
        # it would be shared by every caller of this tool.
        pending: str | None = (
            self._pending_tasks.get(session_id) if session_id else None
        )
        try:
            answer: str = await self._answer(
                self._client, message, ctx, session_id=session_id, task_id=pending
            )
        except AgentClientError as exc:
            # A failed request keeps the waiting task, so a retry still
            # continues it, unless the remote agent rejected the task
            # (gone, finished, other context): retrying it cannot work.
            if pending and exc.rejected_by_agent:
                self._pending_tasks.pop(session_id, None)
            raise
        if session_id:
            self._pending_tasks.pop(session_id, None)
        return answer

    async def _answer(
        self,
        client: A2AClient,
        message: str,
        ctx: InvocationContext | None,
        *,
        session_id: str | None,
        task_id: str | None,
    ) -> str:
        last_text: str = ""
        answer: str | None = None
        stopped: bool = False
        # aclosing: an early exit closes the request now, not at garbage collection.
        async with aclosing(
            client.send_message(
                message,
                context_id=session_id,
                # Only an agent marked `trusted` receives the caller's context.
                request_metadata=ctx.outbound_metadata()
                if ctx and self.config.trusted
                else None,
                task_id=task_id,
            )
        ) as events:
            # Read to the end: a workflow's later agents answer after the first.
            async for ev in events:
                if ev.content:
                    last_text = ev.content
                if isinstance(ev, ClarificationNeededEvent):
                    raise self._clarification_error(ev, session_id, last_text)
                if isinstance(ev, FinalAnswerEvent):
                    answer = ev.content
                elif isinstance(ev, MaxStepsReachedEvent):
                    stopped = True
                elif isinstance(ev, CompletedEvent) and ev.answer is not None:
                    # The workflow's final message, when no final answer said it.
                    answer = ev.answer
        if answer is not None:
            return answer
        if stopped:
            raise self._no_answer(session_id, "stopped after its step limit")
        raise self._no_answer(session_id, "ended")

    def _no_answer(self, session_id: str | None, how: str) -> ToolError:
        # The task is over: the next call starts a new one.
        if session_id:
            self._pending_tasks.pop(session_id, None)
        return ToolError(f"{self.name} {how} without an answer")

    def _clarification_error(
        self, ev: ClarificationNeededEvent, session_id: str | None, last_text: str
    ) -> ToolError:
        hint: str = ""
        if session_id and ev.task_id:
            self._keep_pending(session_id, ev.task_id)
            hint = "\nCall it again with the answer; it continues where it stopped."
        elif session_id:
            self._pending_tasks.pop(session_id, None)
        return ToolError(
            f"{self.name} needs more information: {ev.content or last_text}{hint}"
        )

    def _keep_pending(self, session_id: str, task_id: str) -> None:
        """Remember the task waiting in `session_id`, forgetting the oldest
        when too many sessions left a question unanswered."""
        self._pending_tasks.pop(session_id, None)
        self._pending_tasks[session_id] = task_id
        if len(self._pending_tasks) > _MAX_PENDING_TASKS:
            del self._pending_tasks[next(iter(self._pending_tasks))]


def _describe(agent_card: AgentCard) -> str:
    parts: list[str] = [agent_card.description]

    if agent_card.skills:
        parts += ["", "### Available Skills", ""]
        for skill in agent_card.skills:
            parts.append(f"**{skill.name}**")
            parts.append(skill.description)
            if skill.tags:
                parts.append(f"Tags: {', '.join(skill.tags)}")
            if skill.examples:
                parts.append("Examples:")
                parts += [f"  - {ex}" for ex in skill.examples]
            parts.append("")

    return "\n".join(parts)
