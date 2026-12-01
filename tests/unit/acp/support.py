"""Fakes for the two sides an ACPAdapter talks to: the workflow and the editor."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import MagicMock

from acp.schema import (
    AgentMessageChunk,
    ReadTextFileResponse,
    RequestPermissionResponse,
    TextContentBlock,
)

from ant_ai.acp.server import ACPAdapter
from ant_ai.core.events import BaseEvent, FinalAnswerEvent
from ant_ai.core.types import State

Turn = list[BaseEvent] | Callable[..., AsyncIterator[BaseEvent]]


class FakeWorkflow:
    """Plays one scripted turn per prompt and records what each turn was given."""

    def __init__(self, *turns: Turn) -> None:
        self.turns: list[Turn] = list(turns)
        self.seen: list[list] = []
        self.agents: list[Any] = []

    def create_state(self, messages: list) -> State:
        self.seen.append(list(messages))
        return State(messages=list(messages))

    def stream(self, *, agent, ctx, state) -> AsyncIterator[BaseEvent]:
        self.agents.append(agent)
        turn = self.turns.pop(0) if self.turns else [FinalAnswerEvent(content="ok")]
        if callable(turn):
            return turn(agent=agent, ctx=ctx, state=state)

        async def play() -> AsyncIterator[BaseEvent]:
            for event in turn:
                yield event

        return play()


class FakeClient:
    """The editor side of an ACP connection: records every session update."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.permission_outcomes: list = []
        self.permission_requests: list[dict] = []
        self.files: dict[str, str] = {}
        self.read_paths: list[str] = []

    async def session_update(self, session_id: str, update: Any, **_: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(self, **kwargs: Any) -> RequestPermissionResponse:
        self.permission_requests.append(kwargs)
        return RequestPermissionResponse(outcome=self.permission_outcomes.pop(0))

    async def read_text_file(self, path: str, **_: Any) -> ReadTextFileResponse:
        self.read_paths.append(path)
        return ReadTextFileResponse(content=self.files[path])

    def of_type(self, kind: type) -> list:
        return [u for _, u in self.updates if isinstance(u, kind)]

    @property
    def messages(self) -> list[str]:
        return [u.content.text for u in self.of_type(AgentMessageChunk)]


def base_agent() -> MagicMock:
    agent = MagicMock()
    agent.name = "TestAgent"
    agent.tools = []
    return agent


async def prompt(adapter: ACPAdapter, session_id: str, *blocks: Any | str):
    """Send one prompt; plain strings become text blocks."""
    return await adapter.prompt(
        prompt=[
            TextContentBlock(type="text", text=b) if isinstance(b, str) else b
            for b in blocks
        ],
        session_id=session_id,
    )


async def new_session(adapter: ACPAdapter, cwd: str = "/tmp", **kwargs: Any) -> str:
    return (await adapter.new_session(cwd=cwd, **kwargs)).session_id
