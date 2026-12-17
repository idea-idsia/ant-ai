"""A pool of sandboxes that only record what is done with them."""

from __future__ import annotations

import asyncio
from typing import Any, cast

from ant_ai.agent.base import BaseAgent
from ant_ai.sandbox.sandbox import Sandbox
from ant_ai.sandbox.sessions import SandboxSession, SessionSandboxes


class FakeSandbox:
    """Records what is done with it."""

    def __init__(self, session: SandboxSession) -> None:
        self.session = session
        self.opened = self.closed = 0
        self.working = True
        self.gate = asyncio.Event()
        self.gate.set()
        self.placed: list[tuple[BaseAgent, list[str]]] = []

    async def __aenter__(self) -> FakeSandbox:
        await self.gate.wait()
        self.opened += 1
        return self

    async def __aexit__(self, *_: object) -> None:
        self.closed += 1

    async def alive(self) -> bool:
        return self.working

    def agent(self, agent: BaseAgent, *, host_tools: Any) -> BaseAgent:
        self.placed.append((agent, list(host_tools)))
        return agent.model_copy()


class FakeSandboxes(SessionSandboxes):
    def __init__(self, **options: Any) -> None:
        self.made: list[FakeSandbox] = []
        self.gated: bool = False
        super().__init__(self._fake, **options)

    def _fake(self, session: SandboxSession) -> Sandbox:
        fake = FakeSandbox(session)
        if self.gated:
            fake.gate.clear()
        self.made.append(fake)
        return cast("Sandbox", fake)

    @property
    def open(self) -> list[str]:
        return [f.session.id for f in self.made if f.opened and not f.closed]
