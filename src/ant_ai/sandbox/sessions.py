"""Gives each session of a server a sandbox of its own."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from loguru import logger

from ant_ai.core._sync import finish
from ant_ai.sandbox.protocol import SandboxError
from ant_ai.sandbox.sandbox import Sandbox

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterable

    from ant_ai.agent.base import BaseAgent
    from ant_ai.tools.tool import Tool


@dataclass(frozen=True)
class SandboxSession:
    """The session that a sandbox is for."""

    id: str
    """Never shared by two callers, and safe as the name of a directory."""
    user_id: str | None = None
    """The authenticated caller, if the server authenticates."""
    cwd: str | None = None
    """The folder open in the editor, over ACP."""


type MakeSandbox = Callable[[SandboxSession], Sandbox]


@dataclass(eq=False)
class _Entry:
    session: SandboxSession
    sandbox: Sandbox | None = None
    turns: int = 0
    last_used: float = 0
    expiry: asyncio.TimerHandle | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # The last agent placed, with the tools it had, and its copy.
    placed: tuple[BaseAgent, list[Tool], BaseAgent] | None = None

    async def close(self) -> None:
        sandbox, self.sandbox, self.placed = self.sandbox, None, None
        if sandbox is None:
            return
        try:
            await sandbox.__aexit__(None, None, None)
        except Exception as exc:
            logger.warning(
                "sandbox: could not close that of session {}: {}", self.session.id, exc
            )


class SessionSandboxes:
    """Opens a sandbox for each session of a server, and closes it when unused.

    A session gets its sandbox at its first message. One that was closed or
    stopped working is replaced at the next message by a new one, without its
    files: mount a directory named after `SandboxSession.id` to keep them.

    The servers close the sandboxes when they stop. An app that you build from
    their routes does so with `Starlette(routes=..., lifespan=sandboxes.lifespan)`.

    Args:
        make: Creates the sandbox of a session, not opened.
        host_tools: See `Sandbox.agent`.
        idle_timeout: Seconds after its last turn when a sandbox is closed.
        max_open: The most sandboxes open at once. Beyond it, a new session closes
            the one unused for longest, or fails if all are running a turn.
    """

    def __init__(
        self,
        make: MakeSandbox,
        *,
        host_tools: Iterable[str] = (),
        idle_timeout: float = 30 * 60,
        max_open: int = 20,
    ) -> None:
        if max_open < 1:
            raise ValueError("`max_open` must be at least 1")
        self._make: MakeSandbox = make
        self._host_tools: tuple[str, ...] = tuple(host_tools)
        self._idle_timeout: float = idle_timeout
        self._max_open: int = max_open
        self._entries: dict[str, _Entry] = {}
        self._closing: set[asyncio.Task[None]] = set()
        self._closed: bool = False

    @asynccontextmanager
    async def use[AgentT: BaseAgent](
        self,
        session: SandboxSession,
        agent: AgentT,
        *,
        host_tools: Iterable[str] = (),
    ) -> AsyncGenerator[AgentT]:
        """Yield a copy of `agent` whose tools run in the sandbox of `session`.

        Args:
            session: Its sandbox stays open at least until the turn ends.
            agent: The agent, not placed in a sandbox.
            host_tools: More tools to keep on the host, if `agent` has them.

        Raises:
            SandboxError: The sandbox did not start, or too many are in use.
        """
        self._require_running()
        entry = self._entries.get(session.id)
        evicted = self._make_room() if entry is None else None
        if entry is None:
            entry = self._entries[session.id] = _Entry(session)
        entry.turns += 1
        if entry.expiry is not None:
            entry.expiry.cancel()
        try:
            async with entry.lock:
                if evicted is not None:
                    await finish(evicted.close())
                sandbox = await self._open(entry, session)
                placed = self._place(entry, sandbox, agent, host_tools)
            # A copy, so of the same class.
            yield cast("AgentT", placed)
        finally:
            entry.turns -= 1
            if entry.turns == 0:
                await self._release(entry)

    async def close(self, session_id: str) -> None:
        """Close the sandbox of an ended session, once no turn uses it."""
        entry = self._entries.pop(session_id, None)
        if entry is None:
            return
        if entry.expiry is not None:
            entry.expiry.cancel()
        if entry.turns == 0:
            await finish(entry.close())

    async def aclose(self) -> None:
        """Close every sandbox, also those in use."""
        self._closed = True
        entries = list(self._entries.values())
        self._entries.clear()
        for entry in entries:
            if entry.expiry is not None:
                entry.expiry.cancel()
        await finish(
            asyncio.gather(*(_close_opened(entry) for entry in entries), *self._closing)
        )

    @asynccontextmanager
    async def lifespan(self, _app: object = None) -> AsyncGenerator[None]:
        """Close every sandbox when an ASGI app stops."""
        self._closed = False
        try:
            yield
        finally:
            await self.aclose()

    def _make_room(self) -> _Entry | None:
        """Take out the entry to close before another can be opened, if any."""
        if len(self._entries) < self._max_open:
            return None
        idle = [entry for entry in self._entries.values() if entry.turns == 0]
        if not idle:
            raise SandboxError(
                f"All {self._max_open} sandboxes are in use: try again later, or "
                "raise `max_open`"
            )
        oldest = min(idle, key=lambda entry: entry.last_used)
        logger.info("sandbox: closing that of idle session {}", oldest.session.id)
        self._forget(oldest)
        return oldest

    def _require_running(self) -> None:
        if self._closed:
            raise SandboxError("The server is stopping")

    async def _open(self, entry: _Entry, session: SandboxSession) -> Sandbox:
        # It may have stopped while this turn waited for another one's.
        self._require_running()
        if entry.sandbox is not None:
            if not await entry.sandbox.alive():
                logger.warning(
                    "sandbox: that of session {} stopped; its files and the state "
                    "of its tools are lost",
                    session.id,
                )
                await finish(entry.close())
            elif entry.session != session and entry.turns == 1:
                logger.info(
                    "sandbox: replacing that of session {}, whose folder changed",
                    session.id,
                )
                await finish(entry.close())
        if entry.sandbox is None:
            sandbox = self._make(session)
            await sandbox.__aenter__()
            entry.session, entry.sandbox = session, sandbox
        return entry.sandbox

    def _place(
        self,
        entry: _Entry,
        sandbox: Sandbox,
        agent: BaseAgent,
        host_tools: Iterable[str],
    ) -> BaseAgent:
        tools = agent.registry.tools
        if entry.placed is not None:
            placed_agent, placed_tools, placed = entry.placed
            if placed_agent is agent and list(map(id, placed_tools)) == list(
                map(id, tools)
            ):
                return placed
        names = {tool.name for tool in tools}
        placed = sandbox.agent(
            agent,
            host_tools=[*self._host_tools, *(n for n in host_tools if n in names)],
        )
        entry.placed = (agent, tools, placed)
        return placed

    async def _release(self, entry: _Entry) -> None:
        if self._entries.get(entry.session.id) is not entry:
            # The session or the server ended during the turn.
            await finish(entry.close())
        elif entry.sandbox is None:
            self._forget(entry)
        else:
            loop = asyncio.get_running_loop()
            entry.last_used = loop.time()
            entry.expiry = loop.call_later(self._idle_timeout, self._expire, entry)

    def _expire(self, entry: _Entry) -> None:
        logger.info("sandbox: closing that of idle session {}", entry.session.id)
        self._forget(entry)
        closing = asyncio.create_task(entry.close())
        self._closing.add(closing)
        closing.add_done_callback(self._closing.discard)

    def _forget(self, entry: _Entry) -> None:
        if entry.expiry is not None:
            entry.expiry.cancel()
        del self._entries[entry.session.id]


async def _close_opened(entry: _Entry) -> None:
    # Not while it opens, or it would be left open.
    async with entry.lock:
        await entry.close()


def session_sandboxes(
    sandbox: SessionSandboxes | MakeSandbox | None,
) -> SessionSandboxes | None:
    """The `sandbox` option of a server, as the sandboxes it uses."""
    if sandbox is None or isinstance(sandbox, SessionSandboxes):
        return sandbox
    return SessionSandboxes(sandbox)
