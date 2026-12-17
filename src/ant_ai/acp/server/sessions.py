from __future__ import annotations

import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from acp.exceptions import RequestError
from acp.schema import (
    AcpMcpServer,
    DeleteSessionResponse,
    ForkSessionResponse,
    HttpMcpServer,
    ListSessionsResponse,
    McpServerStdio,
    NewSessionResponse,
    PermissionOptionKind,
    SessionInfo,
    SseMcpServer,
)
from loguru import logger

from ant_ai.sandbox.sessions import SandboxSession
from ant_ai.tools.tool import MCPStdioServer, mcp_tools_from_url

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from ant_ai.agent.agent import Agent
    from ant_ai.core.message import BaseMessage
    from ant_ai.sandbox.sessions import SessionSandboxes
    from ant_ai.tools.tool import Tool

McpServer = HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio
McpServers = list[McpServer] | None


def unknown_session(session_id: str) -> RequestError:
    """The ACP error for a request naming a session that does not exist."""
    return RequestError(-32002, "Resource not found", {"sessionId": session_id})


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _headers(srv: HttpMcpServer | SseMcpServer) -> dict[str, str]:
    values: defaultdict[str, list[str]] = defaultdict(list)
    for h in srv.headers or []:
        values[h.name].append(h.value)
    # Cookie pairs are separated by "; " (RFC 6265), other fields by ", ".
    return {
        name: ("; " if name.lower() == "cookie" else ", ").join(vals)
        for name, vals in values.items()
    }


async def _server_tools(
    srv: McpServer, cwd: str, started: list[MCPStdioServer]
) -> list[Tool]:
    if isinstance(srv, SseMcpServer):
        return await mcp_tools_from_url(srv.url, headers=_headers(srv), transport="sse")
    if isinstance(srv, HttpMcpServer):
        return await mcp_tools_from_url(srv.url, headers=_headers(srv))
    if isinstance(srv, McpServerStdio):
        env: dict[str, str] = {e.name: e.value for e in srv.env or []}
        server = MCPStdioServer(srv.command, srv.args, env=env, cwd=cwd)
        started.append(server)
        return await server.open()
    # MCP over ACP is not advertised in `mcp_capabilities`.
    logger.warning(
        "acp: MCP server '{}' ({}) is not supported; its tools are skipped",
        srv.name,
        type(srv).__name__,
    )
    return []


async def _close(servers: list[MCPStdioServer]) -> None:
    for server in servers:
        await server.close()


async def load_mcp_tools(
    mcp_servers: list[McpServer], cwd: str
) -> tuple[list[Tool], list[MCPStdioServer]]:
    """The tools of a session's MCP servers, and the stdio servers started for them.

    The caller must close the stdio servers.
    """
    tools: list[Tool] = []
    started: list[MCPStdioServer] = []
    try:
        for srv in mcp_servers:
            tools.extend(await _server_tools(srv, cwd, started))
    except BaseException:
        await _close(started)
        raise
    return tools, started


def with_tools(agent: Agent, tools: list[Tool]) -> Agent:
    """Return `agent` extended with `tools`."""
    if not tools:
        return agent
    extended: Agent = agent._with_tools(lambda tool: tool)
    for tool in tools:
        extended.add_tool(tool)
    return extended


class ACPSessions:
    """The in-memory sessions of an ACP adapter: history, agent, cwd, permissions."""

    def __init__(self, agent: Agent, sandboxes: SessionSandboxes | None = None) -> None:
        self.base_agent: Agent = agent
        self.sandboxes: SessionSandboxes | None = sandboxes
        self.histories: dict[str, list[BaseMessage]] = {}
        # The agent a session runs: its own agent extended with its MCP tools.
        self.agents: dict[str, Agent] = {}
        # Agents a session was given with `set_agent`, without MCP tools.
        self.own_agents: dict[str, Agent] = {}
        self.mcp_tools: dict[str, list[Tool]] = {}
        # A fork without MCP servers of its own shares its parent's processes.
        self.stdio: dict[str, list[MCPStdioServer]] = {}
        self.cwds: dict[str, str] = {}
        self.updated: dict[str, str] = {}
        self.permissions: dict[str, dict[str, PermissionOptionKind]] = {}

    def agent(self, session_id: str) -> Agent:
        return self.agents.get(session_id, self.base_agent)

    @asynccontextmanager
    async def running_agent(self, session_id: str) -> AsyncGenerator[Agent]:
        """The agent of a session for one turn, its tools in the session's sandbox."""
        if self.sandboxes is None:
            yield self.agent(session_id)
            return
        session = SandboxSession(id=session_id, cwd=self.cwds.get(session_id))
        own: Agent = self.own_agents.get(session_id, self.base_agent)
        async with self.sandboxes.use(session, own) as placed:
            # The editor's MCP servers stay on the host, where they were started.
            yield with_tools(placed, self.mcp_tools.get(session_id, []))

    def set_agent(self, session_id: str, agent: Agent) -> None:
        self.own_agents[session_id] = agent
        self._build_agent(session_id)

    def _build_agent(self, session_id: str) -> None:
        own: Agent = self.own_agents.get(session_id, self.base_agent)
        self.agents[session_id] = with_tools(own, self.mcp_tools.get(session_id, []))

    def require(self, session_id: str) -> list[BaseMessage]:
        """The session's history; raises the ACP error if there is no such session."""
        if session_id not in self.histories:
            raise unknown_session(session_id)
        return self.histories[session_id]

    def touch(self, session_id: str) -> None:
        self.updated[session_id] = _now()

    def _add(
        self,
        cwd: str,
        history: list[BaseMessage],
        tools: list[Tool],
        stdio: list[MCPStdioServer],
        own_agent: Agent | None = None,
    ) -> str:
        session_id = str(uuid.uuid4())
        if own_agent is not None:
            self.own_agents[session_id] = own_agent
        self.histories[session_id] = history
        self.cwds[session_id] = cwd
        self.mcp_tools[session_id] = tools
        self.stdio[session_id] = stdio
        self._build_agent(session_id)
        self.touch(session_id)
        return session_id

    async def _release(self, servers: list[MCPStdioServer]) -> None:
        """Stop the stdio servers no session uses any more."""
        in_use = {id(s) for held in self.stdio.values() for s in held}
        await _close([s for s in servers if id(s) not in in_use])

    async def new(self, cwd: str, mcp_servers: McpServers) -> NewSessionResponse:
        logger.debug("acp: new_session cwd='{}'", cwd)
        tools, stdio = await load_mcp_tools(mcp_servers or [], cwd)
        return NewSessionResponse(session_id=self._add(cwd, [], tools, stdio))

    async def reopen(self, session_id: str, cwd: str, mcp_servers: McpServers) -> None:
        """Take the cwd and MCP servers a `session/load` or `session/resume` sends.

        A list of servers, even an empty one, replaces the session's servers;
        `None` keeps them.
        """
        self.require(session_id)
        if mcp_servers is not None:
            tools, stdio = await load_mcp_tools(mcp_servers, cwd)
            if session_id not in self.histories:
                # Closed while its servers were loading.
                await _close(stdio)
                raise unknown_session(session_id)
            old: list[MCPStdioServer] = self.stdio.get(session_id, [])
            self.mcp_tools[session_id] = tools
            self.stdio[session_id] = stdio
            self._build_agent(session_id)
            await self._release(old)
        self.cwds[session_id] = cwd

    def list_all(
        self, cwd: str | None = None, cursor: str | None = None
    ) -> ListSessionsResponse:
        # Every session fits in one page, so no cursor was ever handed out.
        if cursor is not None:
            raise RequestError.invalid_params({"cursor": cursor})
        sessions: list[SessionInfo] = [
            SessionInfo(
                session_id=sid,
                cwd=self.cwds.get(sid, ""),
                updated_at=self.updated.get(sid),
            )
            for sid in self.histories
            if cwd is None or self.cwds.get(sid) == cwd
        ]
        return ListSessionsResponse(sessions=sessions)

    async def fork(
        self, session_id: str, cwd: str, mcp_servers: McpServers
    ) -> ForkSessionResponse:
        """Copy a session; `None` for `mcp_servers` keeps the parent's servers."""
        self.require(session_id)
        if mcp_servers is None:
            tools = self.mcp_tools.get(session_id, [])
            stdio = list(self.stdio.get(session_id, []))
        else:
            tools, stdio = await load_mcp_tools(mcp_servers, cwd)
            if session_id not in self.histories:
                await _close(stdio)
                raise unknown_session(session_id)
        new_id: str = self._add(
            cwd,
            list(self.histories[session_id]),
            tools,
            stdio,
            own_agent=self.own_agents.get(session_id),
        )
        self.permissions[new_id] = dict(self.permissions.get(session_id, {}))
        return ForkSessionResponse(session_id=new_id)

    async def drop(self, session_id: str) -> None:
        await self._release(self.stdio.pop(session_id, []))
        self.histories.pop(session_id, None)
        self.agents.pop(session_id, None)
        self.own_agents.pop(session_id, None)
        self.mcp_tools.pop(session_id, None)
        self.cwds.pop(session_id, None)
        self.updated.pop(session_id, None)
        self.permissions.pop(session_id, None)
        if self.sandboxes is not None:
            await self.sandboxes.close(session_id)

    async def delete(self, session_id: str) -> DeleteSessionResponse:
        # Sessions live only in memory, so deleting one is the same as closing it.
        await self.drop(session_id)
        return DeleteSessionResponse()
