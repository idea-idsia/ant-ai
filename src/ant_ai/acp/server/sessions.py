from __future__ import annotations

import uuid
from collections import defaultdict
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

from ant_ai.tools.tool import MCPStdioServer, mcp_tools_from_url

if TYPE_CHECKING:
    from ant_ai.agent.agent import Agent
    from ant_ai.core.message import BaseMessage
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
    return {name: ", ".join(vals) for name, vals in values.items()}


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


async def with_mcp_tools(
    agent: Agent, mcp_servers: McpServers, cwd: str
) -> tuple[Agent, list[MCPStdioServer]]:
    """Return `agent` extended with the tools of the session's MCP servers.

    Also returns the stdio servers started for it, which the caller must close.
    """
    extra_tools: list[Tool] = []
    started: list[MCPStdioServer] = []
    try:
        for srv in mcp_servers or []:
            extra_tools.extend(await _server_tools(srv, cwd, started))
    except BaseException:
        await _close(started)
        raise
    if not extra_tools:
        return agent, started
    # Not model_copy: it skips validators, so the copy would keep
    # the base agent's registry and loop.
    session_agent: Agent = agent.model_validate(
        {**dict(agent), "tools": [*agent.tools, *extra_tools]}
    )
    # Tools added to the base agent with `add_tool` (e.g. by a
    # colony) are only in its registry, not in `tools`.
    known = {t.name for t in session_agent.registry.tools}
    for tool in agent.registry.tools:
        if tool.name not in known:
            session_agent.add_tool(tool)
    return session_agent, started


class ACPSessions:
    """The in-memory sessions of an ACP adapter: history, agent, cwd, permissions."""

    def __init__(self, agent: Agent) -> None:
        self.base_agent: Agent = agent
        self.histories: dict[str, list[BaseMessage]] = {}
        self.agents: dict[str, Agent] = {}
        self.cwds: dict[str, str] = {}
        self.updated: dict[str, str] = {}
        # A fork without MCP servers of its own shares its parent's processes.
        self.stdio: dict[str, list[MCPStdioServer]] = {}
        self.permissions: dict[str, dict[str, PermissionOptionKind]] = {}

    def agent(self, session_id: str) -> Agent:
        return self.agents.get(session_id, self.base_agent)

    def set_agent(self, session_id: str, agent: Agent) -> None:
        self.agents[session_id] = agent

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
        agent: Agent,
        history: list[BaseMessage],
        stdio: list[MCPStdioServer],
    ) -> str:
        session_id = str(uuid.uuid4())
        self.histories[session_id] = history
        self.cwds[session_id] = cwd
        self.agents[session_id] = agent
        self.stdio[session_id] = stdio
        self.touch(session_id)
        return session_id

    async def _release(self, servers: list[MCPStdioServer]) -> None:
        """Stop the stdio servers no session uses any more."""
        in_use = {id(s) for held in self.stdio.values() for s in held}
        await _close([s for s in servers if id(s) not in in_use])

    async def new(self, cwd: str, mcp_servers: McpServers) -> NewSessionResponse:
        logger.debug("acp: new_session cwd='{}'", cwd)
        agent, stdio = await with_mcp_tools(self.base_agent, mcp_servers, cwd)
        return NewSessionResponse(session_id=self._add(cwd, agent, [], stdio))

    async def reopen(self, session_id: str, cwd: str, mcp_servers: McpServers) -> None:
        """Take the cwd and MCP servers a `session/load` or `session/resume` sends."""
        self.require(session_id)
        if mcp_servers:
            agent, stdio = await with_mcp_tools(self.base_agent, mcp_servers, cwd)
            self.agents[session_id] = agent
            old: list[MCPStdioServer] = self.stdio.get(session_id, [])
            self.stdio[session_id] = stdio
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
        history: list[BaseMessage] = self.require(session_id)
        if mcp_servers:
            agent, stdio = await with_mcp_tools(self.base_agent, mcp_servers, cwd)
        else:
            agent, stdio = self.agent(session_id), list(self.stdio.get(session_id, []))
        new_id: str = self._add(cwd, agent, list(history), stdio)
        self.permissions[new_id] = dict(self.permissions.get(session_id, {}))
        return ForkSessionResponse(session_id=new_id)

    async def drop(self, session_id: str) -> None:
        await self._release(self.stdio.pop(session_id, []))
        self.histories.pop(session_id, None)
        self.agents.pop(session_id, None)
        self.cwds.pop(session_id, None)
        self.updated.pop(session_id, None)
        self.permissions.pop(session_id, None)

    async def delete(self, session_id: str) -> DeleteSessionResponse:
        # Sessions live only in memory, so deleting one is the same as closing it.
        await self.drop(session_id)
        return DeleteSessionResponse()
