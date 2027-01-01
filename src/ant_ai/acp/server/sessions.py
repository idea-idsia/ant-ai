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

# Not its MCP names: importing one imports `mcp`, which most sessions do not need.
import ant_ai.tools

if TYPE_CHECKING:
    from ant_ai.agent.base import BaseAgent
    from ant_ai.core.message import BaseMessage
    from ant_ai.core.types import ContextUsage
    from ant_ai.tools import MCPStdioServer, Tool

McpServer = HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio
McpServers = list[McpServer] | None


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
        return await ant_ai.tools.mcp_tools_from_url(
            srv.url, headers=_headers(srv), transport="sse"
        )
    if isinstance(srv, HttpMcpServer):
        return await ant_ai.tools.mcp_tools_from_url(srv.url, headers=_headers(srv))
    if isinstance(srv, McpServerStdio):
        env: dict[str, str] = {e.name: e.value for e in srv.env or []}
        server = ant_ai.tools.MCPStdioServer(srv.command, srv.args, env=env, cwd=cwd)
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


def with_tools(agent: BaseAgent, tools: list[Tool]) -> BaseAgent:
    """Return `agent` extended with `tools`."""
    if not tools:
        return agent
    # Not model_copy: it skips validators, so the copy would keep
    # the base agent's registry and loop.
    extended: BaseAgent = agent.model_validate(
        {**dict(agent), "tools": [*agent.tools, *tools]}
    )
    # Tools added to the base agent with `add_tool` (e.g. by a
    # colony) are only in its registry, not in `tools`.
    known = {t.name for t in extended.registry.tools}
    for tool in agent.registry.tools:
        if tool.name not in known:
            extended.add_tool(tool)
    return extended


class ACPSessions:
    """The in-memory sessions of an ACP adapter: history, agent, cwd, permissions."""

    def __init__(self, agent: BaseAgent) -> None:
        self.base_agent: BaseAgent = agent
        self.histories: dict[str, list[BaseMessage]] = {}
        # A session's conversation as last compressed, and how many messages of
        # its history that stands for.
        self.compressed: dict[str, tuple[list[BaseMessage], int]] = {}
        # The tokens the model reported for a session's `context`.
        self.usages: dict[str, ContextUsage] = {}
        # How many times a command changed a session's history.
        self.edits: dict[str, int] = {}
        # The agent a session runs: its own agent extended with its MCP tools.
        self.agents: dict[str, BaseAgent] = {}
        # Agents a session was given with `set_agent`, without MCP tools.
        self.own_agents: dict[str, BaseAgent] = {}
        self.mcp_tools: dict[str, list[Tool]] = {}
        # A fork without MCP servers of its own shares its parent's processes.
        self.stdio: dict[str, list[MCPStdioServer]] = {}
        self.cwds: dict[str, str] = {}
        self.updated: dict[str, str] = {}
        self.permissions: dict[str, dict[str, PermissionOptionKind]] = {}

    def agent(self, session_id: str) -> BaseAgent:
        return self.agents.get(session_id, self.base_agent)

    def set_agent(self, session_id: str, agent: BaseAgent) -> None:
        self.own_agents[session_id] = agent
        self._build_agent(session_id)

    def _build_agent(self, session_id: str) -> None:
        own: BaseAgent = self.own_agents.get(session_id, self.base_agent)
        self.agents[session_id] = with_tools(own, self.mcp_tools.get(session_id, []))

    def require(self, session_id: str) -> list[BaseMessage]:
        """The session's history; raises the ACP error if there is no such session."""
        if session_id not in self.histories:
            raise RequestError.session_not_found(session_id)
        return self.histories[session_id]

    def context(self, session_id: str) -> list[BaseMessage]:
        """What the model gets of the session's history."""
        compressed, count = self.compressed.get(session_id, ([], 0))
        return [*compressed, *self.histories.get(session_id, [])[count:]]

    def history_edited(self, session_id: str) -> None:
        """Give the model the whole history again, since a command changed it."""
        if session_id in self.histories:
            self.edits[session_id] = self.edits.get(session_id, 0) + 1
        self.compressed.pop(session_id, None)
        self.usages.pop(session_id, None)

    def touch(self, session_id: str) -> None:
        self.updated[session_id] = _now()

    def _add(
        self,
        cwd: str,
        history: list[BaseMessage],
        tools: list[Tool],
        stdio: list[MCPStdioServer],
        own_agent: BaseAgent | None = None,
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
                raise RequestError.session_not_found(session_id)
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
                raise RequestError.session_not_found(session_id)
        new_id: str = self._add(
            cwd,
            list(self.histories[session_id]),
            tools,
            stdio,
            own_agent=self.own_agents.get(session_id),
        )
        if session_id in self.compressed:
            self.compressed[new_id] = self.compressed[session_id]
        if session_id in self.usages:
            self.usages[new_id] = self.usages[session_id]
        self.permissions[new_id] = dict(self.permissions.get(session_id, {}))
        return ForkSessionResponse(session_id=new_id)

    async def drop(self, session_id: str) -> None:
        await self._release(self.stdio.pop(session_id, []))
        self.histories.pop(session_id, None)
        self.compressed.pop(session_id, None)
        self.usages.pop(session_id, None)
        self.edits.pop(session_id, None)
        self.agents.pop(session_id, None)
        self.own_agents.pop(session_id, None)
        self.mcp_tools.pop(session_id, None)
        self.cwds.pop(session_id, None)
        self.updated.pop(session_id, None)
        self.permissions.pop(session_id, None)

    async def delete(self, session_id: str) -> DeleteSessionResponse:
        # Sessions live only in memory, so deleting one is the same as closing it.
        await self.drop(session_id)
        return DeleteSessionResponse()
