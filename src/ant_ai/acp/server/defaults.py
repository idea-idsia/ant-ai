from __future__ import annotations

from typing import Any

from acp.exceptions import RequestError
from acp.interfaces import Agent as ACPAgent
from acp.meta import AGENT_METHODS
from acp.schema import (
    AgentCapabilities,
    ArchiveSessionResponse,
    AuthenticateResponse,
    AuthStatusResponse,
    DisableProviderResponse,
    Implementation,
    InitializeResponse,
    ListProvidersResponse,
    LogoutResponse,
    McpCapabilities,
    QuotaStatusResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionDeleteCapabilities,
    SessionForkCapabilities,
    SessionListCapabilities,
    SessionOptionsResponse,
    SessionResumeCapabilities,
    SessionStatusResponse,
    SetProviderResponse,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    SetSessionTitleResponse,
    UnarchiveSessionResponse,
)


def initialize_response(protocol_version: int, agent_name: str) -> InitializeResponse:
    """The reply to ``initialize``: the adapter's identity and capabilities."""
    return InitializeResponse(
        protocol_version=protocol_version,
        agent_info=Implementation(name=agent_name, version="1.0.0"),
        agent_capabilities=AgentCapabilities(
            load_session=True,
            session_capabilities=SessionCapabilities(
                list=SessionListCapabilities(),
                delete=SessionDeleteCapabilities(),
                fork=SessionForkCapabilities(),
                resume=SessionResumeCapabilities(),
                close=SessionCloseCapabilities(),
            ),
            mcp_capabilities=McpCapabilities(http=True, sse=True),
        ),
    )


class ACPAgentDefaults(ACPAgent):
    """The ACP agent methods that get a fixed reply, whatever the agent."""

    async def authenticate(
        self, method_id: str, **kwargs: Any
    ) -> AuthenticateResponse | None:
        return None

    async def logout(self, **kwargs: Any) -> LogoutResponse:
        return LogoutResponse()

    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> SetSessionModeResponse | None:
        return None

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse | None:
        return None

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return {}

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        pass

    # The adapter advertises none of the capabilities below (auth status,
    # quota, providers, session archive/status/options/title, MCP over ACP). Requests are refused so a
    # client never mistakes a missing feature for an empty success; notifications
    # need no reply and are dropped.

    async def list_providers(self, **kwargs: Any) -> ListProvidersResponse:
        raise RequestError.method_not_found(AGENT_METHODS["providers_list"])

    async def set_provider(
        self,
        provider_id: str,
        api_type: str,
        base_url: str,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> SetProviderResponse:
        raise RequestError.method_not_found(AGENT_METHODS["providers_set"])

    async def disable_provider(
        self, provider_id: str, **kwargs: Any
    ) -> DisableProviderResponse:
        raise RequestError.method_not_found(AGENT_METHODS["providers_disable"])

    async def auth_status(self, **kwargs: Any) -> AuthStatusResponse:
        raise RequestError.method_not_found(AGENT_METHODS["auth_status"])

    async def quota_status(self, **kwargs: Any) -> QuotaStatusResponse:
        raise RequestError.method_not_found(AGENT_METHODS["quota_status"])

    async def archive_session(
        self, session_id: str, **kwargs: Any
    ) -> ArchiveSessionResponse:
        raise RequestError.method_not_found(AGENT_METHODS["session_archive"])

    async def unarchive_session(
        self, session_id: str, **kwargs: Any
    ) -> UnarchiveSessionResponse:
        raise RequestError.method_not_found(AGENT_METHODS["session_unarchive"])

    async def session_status(
        self, session_id: str, **kwargs: Any
    ) -> SessionStatusResponse:
        raise RequestError.method_not_found(AGENT_METHODS["session_status"])

    async def session_options(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> SessionOptionsResponse:
        raise RequestError.method_not_found(AGENT_METHODS["session_options"])

    async def set_session_title(
        self, session_id: str, title: str, **kwargs: Any
    ) -> SetSessionTitleResponse:
        raise RequestError.method_not_found(AGENT_METHODS["session_set_title"])

    async def notify_mcp(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        pass
