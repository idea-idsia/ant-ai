from __future__ import annotations

import asyncio

from a2a.client import A2ACardResolver, Client, ClientConfig, create_client
from a2a.client.auth import AuthInterceptor, CredentialService
from a2a.client.errors import A2AClientError
from a2a.types import AgentCard
from a2a.utils.errors import A2AError
from httpx import AsyncClient, HTTPStatusError

from ant_ai.a2a.client.config import A2AConfig


class AgentClientError(RuntimeError):
    """A request to a remote agent failed."""

    @property
    def rejected_by_agent(self) -> bool:
        """Whether the remote agent refused the request, so retrying it cannot work:
        an A2A error, a JSON-RPC error with a code the SDK does not map, or an HTTP
        4xx other than 408 and 429. Network failures, timeouts, 5xx and responses
        the SDK cannot parse are transient."""
        cause: BaseException | None = self.__cause__
        if not isinstance(cause, A2AClientError):
            return isinstance(cause, A2AError)
        status_error = cause.__cause__
        if isinstance(status_error, HTTPStatusError):
            status: int = status_error.response.status_code
            return 400 <= status < 500 and status not in (408, 429)
        # The SDK's fallback for an unmapped JSON-RPC error code.
        return cause.__cause__ is None and str(cause).startswith("JSON-RPC Error ")


class AgentTaskFailedError(AgentClientError):
    """The remote agent ended the task failed or rejected."""

    @property
    def rejected_by_agent(self) -> bool:
        return True


class A2AConnection:
    """Lazily opened connection to a remote agent: its card, HTTP client and SDK client."""

    def __init__(self, config: A2AConfig, agent_card: AgentCard | None = None) -> None:
        """
        Args:
            config: How to reach the remote agent.
            agent_card: The remote agent's card, if already known; fetched on first use otherwise.
        """
        self.config: A2AConfig = config
        self.agent_card: AgentCard | None = agent_card
        self._httpx: AsyncClient | None = None
        self._client: Client | None = None
        self._lock: asyncio.Lock = asyncio.Lock()

    async def open(self) -> Client:
        """Return the SDK client, connecting on first use."""
        if self._client is not None:
            return self._client

        async with self._lock:
            if self._client is not None:
                return self._client

            httpx_client = AsyncClient(timeout=self.config.timeout)
            try:
                client: Client = await self._build_client(httpx_client)
            except Exception:
                await httpx_client.aclose()
                raise

            self._httpx = httpx_client
            self._client = client
            return client

    async def get_agent_card(self) -> AgentCard:
        """The remote agent's card, fetched on first use."""
        await self.open()
        if self.agent_card is None:
            raise AgentClientError("Agent card not resolved after connecting")
        return self.agent_card

    async def aclose(self) -> None:
        httpx_client: AsyncClient | None = self._httpx
        self._httpx = None
        self._client = None
        if httpx_client is not None:
            await httpx_client.aclose()

    async def _build_client(self, httpx_client: AsyncClient) -> Client:
        if self.agent_card is None:
            self.agent_card = await self._resolve_card(httpx_client)

        cfg = ClientConfig(
            httpx_client=httpx_client,
            supported_protocol_bindings=list(self.config.supported_protocol_bindings),
            streaming=self.config.streaming,
        )
        credentials: CredentialService | None = self.config.credentials
        return await create_client(
            self.agent_card,
            client_config=cfg,
            interceptors=[AuthInterceptor(credentials)] if credentials else None,
        )

    async def _resolve_card(self, httpx_client: AsyncClient) -> AgentCard:
        resolver = A2ACardResolver(
            httpx_client=httpx_client,
            base_url=self.config.endpoint,
            agent_card_path=self.config.agent_card_path,
        )
        try:
            return await resolver.get_agent_card()
        except Exception as e:
            raise AgentClientError(f"Failed to resolve AgentCard: {e}") from e
