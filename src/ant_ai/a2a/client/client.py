from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Generator
from contextlib import contextmanager
from uuid import uuid4

from a2a.client import Client
from a2a.client.errors import A2AClientTimeoutError
from a2a.helpers import new_text_message
from a2a.types import (
    AgentCard,
    CancelTaskRequest,
    Message,
    Role,
    SendMessageRequest,
    StreamResponse,
)
from a2a.types.a2a_pb2 import Task

from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.client.connection import A2AConnection, AgentClientError
from ant_ai.a2a.client.response import ResponseReader
from ant_ai.core.events import BaseEvent
from ant_ai.observer import obs


class A2AClient:
    """
    Client for interacting with an agent via the A2A protocol. Encapsulates connection management, message sending, and response handling.
    """

    def __init__(
        self, config: A2AConfig, *, agent_card: AgentCard | None = None
    ) -> None:
        """
        Args:
            config: Configuration for the A2A client, including endpoint, timeouts, and supported transports.
            agent_card: The remote agent's card, if already known; fetched on first use otherwise.
        """
        self.config: A2AConfig = config
        self._connection: A2AConnection = A2AConnection(config, agent_card)

    async def __aenter__(self) -> A2AClient:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._connection.aclose()

    async def get_agent_card(self) -> AgentCard:
        """Fetch the AgentCard from the remote.

        Returns:
            An AgentCard object representing the remote agent's information.
        """
        return await self._connection.get_agent_card()

    async def send_message(
        self,
        message: str,
        *,
        request_metadata: dict | None = None,
        context_id: str | None = None,
        task_id: str | None = None,
        reference_task_ids: list[str] | None = None,
    ) -> AsyncGenerator[BaseEvent]:
        """Sends a message to the agent and yields events as responses are received.

        Args:
            message: The message to send to the agent.
            request_metadata: Optional metadata to include with the request.
            context_id: Optional context ID for the message. If not provided, a new UUID will be
                generated, unless `task_id` is given: the agent then takes it from the task.
            task_id: Optional ID of a task waiting on input (`input-required`), to continue
                that task with this message instead of starting a new one.
            reference_task_ids: Optional list of task IDs that this message references, for better traceability in task management.

        Yields:
            An event representing a response from the agent, translated from the raw A2A response.
        """

        client: Client = await self._connection.open()
        request: SendMessageRequest = _send_request(
            message,
            context_id=context_id,
            task_id=task_id,
            reference_task_ids=reference_task_ids,
        )
        if self.config.trusted:
            request.metadata.update(obs.propagation_headers())
        if request_metadata:
            request.metadata.update(request_metadata)

        reader = ResponseReader()
        chunks: AsyncIterator[StreamResponse] = client.send_message(request)
        try:
            with _client_errors():
                async for chunk in chunks:
                    for ev in reader.read(chunk):
                        yield ev
        finally:
            # A caller that stops early closes the request now.
            if isinstance(chunks, AsyncGenerator):
                await chunks.aclose()

    async def cancel_task(self, task_id: str) -> Task:
        """Ask the agent to cancel a running task and return its final state.

        The counterpart to `A2AExecutor.cancel`. Shares `send_message`'s error
        contract: every transport failure becomes `AgentClientError`.

        Args:
            task_id: The id of the task to cancel, as the agent reported it.

        Returns:
            The `Task` in its final state, which the protocol guarantees is canceled.
        """
        client: Client = await self._connection.open()
        with _client_errors():
            return await client.cancel_task(CancelTaskRequest(id=task_id))


def _send_request(
    message: str,
    *,
    context_id: str | None,
    task_id: str | None,
    reference_task_ids: list[str] | None,
) -> SendMessageRequest:
    # A message continuing a task takes its context from the task.
    msg: Message = new_text_message(
        message,
        role=Role.ROLE_USER,
        task_id=task_id,
        context_id=context_id or (None if task_id else str(uuid4())),
    )
    msg.reference_task_ids.extend(reference_task_ids or ())
    return SendMessageRequest(message=msg)


@contextmanager
def _client_errors() -> Generator[None]:
    try:
        yield
    except AgentClientError:
        raise
    except A2AClientTimeoutError as e:
        raise AgentClientError(f"Agent request timed out: {e}") from e
    except Exception as e:
        raise AgentClientError(f"Agent client error: {e}") from e
