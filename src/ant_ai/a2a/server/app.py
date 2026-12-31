from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Annotated

from a2a.server.context import ServerCallContext
from a2a.server.events import Event, QueueManager
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    create_agent_card_routes,
    create_jsonrpc_routes,
    create_rest_routes,
)
from a2a.server.tasks import (
    InMemoryTaskStore,
    PushNotificationConfigStore,
    PushNotificationSender,
    TaskStore,
)
from a2a.types import AgentCard, Message, SendMessageRequest, Task
from fastapi import FastAPI
from loguru import logger
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)
from starlette.applications import Starlette
from starlette.authentication import AuthenticationBackend
from starlette.routing import BaseRoute, Match, Mount
from starlette.types import Scope

from ant_ai.a2a.protocol import AGENT_ONLY_KEYS, with_extension
from ant_ai.a2a.server.auth import auth_middleware
from ant_ai.a2a.server.context_builder import HistoryRequestContextBuilder
from ant_ai.a2a.server.executor import A2AExecutor
from ant_ai.agent.base import BaseAgent
from ant_ai.core.serving import run_uvicorn
from ant_ai.core.types import InvocationContext
from ant_ai.workflow.workflow import Workflow, workflow_or_default


class A2AServer(BaseModel):
    """Class to instantiate a fully usable A2A server via uvicorn, either as a FastAPI or Starlete app."""

    agent: BaseAgent
    workflow: Annotated[Workflow, BeforeValidator(workflow_or_default)] = Field(
        default_factory=Workflow.of_agent,
        description="What runs for each request. By default the agent, once; `Workflow.of_agent(max_steps=...)` sets its step limit.",
    )
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=9000)
    agent_card: AgentCard
    task_store: TaskStore = Field(default_factory=InMemoryTaskStore)
    queue_manager: QueueManager | None = Field(default=None)
    push_config_store: PushNotificationConfigStore | None = Field(default=None)
    push_sender: PushNotificationSender | None = Field(default=None)
    stream_artifacts: bool = Field(
        default=True,
        description=(
            "Forward live token deltas to whatever peer is talking to this "
            "server: the text of a reply as A2A TaskArtifactUpdateEvent chunks, "
            "reasoning and tool-call arguments as status updates. The agent's own "
            "stream() always emits ContentDeltaEvents internally regardless "
            "of this flag -- this only decides whether they also go out "
            "over the wire."
        ),
    )

    context_class: type[InvocationContext] = Field(
        default=InvocationContext,
        description=(
            "The InvocationContext (sub)class built for each request from the A2A message metadata. Subclass InvocationContext to carry your own fields through the run; they are filled from metadata by name."
        ),
    )

    auth: AuthenticationBackend | None = Field(
        default=None,
        description=(
            "Starlette authentication backend for incoming calls. When set, calls it does not authenticate get 401 and the task store keeps each caller's tasks apart; `InvocationContext.user_id` still comes from the request metadata, which authenticated callers are trusted to set. The agent card stays public and must declare the security schemes clients authenticate with."
        ),
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _create_request_handler(self) -> A2AServer:
        if self.auth is not None and not self.agent_card.security_requirements:
            raise ValueError(
                "`auth` is set but the agent card declares no `security_requirements`, so clients cannot know how to authenticate."
            )
        if self.auth is not None:
            undeclared: set[str] = {
                name
                for req in self.agent_card.security_requirements
                for name in req.schemes
            } - set(self.agent_card.security_schemes)
            if undeclared:
                raise ValueError(
                    f"The agent card's `security_requirements` name schemes missing from `security_schemes`: {sorted(undeclared)}."
                )
        self.agent_card: AgentCard = with_extension(self.agent_card)
        self._request_handler: DefaultRequestHandler = _request_handler(self)
        return self

    def _build_routes(self) -> list[BaseRoute]:
        """The agent card, then the JSON-RPC and HTTP+JSON (REST) bindings."""
        return [
            *create_agent_card_routes(self.agent_card),
            *create_jsonrpc_routes(self._request_handler, rpc_url="/"),
            *map(_http_only, create_rest_routes(self._request_handler)),
        ]

    def starlette_app(self) -> Starlette:
        """Create a Starlette application for serving the agent"""
        return Starlette(
            routes=self._build_routes(), middleware=auth_middleware(self.auth)
        )

    def fastapi_app(self) -> FastAPI:
        """Create a FastAPI application for serving the agent"""
        return FastAPI(
            title=self.agent_card.name,
            routes=self._build_routes(),
            middleware=auth_middleware(self.auth),
        )

    def serve(self, use_fastapi: bool = True) -> None:
        """Start serving the agent using Uvicorn

        Args:
            use_fastapi: Whether to use FastAPI or Starlette as the web framework. Defaults to True (FastAPI).

        Returns:
            None
        """
        logger.info(
            f"Starting A2A server for agent '{self.agent.name}' at {self.host}:{self.port}..."
        )
        app: Starlette = self.fastapi_app() if use_fastapi else self.starlette_app()
        logger.info(f"Using {'FastAPI' if use_fastapi else 'Starlette'} application")
        run_uvicorn(app, self.host, self.port)


class _HttpMount(Mount):
    """A mount that leaves WebSocket paths, such as ACP's, to the routes after it."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope["type"] != "http":
            return Match.NONE, {}
        return super().matches(scope)


def _http_only(route: BaseRoute) -> BaseRoute:
    if isinstance(route, Mount):
        return _HttpMount(route.path, routes=route.routes)
    return route


class _RequestHandler(DefaultRequestHandler):
    """The SDK handler, dropping the agent-only metadata from callers' messages
    before they are stored, so a caller cannot forge events or checkpoints."""

    async def on_message_send(
        self, params: SendMessageRequest, context: ServerCallContext
    ) -> Message | Task:
        _strip_agent_only_keys(params)
        return await super().on_message_send(params, context)

    async def on_message_send_stream(
        self, params: SendMessageRequest, context: ServerCallContext
    ) -> AsyncGenerator[Event]:
        _strip_agent_only_keys(params)
        async for event in super().on_message_send_stream(params, context):
            yield event


def _strip_agent_only_keys(params: SendMessageRequest) -> None:
    metadata = params.message.metadata
    for key in AGENT_ONLY_KEYS & set(metadata.keys()):
        del metadata[key]


def _request_handler(server: A2AServer) -> DefaultRequestHandler:
    """The SDK handler that runs `server`'s agent for each request."""
    return _RequestHandler(
        agent_executor=A2AExecutor(
            agent=server.agent,
            workflow=server.workflow,
            stream_artifacts=server.stream_artifacts,
            context_class=server.context_class,
        ),
        task_store=server.task_store,
        agent_card=server.agent_card,
        request_context_builder=HistoryRequestContextBuilder(
            should_populate_referred_tasks=True,
            task_store=server.task_store,
        ),
        queue_manager=server.queue_manager,
        push_config_store=server.push_config_store,
        push_sender=server.push_sender,
    )
