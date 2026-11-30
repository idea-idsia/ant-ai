from __future__ import annotations

from a2a.server.events import QueueManager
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
from a2a.types import AgentCard
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from fastapi import FastAPI
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.applications import Starlette
from starlette.authentication import AuthenticationBackend
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.responses import PlainTextResponse
from starlette.routing import BaseRoute
from starlette.types import ASGIApp, Receive, Scope, Send

from ant_ai.a2a.protocol import with_extension
from ant_ai.a2a.server.context_builder import HistoryRequestContextBuilder
from ant_ai.a2a.server.executor import A2AExecutor
from ant_ai.agent.agent import Agent
from ant_ai.core.serving import run_uvicorn
from ant_ai.core.types import InvocationContext
from ant_ai.workflow.workflow import Workflow


class A2AServer(BaseModel):
    """Class to instantiate a fully usable A2A server via uvicorn, either as a FastAPI or Starlete app."""

    agent: Agent
    workflow: Workflow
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
            "Translate ContentDeltaEvent into A2A TaskArtifactUpdateEvent "
            "chunks via add_artifact, forwarding live token deltas to "
            "whatever peer is talking to this server. The agent's own "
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
        self.agent_card: AgentCard = with_extension(self.agent_card)
        self._request_handler: DefaultRequestHandler = _request_handler(self)
        return self

    def _build_routes(self) -> list[BaseRoute]:
        """The agent card, then the JSON-RPC and HTTP+JSON (REST) bindings."""
        return [
            *create_agent_card_routes(self.agent_card),
            *create_jsonrpc_routes(self._request_handler, rpc_url="/"),
            *create_rest_routes(self._request_handler),
        ]

    def _middleware(self) -> list[Middleware]:
        if self.auth is None:
            return []
        return [
            Middleware(AuthenticationMiddleware, backend=self.auth),
            Middleware(
                RequireAuthentication, public_paths={AGENT_CARD_WELL_KNOWN_PATH}
            ),
        ]

    def starlette_app(self) -> Starlette:
        """Create a Starlette application for serving the agent"""
        return Starlette(routes=self._build_routes(), middleware=self._middleware())

    def fastapi_app(self) -> FastAPI:
        """Create a FastAPI application for serving the agent"""
        return FastAPI(
            title=self.agent_card.name,
            routes=self._build_routes(),
            middleware=self._middleware(),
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


class RequireAuthentication:
    """Answers 401 to requests the authentication middleware did not authenticate,
    except those for `public_paths`.

    The SDK reads the authenticated user from the request, so every A2A binding
    sees it as `ServerCallContext.user` without further wiring.
    """

    def __init__(self, app: ASGIApp, public_paths: set[str]) -> None:
        self.app: ASGIApp = app
        self.public_paths: frozenset[str] = frozenset(public_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope["path"] not in self.public_paths
            and not scope["user"].is_authenticated
        ):
            response = PlainTextResponse("Not authenticated", status_code=401)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _request_handler(server: A2AServer) -> DefaultRequestHandler:
    """The SDK handler that runs `server`'s agent for each request."""
    return DefaultRequestHandler(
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
