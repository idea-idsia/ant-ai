from __future__ import annotations

from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from starlette.authentication import (
    AuthCredentials,
    AuthenticationBackend,
    AuthenticationError,
    UnauthenticatedUser,
)
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.requests import HTTPConnection
from starlette.responses import PlainTextResponse, Response
from starlette.routing import get_route_path
from starlette.types import ASGIApp, Receive, Scope, Send


def auth_middleware(backend: AuthenticationBackend | None) -> list[Middleware]:
    """The middleware that authenticates calls with `backend` and answers 401 to
    those it does not authenticate, leaving the agent card public; none without
    a backend.

    The SDK reads the authenticated user from the request, so every A2A binding
    sees it as `ServerCallContext.user` without further wiring.
    """
    if backend is None:
        return []
    return [
        Middleware(
            RequireAuthentication,
            backend=backend,
            public_paths={AGENT_CARD_WELL_KNOWN_PATH},
        )
    ]


class RequireAuthentication:
    """Authenticates requests with `backend` and answers 401 to those it does not
    authenticate. Requests for `public_paths` and CORS preflights skip the backend."""

    def __init__(
        self, app: ASGIApp, backend: AuthenticationBackend, public_paths: set[str]
    ) -> None:
        self.app: ASGIApp = app
        self.public_paths: frozenset[str] = frozenset(public_paths)
        self.authenticated: ASGIApp = AuthenticationMiddleware(
            self._require_user, backend=backend, on_error=_unauthorized
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and (
            scope["method"] == "OPTIONS" or get_route_path(scope) in self.public_paths
        ):
            scope["auth"] = AuthCredentials()
            scope["user"] = UnauthenticatedUser()
            await self.app(scope, receive, send)
            return
        await self.authenticated(scope, receive, send)

    async def _require_user(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and not scope["user"].is_authenticated:
            await _unauthorized(HTTPConnection(scope), None)(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _unauthorized(_conn: HTTPConnection, _exc: AuthenticationError | None) -> Response:
    return PlainTextResponse("Not authenticated", status_code=401)
