from __future__ import annotations

from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from starlette.authentication import AuthenticationBackend
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.responses import PlainTextResponse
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
        Middleware(AuthenticationMiddleware, backend=backend),
        Middleware(RequireAuthentication, public_paths={AGENT_CARD_WELL_KNOWN_PATH}),
    ]


class RequireAuthentication:
    """Answers 401 to requests the authentication middleware did not authenticate,
    except those for `public_paths`."""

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
