"""Helpers for async code and its synchronous wrappers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable


def require_no_loop(used: str, instead: str) -> None:
    """Raise if called in async code, where `used` would block the running loop.

    Raises:
        RuntimeError: An event loop is running in this thread.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(f"`{used}` cannot be used in async code: use `{instead}`.")


async def finish(cleanup: Awaitable[object]) -> None:
    """Await `cleanup` to its end even if the caller is cancelled meanwhile."""
    task: asyncio.Future[object] = asyncio.ensure_future(cleanup)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled
    task.result()
