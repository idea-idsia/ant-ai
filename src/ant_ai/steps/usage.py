from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

    from ant_ai.core.response import TokenUsage


class UsageCounter:
    """Adds up the tokens of the model calls made while it is active, in any thread."""

    def __init__(self, outer: UsageCounter | None = None) -> None:
        self.total: TokenUsage | None = None
        self._outer: UsageCounter | None = outer
        self._lock = Lock()

    def add(self, usage: TokenUsage) -> None:
        with self._lock:
            self.total = usage if self.total is None else self.total + usage
        if self._outer is not None:
            self._outer.add(usage)


_counter: ContextVar[UsageCounter | None] = ContextVar("usage_counter", default=None)


@contextmanager
def count_usage() -> Generator[UsageCounter]:
    """Count the model calls made in the block, those of subagents and hooks included."""
    counter = UsageCounter(outer=_counter.get())
    token = _counter.set(counter)
    try:
        yield counter
    finally:
        _counter.reset(token)


def record_usage(usage: TokenUsage | None) -> None:
    """Add the tokens of one model call to the run that made it, if one is counting."""
    if usage is not None and (counter := _counter.get()) is not None:
        counter.add(usage)
