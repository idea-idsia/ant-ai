from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeObservation:
    """One Langfuse observation as the sink created and changed it."""

    as_type: str
    name: str
    start: dict[str, Any]
    updates: list[dict[str, Any]] = field(default_factory=list)
    ended: bool = False

    @property
    def trace_id(self) -> str:
        return f"trace-{self.name}"

    def update(self, **fields: Any) -> None:
        self.updates.append(fields)


class _ObservationContext:
    def __init__(self, observation: FakeObservation) -> None:
        self.observation = observation

    def __enter__(self) -> FakeObservation:
        return self.observation

    def __exit__(self, *exc: object) -> bool:
        self.observation.ended = True
        return False


class FakeLangfuse:
    """Records the observations `LangfuseSink` opens, updates and ends."""

    def __init__(self) -> None:
        self.observations: list[FakeObservation] = []
        self.flushes = 0

    def start_as_current_observation(self, *, name: str, as_type: str, **kwargs: Any):
        start = {k: v for k, v in kwargs.items() if v is not None}
        observation = FakeObservation(as_type, name, start)
        self.observations.append(observation)
        return _ObservationContext(observation)

    def flush(self) -> None:
        self.flushes += 1

    def __getitem__(self, name: str) -> FakeObservation:
        return next(o for o in self.observations if o.name == name)


class RecordingSink:
    """An `ObservabilitySink` that records every call; `fail=True` makes each call raise."""

    def __init__(self, label: str = "sink", *, fail: bool = False) -> None:
        self.label, self.fail = label, fail
        self.calls: list[tuple] = []

    def _record(self, *call: Any) -> None:
        if self.fail:
            raise RuntimeError(f"{self.label} broken")
        self.calls.append(call)

    async def event(self, name: str, **fields: Any) -> None:
        self._record("event", name, fields)

    async def exception(self, name: str, error: Exception, **fields: Any) -> None:
        self._record("exception", name, error, fields)

    @asynccontextmanager
    async def span(self, name: str, **attrs: Any):
        self.calls.append(("span", name, attrs))
        yield self

    def update(self, **fields: Any) -> None:
        self._record("update", fields)
