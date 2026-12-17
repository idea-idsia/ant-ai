"""Collects the output of a command, keeping its start and end."""

from __future__ import annotations

import asyncio
import codecs
from collections.abc import Callable


class Capture:
    """Keeps the first and last `limit // 2` bytes added, and counts the rest."""

    def __init__(self, limit: int) -> None:
        self._head_limit: int = limit // 2
        self._tail_limit: int = limit - self._head_limit
        self._head = bytearray()
        self._tail = bytearray()
        self._total: int = 0

    def add(self, chunk: bytes) -> None:
        self._total += len(chunk)
        room = self._head_limit - len(self._head)
        if room > 0:
            self._head += chunk[:room]
            chunk = chunk[room:]
        if chunk and self._tail_limit:
            self._tail += chunk
            if len(self._tail) > self._tail_limit:
                del self._tail[: len(self._tail) - self._tail_limit]

    @property
    def value(self) -> bytes:
        return bytes(self._head + self._tail)

    @property
    def omitted(self) -> int:
        return self._total - len(self._head) - len(self._tail)


async def collect(
    stream: asyncio.StreamReader | None,
    capture: Capture,
    on_output: Callable[[str], None] | None = None,
) -> None:
    """Read `stream` to its end into `capture`."""
    if stream is None:
        return
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while chunk := await stream.read(1 << 16):
        capture.add(chunk)
        if on_output is not None and (text := decoder.decode(chunk)):
            on_output(text)
    if on_output is not None and (rest := decoder.decode(b"", final=True)):
        on_output(rest)
