from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Coroutine


class LoopThread:
    """An event loop running in a thread of its own, for synchronous callers.

    Agents can then run in loops of their own while coroutines that hold the
    sandbox's state, such as its tool clients, stay in this one.
    """

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._thread.start()

    def complete[T](self, coroutine: Coroutine[Any, Any, T]) -> T:
        """Run `coroutine` in the thread; if interrupted, cancel it and await its end."""
        loop = self.loop
        if loop.is_closed():
            coroutine.close()
            raise RuntimeError("The sandbox is not open")
        tasks: list[asyncio.Task[T]] = []
        ended = threading.Event()

        def start() -> None:
            task = loop.create_task(coroutine)
            task.add_done_callback(lambda _: ended.set())
            tasks.append(task)

        loop.call_soon_threadsafe(start)
        try:
            ended.wait()
        except BaseException:
            loop.call_soon_threadsafe(lambda: tasks[0].cancel())
            ended.wait()
            raise
        return tasks[0].result()

    def stop(self) -> None:
        """Stop the loop and its thread; safe to call twice."""
        if self.loop.is_closed():
            return
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join()
        self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        self.loop.close()
