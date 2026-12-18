from __future__ import annotations

from a2a.server.tasks import InMemoryTaskStore, TaskStore
from a2a.server.tasks.database_task_store import DatabaseTaskStore
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


class TaskStores:
    """Makes the task store of each agent: a table of `db_url`, else in memory."""

    def __init__(self, db_url: str | None) -> None:
        self._db_engine: AsyncEngine | None = (
            create_async_engine(db_url, echo=False, pool_pre_ping=True)
            if db_url
            else None
        )

    def get(self, table: str) -> TaskStore:
        if self._db_engine is not None:
            return DatabaseTaskStore(
                engine=self._db_engine, create_table=True, table_name=table
            )
        return InMemoryTaskStore()

    async def aclose(self) -> None:
        """Dispose the async engine, returning all connections to the pool."""
        if self._db_engine is not None:
            await self._db_engine.dispose()
