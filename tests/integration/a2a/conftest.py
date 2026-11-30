from __future__ import annotations

import functools
import os
import subprocess
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import a2a.server.tasks.database_task_store as _db_store_mod
import pytest
from a2a.server.models import create_task_model as _create_task_model

from tests.integration.a2a.hive import drain_loop, make_colony
from tests.integration.support import serving

_REPO_ROOT = Path(__file__).parents[3]

# Memoize create_task_model so that calling DatabaseTaskStore with the same
# table_name twice in the same process does not redefine the SQLAlchemy table
# on the shared Base.metadata, which would raise InvalidRequestError.
_db_store_mod.create_task_model = functools.lru_cache(maxsize=None)(_create_task_model)


@asynccontextmanager
async def _serve_sticky(**colony_kwargs) -> AsyncGenerator[dict]:
    colony, _, sock = make_colony(**colony_kwargs)
    app = colony.asgi(agent_name="sticky", use_fastapi=True)
    async with serving(app, sock) as port:
        yield {"port": port}
    if colony_kwargs.get("db_url"):
        await colony.aclose()
        await drain_loop()


@pytest.fixture
async def single_agent_hive(scripted_llm) -> AsyncGenerator[dict]:
    """The "sticky" agent served in-process on an InMemoryTaskStore."""
    async with _serve_sticky() as hive:
        yield hive


@pytest.fixture
async def streaming_agent_hive(scripted_llm) -> AsyncGenerator[dict]:
    """Like `single_agent_hive`, with A2A `stream_artifacts` enabled."""
    async with _serve_sticky(stream_artifacts=True) as hive:
        yield hive


@pytest.fixture(scope="session")
def postgres_url():
    """Provide a live PostgreSQL URL, auto-starting docker compose if needed.

    If ``POSTGRES_TEST_URL`` is already set in the environment, uses that
    directly (CI / local with a running instance).  Otherwise starts the
    ``task-db`` service from ``compose.test.yml`` and tears it down after
    the session.  Skips if Docker is not available.
    """
    pg_url = os.getenv("POSTGRES_TEST_URL")
    started = False

    if not pg_url:
        compose_file = _REPO_ROOT / "compose.test.yml"
        try:
            result = subprocess.run(
                ["docker", "compose", "-f", str(compose_file), "up", "-d", "--wait"],
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            pytest.skip("docker not found — skipping postgres tests")
        if result.returncode != 0:
            pytest.skip(
                "docker compose failed to start postgres — skipping postgres tests.\n"
                + result.stderr
            )
        pg_url = "postgresql+asyncpg://postgres:postgres@127.0.0.1:5433/tasks"
        started = True

    yield pg_url

    if started:
        subprocess.run(
            ["docker", "compose", "-f", str(_REPO_ROOT / "compose.test.yml"), "down"],
            capture_output=True,
        )


@pytest.fixture
async def pg_hive(postgres_url: str, scripted_llm) -> AsyncGenerator[dict]:
    """The "sticky" agent served on a Postgres DatabaseTaskStore."""
    async with _serve_sticky(db_url=postgres_url) as hive:
        yield hive
