from __future__ import annotations

import pytest

from ant_ai.acp.server import ACPAdapter
from tests.unit.acp.support import FakeClient, FakeWorkflow, base_agent


@pytest.fixture
def workflow() -> FakeWorkflow:
    return FakeWorkflow()


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def make_adapter(workflow: FakeWorkflow, client: FakeClient):
    def make(*, commands=None, agent=None, connect: bool = True) -> ACPAdapter:
        adapter = ACPAdapter(agent or base_agent(), workflow, commands=commands)
        if connect:
            adapter.on_connect(client)
        return adapter

    return make


@pytest.fixture
def adapter(make_adapter) -> ACPAdapter:
    return make_adapter()
