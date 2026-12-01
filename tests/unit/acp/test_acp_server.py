from __future__ import annotations

import sys
from unittest.mock import MagicMock

import acp.core
import pytest
import uvicorn

from ant_ai.acp.server import ACPAdapter, ACPServer


def _make_server() -> ACPServer:
    agent = MagicMock()
    agent.name = "TestAgent"
    workflow = MagicMock()
    return ACPServer(agent=agent, workflow=workflow)


@pytest.mark.parametrize("app", ["starlette_app", "fastapi_app"])
def test_apps_serve_acp_over_websocket(app):
    routes = getattr(_make_server(), app)().routes
    assert "/acp/ws" in [r.path for r in routes]


def test_serve_runs_uvicorn_on_configured_host_and_port(monkeypatch):
    server = _make_server()
    server.host = "0.0.0.0"
    server.port = 9123
    calls = {}

    def _fake_run(app, host, port):
        calls.update(app=app, host=host, port=port)

    monkeypatch.setattr(uvicorn, "run", _fake_run)
    server.serve()

    assert calls["host"] == "0.0.0.0"
    assert calls["port"] == 9123
    assert "/acp/ws" in [r.path for r in calls["app"].routes]


def test_serve_raises_when_uvicorn_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    with pytest.raises(ImportError, match="Uvicorn is not installed"):
        _make_server().serve()


def test_serve_returns_cleanly_on_keyboard_interrupt(monkeypatch):
    def _interrupt(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn, "run", _interrupt)
    _make_server().serve()  # swallowed, not re-raised


def test_serve_wraps_startup_failure_in_runtime_error(monkeypatch):
    def _boom(*_, **__):
        raise OSError("port already in use")

    monkeypatch.setattr(uvicorn, "run", _boom)
    with pytest.raises(RuntimeError, match="port already in use"):
        _make_server().serve()


def test_serve_stdio_runs_adapter_for_the_agent(monkeypatch):
    seen = {}

    async def _fake_run_agent(adapter, **kwargs):
        seen["adapter"] = adapter
        seen["kwargs"] = kwargs

    monkeypatch.setattr(acp.core, "run_agent", _fake_run_agent)
    _make_server().serve_stdio()

    assert isinstance(seen["adapter"], ACPAdapter)
    assert seen["kwargs"]["use_unstable_protocol"] is True
