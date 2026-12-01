"""Helpers shared by the integration tests: in-process A2A servers and a
scripted stand-in for litellm's `acompletion`."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import uvicorn
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from sse_starlette.sse import AppStatus

import ant_ai.llm.integrations.lite_llm as _llm_mod
from ant_ai.agent.base import BaseAgent
from ant_ai.core.types import InvocationContext, State
from ant_ai.workflow.workflow import END, START, NodeYield, Workflow

# --- In-process servers ------------------------------------------------------


def bound_socket() -> socket.socket:
    """A listening socket on a free loopback port.

    The socket stays open until uvicorn takes it over, so no other test or
    xdist worker can claim the port in between.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    s.listen(128)
    return s


def port_of(sock: socket.socket) -> int:
    return sock.getsockname()[1]


async def start_server(app: Any, sock: socket.socket) -> tuple[uvicorn.Server, Any]:
    config = uvicorn.Config(app=app, log_level="warning", lifespan="off")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    for _ in range(40):  # wait up to 2 s
        if server.started:
            return server, task
        await asyncio.sleep(0.05)
    task.cancel()
    raise RuntimeError(f"Server on {sock.getsockname()} did not start within 2 s")


async def stop_server(server: uvicorn.Server, task: Any) -> None:
    server.should_exit = True
    await task
    # sse-starlette's shutdown watcher only stops on a signal-driven shutdown,
    # which an in-process server never sends: cancel it instead of waiting.
    watchers = [
        t
        for t in asyncio.all_tasks()
        if getattr(t.get_coro(), "__name__", "") == "_shutdown_watcher"
    ]
    for t in watchers:
        t.cancel()
    await asyncio.gather(*watchers, return_exceptions=True)
    AppStatus.should_exit = False


@asynccontextmanager
async def serving(app: Any, sock: socket.socket) -> AsyncGenerator[int]:
    """Serve `app` on `sock` for the duration of the block; yields the port."""
    server, task = await start_server(app, sock)
    try:
        yield port_of(sock)
    finally:
        await stop_server(server, task)


def agent_card(
    name: str, port: int, *, description: str | None = None, skill: str | None = None
) -> AgentCard:
    description = description or f"{name} agent"
    card = AgentCard(
        name=name,
        description=description,
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=True),
    )
    card.supported_interfaces.append(
        AgentInterface(protocol_binding="JSONRPC", url=f"http://127.0.0.1:{port}/")
    )
    skill = skill or name
    card.skills.append(AgentSkill(id=skill, name=skill, description=description))
    return card


async def run_agent_once(
    agent: BaseAgent, state: State, ctx: InvocationContext | None
) -> AsyncGenerator[NodeYield]:
    """Workflow node: run the agent once and pass all events through."""
    async for event in agent.stream(state, ctx=ctx):
        yield event
    yield state


def single_node_workflow() -> Workflow:
    """START → run → END."""
    wf = Workflow()
    wf.add_node("run", run_agent_once)
    wf.add_edge(START, "run")
    wf.add_edge("run", END)
    return wf


# --- Scripted litellm --------------------------------------------------------


def make_text_response(content: str) -> SimpleNamespace:
    """A litellm-shaped completion carrying a plain-text answer."""
    return _completion(content, [])


def make_tool_response(
    tool_name: str, arguments: str, call_id: str = "tc-1"
) -> SimpleNamespace:
    """A litellm-shaped completion requesting one tool call."""
    tool_call = SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=tool_name, arguments=arguments)
    )
    return _completion("", [tool_call])


class _FakeMessage:
    def __init__(self, content: str, tool_calls: list) -> None:
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls

    def get(self, key: str, default: Any = None) -> Any:
        return self.content if key == "content" else default


class _FakeUsage:
    def model_dump(self) -> dict:
        return {"in_tokens": 1, "out_tokens": 1}


def _completion(content: str, tool_calls: list) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=_FakeMessage(content, tool_calls))],
        usage=_FakeUsage(),
    )


def stream_chunk(content: str | None, tool_calls: list | None = None):
    """One litellm-shaped stream chunk."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    content=content, reasoning_content=None, tool_calls=tool_calls
                )
            )
        ]
    )


def _as_stream_chunk(resp: SimpleNamespace) -> SimpleNamespace:
    message = resp.choices[0].message
    tool_deltas = [
        SimpleNamespace(
            index=i,
            id=tc.id,
            function=SimpleNamespace(
                name=tc.function.name, arguments=tc.function.arguments
            ),
        )
        for i, tc in enumerate(message.tool_calls)
    ]
    return stream_chunk(message.content, tool_deltas or None)


async def _not_installed(*_: Any, **__: Any) -> None:
    raise AssertionError("scripted_llm.install(fn) must be called before any LLM call.")


class ScriptedLiteLLM:
    """Replaces litellm's `acompletion` with a test's dispatch function.

    The dispatch function receives the completion kwargs (`messages`,
    `stream`, …). Agents always stream, so a plain completion returned for a
    `stream=True` call is replayed as a single chunk; a dispatch that returns
    an async iterator streams it as is.
    """

    make_text_response = staticmethod(make_text_response)
    make_tool_response = staticmethod(make_tool_response)

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._monkeypatch = monkeypatch
        monkeypatch.setattr(_llm_mod, "acompletion", _not_installed)

    def install(self, fn: Callable[..., Any]) -> None:
        async def adapted(*, stream: bool = False, **kwargs: Any) -> Any:
            result = await fn(stream=stream, **kwargs)
            if stream and not hasattr(result, "__aiter__"):

                async def gen() -> AsyncIterator[SimpleNamespace]:
                    yield _as_stream_chunk(result)

                return gen()
            return result

        self._monkeypatch.setattr(_llm_mod, "acompletion", adapted)
