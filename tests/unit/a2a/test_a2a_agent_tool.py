from __future__ import annotations

import contextlib
import sys
from typing import Any

import httpx
import pytest
from a2a.client.errors import A2AClientError
from a2a.types import AgentCard, AgentSkill
from a2a.utils.errors import TaskNotFoundError

from ant_ai.a2a.client import AgentClientError
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.client.tool import A2AAgentTool
from ant_ai.a2a.protocol import current_session_id
from ant_ai.core.events import (
    ClarificationNeededEvent,
    CompletedEvent,
    ContentDeltaEvent,
    FinalAnswerEvent,
    MaxStepsReachedEvent,
    UpdateEvent,
)
from ant_ai.core.types import InvocationContext
from ant_ai.tools.tool import ToolError

MODULE = sys.modules[A2AAgentTool.__module__]
CONFIG = A2AConfig(endpoint="https://example.com", timeout=1)


def _card() -> AgentCard:
    card = AgentCard(name="remote-agent", description="Remote description")
    card.skills.append(
        AgentSkill(
            id="convert",
            name="convert",
            description="Converts currencies.",
            tags=["money", "fx"],
            examples=["100 EUR in CHF?"],
        )
    )
    return card


class FakeRemote:
    """Stands in for `A2AClient`: each `send_message` plays the next reply."""

    def __init__(self, replies: list) -> None:
        self.replies = replies
        self.calls: list[dict[str, Any]] = []
        self.card_fetches = 0
        self.open = 0

    async def get_agent_card(self) -> AgentCard:
        self.card_fetches += 1
        return _card()

    async def send_message(
        self,
        message,
        context_id=None,
        request_metadata=None,
        task_id=None,
        reference_task_ids=None,
    ):
        self.calls.append(
            {
                "message": message,
                "context_id": context_id,
                "metadata": request_metadata,
                "task_id": task_id,
                "refs": reference_task_ids,
            }
        )
        reply = (
            self.replies.pop(0) if self.replies else [FinalAnswerEvent(content="ok")]
        )
        if isinstance(reply, BaseException):
            raise reply
        self.open += 1
        try:
            for event in reply:
                yield event
        finally:
            self.open -= 1


@pytest.fixture
def fake_remote(monkeypatch):
    """`fake_remote(*replies)`: the remote agent every new tool talks to.

    A reply is a list of events to stream or an exception to raise.
    """

    def make(*replies) -> FakeRemote:
        remote = FakeRemote(list(replies))

        def client(config, *, agent_card=None) -> FakeRemote:
            remote.config = config
            return remote

        monkeypatch.setattr(MODULE, "A2AClient", client)
        return remote

    return make


def _asks(task_id: str = "t1") -> list:
    return [
        UpdateEvent(content="thinking"),
        ClarificationNeededEvent(content="Which city?", task_id=task_id),
        UpdateEvent(content="never read"),
    ]


def _caused[E: Exception](error: E, cause: Exception) -> E:
    error.__cause__ = cause
    return error


def _client_error(cause: Exception) -> AgentClientError:
    """`cause` as `A2AClient` raises it."""
    return _caused(AgentClientError(f"Agent client error: {cause}"), cause)


def _http_error(status: int) -> A2AClientError:
    request = httpx.Request("POST", "http://remote/")
    return _caused(
        A2AClientError(f"HTTP Error {status}"),
        httpx.HTTPStatusError(
            "error", request=request, response=httpx.Response(status, request=request)
        ),
    )


# --- the tool as the model sees it -------------------------------------------


EXPECTED_SPEC = {
    "type": "function",
    "function": {
        "name": "remote-agent",
        "description": (
            "Remote description\n\n### Available Skills\n\n**convert**\n"
            "Converts currencies.\nTags: money, fx\nExamples:\n  - 100 EUR in CHF?\n"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": A2AAgentTool.model_fields[
                        "agent_input_description"
                    ].default,
                }
            },
            "required": ["message"],
        },
    },
}


async def test_spec_is_built_from_the_fetched_agent_card(fake_remote):
    remote = fake_remote()

    tool = await A2AAgentTool.connect(CONFIG)
    await tool.ainvoke(message="hi")
    await tool.ainvoke(message="hi again")

    assert tool.model_dump() == EXPECTED_SPEC
    assert remote.card_fetches == 1


def test_spec_is_built_from_a_given_agent_card_without_fetching(fake_remote):
    remote = fake_remote()

    tool = A2AAgentTool.from_card(CONFIG, _card())

    assert tool.model_dump() == EXPECTED_SPEC
    assert remote.card_fetches == 0


def test_name_and_description_can_be_overridden(fake_remote):
    fake_remote()

    tool = A2AAgentTool.from_card(
        CONFIG, _card(), name="weather", description="Asks the weather agent."
    )

    assert (tool.name, tool.description) == ("weather", "Asks the weather agent.")


def test_the_name_of_a_card_becomes_one_providers_accept(fake_remote):
    fake_remote()
    card = _card()
    card.name = "Test Writer (beta)"

    assert A2AAgentTool.from_card(CONFIG, card).name == "Test_Writer__beta_"


async def test_a_tool_built_without_a_card_says_how_to_build_it():
    tool = A2AAgentTool(name="t", description="d", config=CONFIG)
    tool._func = tool._call_remote

    with pytest.raises(RuntimeError, match="from_card"):
        await tool.ainvoke(message="hi")


# --- answers ------------------------------------------------------------------


@pytest.mark.parametrize(
    "events",
    [
        [
            UpdateEvent(content="Hello "),
            UpdateEvent(content="partial"),
            FinalAnswerEvent(content="Hello world"),
            UpdateEvent(content="after the end"),
        ],
        [
            ContentDeltaEvent(delta="Hel", stream_id="s1", is_first=True),
            ContentDeltaEvent(delta="lo", stream_id="s1"),
            FinalAnswerEvent(content="Hello world", stream_id="s1"),
        ],
        [
            FinalAnswerEvent(content="draft"),
            FinalAnswerEvent(content="Hello world"),
            CompletedEvent(content="Hello world"),
        ],
        [
            UpdateEvent(content="Completed action 'x'"),
            CompletedEvent(content="Hello world", answer="Hello world"),
        ],
        [
            MaxStepsReachedEvent(),
            FinalAnswerEvent(content="Hello world"),
            CompletedEvent(content="Hello world"),
        ],
        [
            FinalAnswerEvent(content="Hello world"),
            MaxStepsReachedEvent(),
            CompletedEvent(content="tool output"),
        ],
        [
            MaxStepsReachedEvent(),
            CompletedEvent(content="Hello world", answer="Hello world"),
        ],
        [
            FinalAnswerEvent(content="draft"),
            CompletedEvent(content="Hello world", answer="Hello world"),
        ],
    ],
    ids=[
        "updates-ignored",
        "deltas-ignored",
        "last-of-a-workflow",
        "workflow-without-agent",
        "later-agent-answers",
        "later-agent-out-of-steps",
        "node-answers-after-step-limit",
        "node-rewrites-the-answer",
    ],
)
async def test_the_answer_is_the_final_answer(fake_remote, events):
    fake_remote(events)
    tool = await A2AAgentTool.connect(CONFIG)

    assert await tool.ainvoke(message="hi there") == "Hello world"


@pytest.mark.parametrize(
    ("events", "error"),
    [
        (
            [
                UpdateEvent(content="partial reasoning"),
                MaxStepsReachedEvent(),
                UpdateEvent(content="Completed"),
                CompletedEvent(content="partial reasoning"),
            ],
            "remote-agent stopped after its step limit without an answer",
        ),
        (
            [UpdateEvent(content="partial reasoning")],
            "remote-agent ended without an answer",
        ),
        (
            [CompletedEvent(content="hi there")],
            "remote-agent ended without an answer",
        ),
        ([], "remote-agent ended without an answer"),
    ],
    ids=["step-limit", "no-final-answer", "no-assistant-message", "no-events"],
)
async def test_a_remote_agent_stopping_without_an_answer_fails(
    fake_remote, events, error
):
    fake_remote(events)
    tool = await A2AAgentTool.connect(CONFIG)

    with pytest.raises(ToolError, match=f"^{error}$"):
        await tool.ainvoke(message="hi there")


async def test_a_call_ended_early_closes_the_remote_stream(fake_remote):
    remote = fake_remote(_asks())
    tool = await A2AAgentTool.connect(CONFIG)

    with pytest.raises(ToolError, match="needs more information"):
        await tool.ainvoke(message="weather?")

    assert remote.open == 0


async def test_remote_errors_reach_the_caller(fake_remote):
    fake_remote(RuntimeError("boom"))
    tool = await A2AAgentTool.connect(CONFIG)

    with pytest.raises(RuntimeError, match="boom"):
        await tool.ainvoke(message="hello")


class _TenantContext(InvocationContext):
    tenant: str = ""
    tags: list[str] | None = None


@pytest.mark.parametrize(
    ("trusted", "ctx", "metadata"),
    [
        (
            True,
            _TenantContext(
                session_id="s1",
                user_id="u-1",
                tenant="acme",
                tags=["x"],
                llm_settings={"temperature": 0},
                workflow_settings={"max_steps": 3},
            ),
            {"user_id": "u-1", "tenant": "acme", "tags": ["x"]},
        ),
        (
            False,
            _TenantContext(session_id="s1", user_id="u-1", tenant="acme", tags=["x"]),
            None,
        ),
        (True, None, None),
    ],
    ids=["trusted-gets-context", "untrusted-gets-nothing", "no-context"],
)
async def test_caller_context_crosses_only_to_a_trusted_agent(
    fake_remote, trusted, ctx, metadata
):
    remote = fake_remote()
    tool = await A2AAgentTool.connect(CONFIG.model_copy(update={"trusted": trusted}))

    await tool.ainvoke(message="hi", ctx=ctx)

    assert remote.calls[0]["metadata"] == metadata
    assert remote.calls[0]["context_id"] == (ctx.session_id if ctx else None)


# --- clarifications -----------------------------------------------------------


async def test_answer_resumes_the_remote_task_that_asked_once(fake_remote):
    remote = fake_remote(_asks(), [FinalAnswerEvent(content="sunny")])
    tool = await A2AAgentTool.connect(CONFIG)
    token = current_session_id.set("s1")
    try:
        with pytest.raises(
            ToolError, match="remote-agent needs more information: Which city"
        ):
            await tool.ainvoke(message="weather?", ctx=None)
        answer = await tool.ainvoke(message="Lugano", ctx=None)
        await tool.ainvoke(message="and tomorrow?", ctx=None)
    finally:
        current_session_id.reset(token)

    assert answer == "sunny"
    assert [(c["context_id"], c["task_id"], c["refs"]) for c in remote.calls] == [
        ("s1", None, None),
        ("s1", "t1", None),
        ("s1", None, None),
    ]


@pytest.mark.parametrize(
    "ending", [[MaxStepsReachedEvent()], []], ids=["step-limit", "no-final-answer"]
)
async def test_a_resumed_task_ending_without_an_answer_is_not_resumed_again(
    fake_remote, ending
):
    remote = fake_remote(_asks(), ending)
    tool = await A2AAgentTool.connect(CONFIG)
    token = current_session_id.set("s1")
    try:
        with pytest.raises(ToolError, match="needs more information"):
            await tool.ainvoke(message="weather?")
        with pytest.raises(ToolError, match="without an answer"):
            await tool.ainvoke(message="Lugano")
        await tool.ainvoke(message="weather?")
    finally:
        current_session_id.reset(token)

    assert [c["task_id"] for c in remote.calls] == [None, "t1", None]


@pytest.mark.parametrize("session_from", ["executor", "ctx"])
async def test_a_waiting_task_is_kept_per_session(fake_remote, session_from):
    remote = fake_remote(_asks())
    tool = await A2AAgentTool.connect(CONFIG)

    for session, message in [("s1", "weather?"), ("s2", "hello"), ("s1", "Lugano")]:
        ctx = InvocationContext(session_id=session) if session_from == "ctx" else None
        token = current_session_id.set(session) if session_from == "executor" else None
        try:
            with contextlib.suppress(ToolError):
                await tool.ainvoke(message=message, ctx=ctx)
        finally:
            if token is not None:
                current_session_id.reset(token)

    assert [(c["context_id"], c["task_id"]) for c in remote.calls] == [
        ("s1", None),
        ("s2", None),
        ("s1", "t1"),
    ]


async def test_without_a_session_no_task_is_kept_waiting(fake_remote):
    remote = fake_remote(_asks())
    tool = await A2AAgentTool.connect(CONFIG)

    with pytest.raises(ToolError, match="Which city"):
        await tool.ainvoke(message="weather?", ctx=None)
    await tool.ainvoke(message="Lugano", ctx=None)

    assert [c["task_id"] for c in remote.calls] == [None, None]


KEPT = [None, "t1", "t1", None]
DROPPED = [None, "t1", None, None]


@pytest.mark.parametrize(
    ("cause", "task_ids"),
    [
        (httpx.ConnectError("connection refused"), KEPT),
        (
            _caused(
                A2AClientError("Network communication error: connection refused"),
                httpx.ConnectError("connection refused"),
            ),
            KEPT,
        ),
        (_http_error(503), KEPT),
        (_http_error(429), KEPT),
        (
            A2AClientError(
                "Invalid JSON-RPC response: it has neither 'result' nor 'error'"
            ),
            KEPT,
        ),
        (TaskNotFoundError("Task t1 not found"), DROPPED),
        (A2AClientError("JSON-RPC Error -32099: task rejected"), DROPPED),
        (_http_error(403), DROPPED),
    ],
    ids=[
        "network-error-keeps-it",
        "sdk-network-error-keeps-it",
        "http-503-keeps-it",
        "http-429-keeps-it",
        "unparseable-response-keeps-it",
        "task-not-found-drops-it",
        "unmapped-json-rpc-error-drops-it",
        "http-403-drops-it",
    ],
)
async def test_a_failed_resume(fake_remote, cause, task_ids):
    """A transport failure keeps the waiting task so a retry continues it; a
    rejection by the remote agent drops it, since retrying it cannot work."""
    remote = fake_remote(_asks(), _client_error(cause))
    tool = await A2AAgentTool.connect(CONFIG)
    ctx = InvocationContext(session_id="s1")

    with pytest.raises(ToolError, match="Which city"):
        await tool.ainvoke(message="weather?", ctx=ctx)
    with pytest.raises(AgentClientError):
        await tool.ainvoke(message="Lugano", ctx=ctx)
    await tool.ainvoke(message="Lugano", ctx=ctx)
    await tool.ainvoke(message="and tomorrow?", ctx=ctx)

    assert [c["task_id"] for c in remote.calls] == task_ids


async def test_waiting_tasks_are_capped(fake_remote, monkeypatch):
    """Sessions that never answer do not grow the tool without bound: past the
    cap, the oldest waiting task is forgotten."""
    monkeypatch.setattr(MODULE, "_MAX_PENDING_TASKS", 2)
    remote = fake_remote(_asks("t1"), _asks("t2"), _asks("t3"))
    tool = await A2AAgentTool.connect(CONFIG)

    for session in ["s1", "s2", "s3", "s1", "s2"]:
        with contextlib.suppress(ToolError):
            await tool.ainvoke(message="hi", ctx=InvocationContext(session_id=session))

    assert [c["task_id"] for c in remote.calls] == [None, None, None, None, "t2"]
