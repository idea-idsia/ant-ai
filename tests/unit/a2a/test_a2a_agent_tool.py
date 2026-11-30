import contextlib
import sys
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from a2a.client.errors import A2AClientError
from a2a.utils.errors import TaskNotFoundError

from ant_ai.a2a.client import AgentClientError
from ant_ai.a2a.client.config import A2AConfig
from ant_ai.a2a.client.tool import A2AAgentTool, _describe
from ant_ai.a2a.protocol import current_session_id
from ant_ai.core.events import (
    BaseEvent,
    ClarificationNeededEvent,
    ContentDeltaEvent,
    FinalAnswerEvent,
    UpdateEvent,
)
from ant_ai.core.types import InvocationContext
from ant_ai.tools.tool import ToolError

MODULE = sys.modules[A2AAgentTool.__module__]


class DummySkill:
    def __init__(self, name: str = "dummy_skill"):
        self.name: str = name
        self.description: str = "The skill is dummy.  It does nothing."
        self.tags: list[str] = ["dummy_skill", "very_dummy_skill"]
        self.examples = None


class DummyAgentCard:
    def __init__(self, name="remote-agent", description="desc", skills=None):
        self.name = name
        self.description = description
        self.skills = skills or []


type Send = Callable[..., AsyncIterator[BaseEvent]]


async def _no_events(message, **kwargs) -> AsyncIterator[BaseEvent]:
    return
    yield


def _fake_client(send: Send = _no_events, card: DummyAgentCard | None = None):
    """An `A2AClient` stand-in whose `send_message` is `send`."""

    class FakeA2AClient:
        fetched: int = 0

        def __init__(self, config, *, agent_card=None):
            self.config = config
            self.agent_card = agent_card

        async def get_agent_card(self):
            FakeA2AClient.fetched += 1
            return card or DummyAgentCard()

        def send_message(self, message, **kwargs) -> AsyncIterator[BaseEvent]:
            return send(message, **kwargs)

    return FakeA2AClient


def _replying(*events: BaseEvent) -> Send:
    async def send(message, **kwargs) -> AsyncIterator[BaseEvent]:
        for ev in events:
            yield ev

    return send


@pytest.fixture
def config() -> A2AConfig:
    # int timeout is accepted and normalized to httpx.Timeout by A2AConfig
    return A2AConfig(endpoint="https://example.com", timeout=1)


@pytest.mark.unit
@pytest.mark.a2a
async def test_connect_fetches_the_card_and_builds_the_tool(monkeypatch, config):
    card = DummyAgentCard(description="remote-desc", skills=[DummySkill("skill_one")])
    fake = _fake_client(card=card)
    monkeypatch.setattr(MODULE, "A2AClient", fake)

    tool = await A2AAgentTool.connect(config)

    assert fake.fetched == 1
    assert tool.config is config
    assert tool.name == "remote-agent"
    assert "remote-desc" in tool.description
    assert "skill_one" in tool.description
    assert tool.parameters == {
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": tool.agent_input_description}
        },
        "required": ["message"],
    }
    assert tool.wants_context is True


@pytest.mark.unit
@pytest.mark.a2a
def test_from_card_is_sync_and_does_not_fetch_the_card(monkeypatch, config):
    fake = _fake_client()
    monkeypatch.setattr(MODULE, "A2AClient", fake)
    card = DummyAgentCard(description="Remote description", skills=[DummySkill()])

    tool = A2AAgentTool.from_card(config, card)

    assert fake.fetched == 0
    assert tool.name == "remote-agent"
    assert "Remote description" in tool.description
    assert "dummy_skill" in tool.description


@pytest.mark.unit
@pytest.mark.a2a
def test_from_card_name_and_description_can_be_overridden(monkeypatch, config):
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client())
    card = DummyAgentCard(description="Remote description", skills=[DummySkill()])

    tool = A2AAgentTool.from_card(
        config, card, name="weather", description="Asks the weather agent."
    )

    assert tool.name == "weather"
    assert tool.description == "Asks the weather agent."


@pytest.mark.unit
@pytest.mark.a2a
async def test_a_tool_built_without_a_card_says_how_to_build_it(config):
    tool = A2AAgentTool(name="t", description="d", config=config)
    tool._func = tool._call_remote

    with pytest.raises(RuntimeError, match="from_card"):
        await tool.ainvoke(message="hi")


@pytest.mark.unit
@pytest.mark.a2a
async def test_call_remote_returns_last_event_content_until_final(monkeypatch, config):
    """The tool returns the *last* ev.content received before the final answer;
    nothing is concatenated."""
    monkeypatch.setattr(
        MODULE,
        "A2AClient",
        _fake_client(
            _replying(
                UpdateEvent(content="Hello "),
                UpdateEvent(content="Hello world"),
                FinalAnswerEvent(content="Hello world"),
                UpdateEvent(content="after the answer"),
            )
        ),
    )
    tool = await A2AAgentTool.connect(config)

    assert await tool.ainvoke(message="hi there") == "Hello world"


@pytest.mark.unit
@pytest.mark.a2a
async def test_call_remote_ignores_content_delta_events(monkeypatch, config):
    """ContentDeltaEvent.content is always empty (only .delta carries text), so
    deltas never replace the terminal event's text."""
    monkeypatch.setattr(
        MODULE,
        "A2AClient",
        _fake_client(
            _replying(
                ContentDeltaEvent(delta="Hel", stream_id="s1", is_first=True),
                ContentDeltaEvent(delta="lo", stream_id="s1"),
                FinalAnswerEvent(content="Hello", stream_id="s1"),
            )
        ),
    )
    tool = await A2AAgentTool.connect(config)

    assert await tool.ainvoke(message="hi there") == "Hello"


@pytest.mark.unit
@pytest.mark.a2a
async def test_call_remote_no_events_returns_empty_string(monkeypatch, config):
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client())
    tool = await A2AAgentTool.connect(config)

    assert await tool.ainvoke(message="hello") == ""


@pytest.mark.unit
@pytest.mark.a2a
async def test_call_remote_exceptions_bubble(monkeypatch, config):
    async def boom(message, **kwargs) -> AsyncIterator[BaseEvent]:
        raise RuntimeError("boom")
        yield

    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(boom))
    tool = await A2AAgentTool.connect(config)

    with pytest.raises(RuntimeError, match="boom"):
        await tool.ainvoke(message="hello")


@pytest.mark.unit
@pytest.mark.a2a
def test_describe_includes_all_skills():
    card = DummyAgentCard(
        description="base-desc", skills=[DummySkill("skill_a"), DummySkill("skill_b")]
    )

    description = _describe(card)

    assert description.startswith("base-desc")
    assert "skill_a" in description
    assert "skill_b" in description


@pytest.mark.unit
@pytest.mark.a2a
async def test_a2a_agent_tool_model_dump_openai_compatible(monkeypatch, config):
    card = DummyAgentCard(
        description="Remote description", skills=[DummySkill("skill_one")]
    )
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(card=card))
    tool = await A2AAgentTool.connect(config)

    spec = tool.model_dump()

    assert spec["type"] == "function"
    fn = spec["function"]
    assert fn["name"] == "remote-agent"
    assert "Remote description" in fn["description"]
    assert "skill_one" in fn["description"]
    params = fn["parameters"]
    assert params["type"] == "object"
    assert set(params["properties"]) == {"message"}
    message = params["properties"]["message"]
    assert message["type"] == "string"
    assert "Message to send to the agent" in message["description"]
    assert params["required"] == ["message"]


@pytest.mark.unit
@pytest.mark.a2a
def test_a2a_agent_tool_is_not_namespace(config):
    tool = A2AAgentTool.from_card(config, DummyAgentCard())
    assert tool.is_namespace is False


def _capturing(seen: dict) -> Send:
    async def send(message, **kwargs) -> AsyncIterator[BaseEvent]:
        seen["metadata"] = kwargs.get("request_metadata")
        yield FinalAnswerEvent(content="ok")

    return send


class _TenantContext(InvocationContext):
    tenant: str = ""
    tags: list[str] | None = None


@pytest.mark.unit
@pytest.mark.a2a
async def test_call_remote_forwards_nothing_to_an_untrusted_agent(monkeypatch, config):
    """An agent marked `trusted=False` (a third party) gets no metadata, however
    rich the context. Only the session id crosses, as `context_id`."""
    seen: dict = {}
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(_capturing(seen)))
    untrusted = config.model_copy(update={"trusted": False})
    tool = await A2AAgentTool.connect(untrusted)

    ctx = _TenantContext(session_id="s1", user_id="u-1", tenant="acme", tags=["x"])
    await tool.ainvoke(message="hi", ctx=ctx)

    assert seen["metadata"] is None


@pytest.mark.unit
@pytest.mark.a2a
async def test_call_remote_forwards_context_to_a_trusted_agent(monkeypatch, config):
    """For a trusted agent (the default), the caller's context crosses minus
    `session_id` (carried as `context_id`) and the per-callee settings."""
    seen: dict = {}
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(_capturing(seen)))
    tool = await A2AAgentTool.connect(config)

    ctx = _TenantContext(
        session_id="s1",
        user_id="u-1",
        tenant="acme",
        tags=["x"],
        llm_settings={"temperature": 0},
        workflow_settings={"max_steps": 3},
    )
    await tool.ainvoke(message="hi", ctx=ctx)

    assert seen["metadata"] == {"user_id": "u-1", "tenant": "acme", "tags": ["x"]}


@pytest.mark.unit
@pytest.mark.a2a
async def test_call_remote_without_context_sends_no_metadata(monkeypatch, config):
    seen: dict = {}
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(_capturing(seen)))
    tool = await A2AAgentTool.connect(config)

    await tool.ainvoke(message="hi", ctx=None)

    assert seen["metadata"] is None


def _clarifying(calls: list[dict]) -> Send:
    """A remote agent that asks a question on its first task, then answers."""

    async def send(message, **kwargs) -> AsyncIterator[BaseEvent]:
        calls.append(
            {
                "message": message,
                "context_id": kwargs.get("context_id"),
                "task_id": kwargs.get("task_id"),
                "refs": kwargs.get("reference_task_ids"),
            }
        )
        if len(calls) == 1:
            yield UpdateEvent(content="thinking")
            yield ClarificationNeededEvent(content="Which city?", task_id="t1")
            yield UpdateEvent(content="never read")
        else:
            yield FinalAnswerEvent(content=f"answer to {message}", task_id="t2")

    return send


@pytest.mark.unit
@pytest.mark.a2a
async def test_remote_clarification_is_a_tool_error_for_the_caller(monkeypatch, config):
    """A remote input-required fails the call with the question, as for a
    local subagent: the calling model answers it or asks the user."""
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(_clarifying([])))
    tool = await A2AAgentTool.connect(config)

    with pytest.raises(ToolError, match="needs more information: Which city"):
        await tool.ainvoke(message="weather?", ctx=None)


@pytest.mark.unit
@pytest.mark.a2a
async def test_answer_resumes_the_remote_task_once(monkeypatch, config):
    """The call after a clarification continues the task that asked (its
    `task_id`, as A2A specifies for `input-required`), so the remote agent
    resumes with its own history; the task is continued only once."""
    calls: list[dict] = []
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(_clarifying(calls)))
    tool = await A2AAgentTool.connect(config)

    token = current_session_id.set("s1")
    try:
        with pytest.raises(ToolError, match="Which city"):
            await tool.ainvoke(message="weather?", ctx=None)
        answer = await tool.ainvoke(message="Lugano", ctx=None)
        await tool.ainvoke(message="and tomorrow?", ctx=None)
    finally:
        current_session_id.reset(token)

    assert answer == "answer to Lugano"
    assert [c["task_id"] for c in calls] == [None, "t1", None]
    assert [c["refs"] for c in calls] == [None, None, None]
    assert {c["context_id"] for c in calls} == {"s1"}


@pytest.mark.unit
@pytest.mark.a2a
async def test_pending_remote_task_is_kept_per_session(monkeypatch, config):
    """The tool is shared by every session: a question asked in one session
    must not be resumed by a call from another."""
    calls: list[dict] = []
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(_clarifying(calls)))
    tool = await A2AAgentTool.connect(config)

    for session, message in [("s1", "weather?"), ("s2", "hello"), ("s1", "Lugano")]:
        token = current_session_id.set(session)
        try:
            with contextlib.suppress(ToolError):
                await tool.ainvoke(message=message, ctx=None)
        finally:
            current_session_id.reset(token)

    assert [(c["context_id"], c["task_id"]) for c in calls] == [
        ("s1", None),
        ("s2", None),
        ("s1", "t1"),
    ]


@pytest.mark.unit
@pytest.mark.a2a
async def test_pending_task_falls_back_to_the_ctx_session(monkeypatch, config):
    """Outside the A2A executor there is no ambient session: the caller's
    `ctx.session_id` scopes the waiting task, so two callers never share it."""
    calls: list[dict] = []
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(_clarifying(calls)))
    tool = await A2AAgentTool.connect(config)

    def ctx(session: str) -> InvocationContext:
        return InvocationContext(session_id=session)

    with pytest.raises(ToolError, match="Which city"):
        await tool.ainvoke(message="weather?", ctx=ctx("s1"))
    await tool.ainvoke(message="hello", ctx=ctx("s2"))
    await tool.ainvoke(message="Lugano", ctx=ctx("s1"))

    assert [(c["context_id"], c["task_id"]) for c in calls] == [
        ("s1", None),
        ("s2", None),
        ("s1", "t1"),
    ]


@pytest.mark.unit
@pytest.mark.a2a
async def test_no_session_keeps_no_pending_task(monkeypatch, config):
    """Without any session a waiting task could only be kept in one slot shared
    by every caller, so it is not kept: the next call starts a new task."""
    calls: list[dict] = []
    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(_clarifying(calls)))
    tool = await A2AAgentTool.connect(config)

    with pytest.raises(ToolError, match="Which city"):
        await tool.ainvoke(message="weather?", ctx=None)
    await tool.ainvoke(message="Lugano", ctx=None)

    assert [c["task_id"] for c in calls] == [None, None]


@pytest.mark.unit
@pytest.mark.a2a
async def test_pending_tasks_are_capped(monkeypatch, config):
    """Sessions that never answer do not grow the tool without bound: past the
    cap, the oldest waiting task is forgotten."""
    monkeypatch.setattr(MODULE, "_MAX_PENDING_TASKS", 2)

    async def always_asks(message, **kwargs) -> AsyncIterator[BaseEvent]:
        yield ClarificationNeededEvent(content="?", task_id=f"t-{message}")

    monkeypatch.setattr(MODULE, "A2AClient", _fake_client(always_asks))
    tool = await A2AAgentTool.connect(config)

    for session in ["s1", "s2", "s3"]:
        with pytest.raises(ToolError):
            await tool.ainvoke(
                message=session, ctx=InvocationContext(session_id=session)
            )

    assert tool._pending_tasks == {"s2": "t-s2", "s3": "t-s3"}


def _caused(error: Exception, cause: Exception) -> Exception:
    error.__cause__ = cause
    return error


def _resume_failing(calls: list[dict], error: Exception) -> Send:
    """Asks a question on the first call, fails the second with `error`
    (as `A2AClient` raises it), then answers."""

    async def send(message, **kwargs) -> AsyncIterator[BaseEvent]:
        calls.append({"message": message, "task_id": kwargs.get("task_id")})
        if len(calls) == 1:
            yield ClarificationNeededEvent(content="Which city?", task_id="t1")
        elif len(calls) == 2:
            raise AgentClientError(f"Agent client error: {error}") from error
        else:
            yield FinalAnswerEvent(content="sunny")

    return send


def _http_error(status: int) -> A2AClientError:
    request = httpx.Request("POST", "http://remote/")
    return _caused(
        A2AClientError(f"HTTP Error {status}"),
        httpx.HTTPStatusError(
            "error", request=request, response=httpx.Response(status, request=request)
        ),
    )


@pytest.mark.unit
@pytest.mark.a2a
@pytest.mark.parametrize(
    "error",
    [
        _http_error(503),
        _http_error(429),
        A2AClientError(
            "Invalid JSON-RPC response: it has neither 'result' nor 'error'"
        ),
        httpx.ConnectError("connection refused"),
        # What the SDK's HTTP transports raise for the same failure.
        _caused(
            A2AClientError("Network communication error: connection refused"),
            httpx.ConnectError("connection refused"),
        ),
    ],
)
async def test_failed_resume_keeps_the_pending_task(monkeypatch, config, error):
    """A resume that fails in transport keeps the waiting task, so the retry
    still continues it; it is cleared once a call succeeds."""
    calls: list[dict] = []
    monkeypatch.setattr(
        MODULE, "A2AClient", _fake_client(_resume_failing(calls, error))
    )
    tool = await A2AAgentTool.connect(config)
    ctx = InvocationContext(session_id="s1")

    with pytest.raises(ToolError, match="Which city"):
        await tool.ainvoke(message="weather?", ctx=ctx)
    with pytest.raises(AgentClientError):
        await tool.ainvoke(message="Lugano", ctx=ctx)
    await tool.ainvoke(message="Lugano", ctx=ctx)
    await tool.ainvoke(message="and tomorrow?", ctx=ctx)

    assert [c["task_id"] for c in calls] == [None, "t1", "t1", None]


@pytest.mark.unit
@pytest.mark.a2a
@pytest.mark.parametrize(
    "error",
    [
        TaskNotFoundError("Task t1 not found"),
        # An error code the SDK does not map, from the agent's JSON-RPC answer.
        A2AClientError("JSON-RPC Error -32099: task rejected"),
        _http_error(403),
    ],
)
async def test_rejected_resume_drops_the_pending_task(monkeypatch, config, error):
    """When the remote agent rejects the waiting task (e.g. it no longer
    exists), retrying it cannot work: the next call starts a new task."""
    calls: list[dict] = []
    monkeypatch.setattr(
        MODULE, "A2AClient", _fake_client(_resume_failing(calls, error))
    )
    tool = await A2AAgentTool.connect(config)
    ctx = InvocationContext(session_id="s1")

    with pytest.raises(ToolError, match="Which city"):
        await tool.ainvoke(message="weather?", ctx=ctx)
    with pytest.raises(AgentClientError):
        await tool.ainvoke(message="Lugano", ctx=ctx)
    await tool.ainvoke(message="Lugano", ctx=ctx)

    assert [c["task_id"] for c in calls] == [None, "t1", None]
