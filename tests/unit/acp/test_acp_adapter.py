from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from acp import RequestError
from acp.schema import (
    AllowedOutcome,
    AvailableCommandsUpdate,
    ClientCapabilities,
    ClientSessionCapabilities,
    EmbeddedResourceContentBlock,
    EnvVariable,
    FileSystemCapabilities,
    HttpHeader,
    HttpMcpServer,
    McpServerStdio,
    SessionUpdateTokenUsage,
    SseMcpServer,
    TextResourceContents,
    TokenUsageCapabilities,
)

from ant_ai.acp.server import ACPAdapter
from ant_ai.acp.server.commands import ACPCommand, ACPCommandContext
from ant_ai.acp.tools import acp_fs_read_file, request_permission
from ant_ai.agent import Agent, SubagentTool
from ant_ai.core.events import (
    ClarificationNeededEvent,
    FinalAnswerEvent,
    MaxStepsReachedEvent,
    ReasoningEvent,
    StartEvent,
    ToolCallingEvent,
    ToolResultEvent,
)
from ant_ai.core.message import (
    Message,
    ToolCall,
    ToolFunction,
)
from ant_ai.core.response import TokenUsage
from ant_ai.hooks.builtins import HistoryCompressionHook
from ant_ai.tools.builtins.planning_tool import PlanningTool
from ant_ai.tools.tool import tool
from ant_ai.workflow.workflow import END, START, Workflow
from tests.fakes import ScriptedLLM, answer, call
from tests.unit.acp.support import FakeClient, new_session, prompt


def _ask_call(call_id: str = "c1") -> ToolCall:
    return ToolCall(id=call_id, function=ToolFunction(name="ask", arguments="{}"))


def _summary(messages: list) -> list[tuple[str, str | None]]:
    return [(type(m).__name__, getattr(m, "content", None)) for m in messages]


@pytest.fixture
def mcp_loader(monkeypatch) -> AsyncMock:
    loader = AsyncMock(return_value=[])
    monkeypatch.setattr("ant_ai.tools.mcp_tools_from_url", loader)
    return loader


# --- initialize and session lifecycle ----------------------------------------


async def test_initialize_advertises_the_agent_and_its_capabilities(adapter):
    result = await adapter.initialize(protocol_version=1)

    caps = result.agent_capabilities
    assert result.protocol_version == 1
    assert result.agent_info.name == "TestAgent"
    assert caps.load_session is True
    assert (caps.mcp_capabilities.http, caps.mcp_capabilities.sse) == (True, True)
    sc = caps.session_capabilities
    assert None not in (sc.list, sc.delete, sc.fork, sc.resume, sc.close)


async def test_new_sessions_are_listed_and_loadable(adapter):
    first = await new_session(adapter, cwd="/a")
    second = await new_session(adapter, cwd="/b")

    listed = await adapter.list_sessions()

    assert first != second
    assert {(s.session_id, s.cwd) for s in listed.sessions} == {
        (first, "/a"),
        (second, "/b"),
    }
    assert all(s.updated_at for s in listed.sessions)
    assert await adapter.load_session(cwd="/tmp", session_id=first) is not None


def _assert_unknown_session(exc: pytest.ExceptionInfo, session_id: str) -> None:
    assert (exc.value.code, exc.value.data) == (-32002, {"sessionId": session_id})


@pytest.mark.parametrize("method", ["load_session", "resume_session", "fork_session"])
async def test_reopening_an_unknown_session_is_refused(adapter, method):
    with pytest.raises(RequestError) as exc:
        await getattr(adapter, method)(cwd="/tmp", session_id="unknown")

    _assert_unknown_session(exc, "unknown")
    assert (await adapter.list_sessions()).sessions == []


@pytest.mark.parametrize("preamble", ["", "Let me check."])
async def test_load_session_replays_the_conversation(
    adapter, workflow, client, preamble
):
    workflow.turns.append(
        [
            ToolCallingEvent(content=preamble, tool_calls=(_ask_call(),)),
            ToolResultEvent(content="42", tool_call_id="c1", name="ask"),
            FinalAnswerEvent(content="It is 42."),
        ]
    )
    sid = await new_session(adapter)
    await prompt(adapter, sid, "Look it up")
    client.updates.clear()

    await adapter.load_session(cwd="/tmp", session_id=sid)

    assert [type(u).__name__ for _, u in client.updates] == [
        "UserMessageChunk",
        "AgentMessageChunk",
        "ToolCallStart",
        "ToolCallProgress",
        "AgentMessageChunk",
    ]
    assert client.messages == [preamble, "It is 42."]


async def test_resume_session_does_not_replay(adapter, client):
    sid = await new_session(adapter)
    await prompt(adapter, sid, "hi")
    client.updates.clear()

    await adapter.resume_session(cwd="/b", session_id=sid)

    assert client.updates == []
    assert [s.cwd for s in (await adapter.list_sessions()).sessions] == ["/b"]


async def test_list_sessions_refuses_a_cursor_it_never_issued(adapter):
    with pytest.raises(RequestError) as exc:
        await adapter.list_sessions(cursor="page-2")

    assert exc.value.code == -32602


async def test_list_sessions_filters_by_cwd(adapter):
    in_a = await new_session(adapter, cwd="/a")
    await new_session(adapter, cwd="/b")

    listed = await adapter.list_sessions(cwd="/a")

    assert [s.session_id for s in listed.sessions] == [in_a]


async def test_load_session_takes_the_new_cwd_and_mcp_servers(adapter, mcp_loader):
    sid = await new_session(adapter, cwd="/a")
    srv = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])

    await adapter.load_session(cwd="/b", session_id=sid, mcp_servers=[srv])

    assert [s.cwd for s in (await adapter.list_sessions()).sessions] == ["/b"]
    mcp_loader.assert_awaited_once()


async def test_fork_loads_its_own_mcp_servers(adapter, mcp_loader):
    parent = await new_session(adapter)
    srv = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])

    await adapter.fork_session(session_id=parent, cwd="/tmp", mcp_servers=[srv])

    mcp_loader.assert_awaited_once()


@pytest.mark.parametrize("end", ["close_session", "delete_session"])
async def test_an_ended_session_is_forgotten(make_adapter, client, end):
    adapter = make_adapter(commands=[ACPCommand(name="cmd", description="d")])
    sid = await new_session(adapter)
    await prompt(adapter, sid, "hi")

    await getattr(adapter, end)(session_id=sid)

    assert (await adapter.list_sessions()).sessions == []
    with pytest.raises(RequestError):
        await adapter.load_session(cwd="/tmp", session_id=sid)
    with pytest.raises(RequestError):
        await prompt(adapter, sid, "hi again")


async def test_protocol_methods_without_behavior_answer_quietly(adapter):
    sid = await new_session(adapter)
    assert await adapter.resume_session(session_id=sid, cwd="/tmp") is not None
    assert await adapter.logout() is not None
    assert await adapter.authenticate(method_id="none") is None
    assert await adapter.set_session_mode(session_id="s", mode_id="default") is None
    assert (
        await adapter.set_config_option(config_id="c", session_id="s", value=True)
        is None
    )
    assert await adapter.cancel(session_id=sid) is None
    assert await adapter.ext_method("custom/method", {}) == {}
    assert await adapter.ext_notification("custom/notify", {}) is None


async def test_mcp_notifications_are_accepted_and_ignored(adapter):
    assert await adapter.notify_mcp("srv", "r1", "notifications/x") is None


@pytest.mark.parametrize(
    ("call_method", "method"),
    [
        (lambda a: a.list_providers(), "providers/list"),
        (lambda a: a.set_provider("p", "openai", "http://x"), "providers/set"),
        (lambda a: a.disable_provider("p"), "providers/disable"),
        (lambda a: a.auth_status(), "auth/status"),
        (lambda a: a.quota_status(), "quota/status"),
        (lambda a: a.archive_session("s"), "session/archive"),
        (lambda a: a.unarchive_session("s"), "session/unarchive"),
        (lambda a: a.session_status("s"), "session/status"),
        (lambda a: a.session_options("/tmp"), "session/options"),
        (lambda a: a.set_session_title("s", "t"), "session/set_title"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
async def test_unadvertised_requests_are_refused(adapter, call_method, method):
    with pytest.raises(RequestError) as exc:
        await call_method(adapter)

    assert exc.value.code == -32601
    assert exc.value.data == {"method": method}


# --- prompt turns -----------------------------------------------------------


async def test_prompt_streams_the_answer_and_ends_the_turn(adapter, workflow, client):
    workflow.turns.append([StartEvent(), FinalAnswerEvent(content="Hello!")])
    sid = await new_session(adapter)

    result = await prompt(adapter, sid, "Hi")

    assert result.stop_reason == "end_turn"
    assert [s for s, _ in client.updates] == [sid]
    assert client.messages == ["Hello!"]


async def test_prompt_reports_the_step_limit(adapter, workflow):
    workflow.turns.append(
        [ToolCallingEvent(tool_calls=(_ask_call(),)), MaxStepsReachedEvent()]
    )
    sid = await new_session(adapter)

    result = await prompt(adapter, sid, "Keep going")
    following = await prompt(adapter, sid, "Thanks")

    assert result.stop_reason == "max_turn_requests"
    assert following.stop_reason == "end_turn"


def _token_usage(client) -> list[dict]:
    return [
        u.usage.model_dump(exclude_none=True)
        for u in client.of_type(SessionUpdateTokenUsage)
    ]


TOKEN_USAGE_CLIENT = ClientCapabilities(
    session=ClientSessionCapabilities(token_usage=TokenUsageCapabilities())
)


def _two_calls() -> list:
    return [
        ToolCallingEvent(
            tool_calls=(_ask_call(), _ask_call("c2")),
            usage=TokenUsage(input_tokens=10, output_tokens=2),
        ),
        FinalAnswerEvent(
            content="Done.",
            usage=TokenUsage(
                input_tokens=19,
                output_tokens=3,
                cache_read_tokens=8,
                reasoning_tokens=1,
            ),
        ),
    ]


async def test_prompt_reports_usage_once_per_model_call(adapter, workflow, client):
    await adapter.initialize(protocol_version=1, client_capabilities=TOKEN_USAGE_CLIENT)
    workflow.turns.append(_two_calls())
    sid = await new_session(adapter)

    await prompt(adapter, sid, "Count the tokens")
    await prompt(adapter, sid, "Thanks")

    assert _token_usage(client) == [
        {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        {
            "input_tokens": 19,
            "output_tokens": 3,
            "total_tokens": 22,
            "cached_read_tokens": 8,
            "thought_tokens": 1,
        },
    ]


@pytest.mark.parametrize(
    "capabilities",
    [
        None,
        ClientCapabilities(),
        ClientCapabilities(session=ClientSessionCapabilities()),
    ],
    ids=["none", "no-session", "no-token-usage"],
)
async def test_usage_is_not_sent_to_a_client_that_does_not_advertise_it(
    adapter, workflow, client, capabilities
):
    await adapter.initialize(protocol_version=1, client_capabilities=capabilities)
    workflow.turns.append(_two_calls())
    sid = await new_session(adapter)

    await prompt(adapter, sid, "Count the tokens")

    assert _token_usage(client) == []


async def test_a_turn_with_tool_calls_is_kept_for_the_next_prompt(adapter, workflow):
    workflow.turns.append(
        [
            ToolCallingEvent(tool_calls=(_ask_call(),)),
            ToolResultEvent(content="42", tool_call_id="c1", name="ask"),
            FinalAnswerEvent(content="It is 42."),
        ]
    )
    sid = await new_session(adapter)

    await prompt(adapter, sid, "Look it up")
    await prompt(adapter, sid, "Thanks")

    assert _summary(workflow.seen[1]) == [
        ("Message", "Look it up"),
        ("ToolCallMessage", None),
        ("ToolCallResultMessage", "42"),
        ("Message", "It is 42."),
        ("Message", "Thanks"),
    ]


async def test_the_reasoning_of_a_turn_is_kept_for_the_next_prompt(adapter, workflow):
    workflow.turns.append(
        [
            ReasoningEvent(content="look it up"),
            ToolCallingEvent(tool_calls=(_ask_call(),)),
            ToolResultEvent(content="42", tool_call_id="c1", name="ask"),
            ReasoningEvent(content="found it"),
            FinalAnswerEvent(content="It is 42."),
        ]
    )
    sid = await new_session(adapter)

    await prompt(adapter, sid, "Look it up")
    await prompt(adapter, sid, "Thanks")

    assert [getattr(m, "reasoning", None) for m in workflow.seen[1]] == [
        None,
        "look it up",
        None,
        "found it",
        None,
    ]


async def test_clarification_question_survives_into_the_next_prompt(adapter, workflow):
    workflow.turns.append(
        [
            ToolCallingEvent(tool_calls=(_ask_call(),)),
            ToolResultEvent(content="Which one?", tool_call_id="c1", name="ask"),
            ClarificationNeededEvent(content="Which one?"),
        ]
    )
    sid = await new_session(adapter)

    await prompt(adapter, sid, "Open the config")
    await prompt(adapter, sid, "The second one")

    assert _summary(workflow.seen[1]) == [
        ("Message", "Open the config"),
        ("ToolCallMessage", None),
        ("ToolCallResultMessage", "Which one?"),
        ("Message", "The second one"),
    ]


async def test_prompt_includes_embedded_resource_text(adapter, workflow):
    sid = await new_session(adapter)
    resource = EmbeddedResourceContentBlock(
        type="resource",
        resource=TextResourceContents(uri="file:///foo.py", text="x = 1"),
    )

    await prompt(adapter, sid, "Look at this:", resource)

    assert (
        workflow.seen[0][-1].content == "Look at this:\n[File: file:///foo.py]\nx = 1"
    )


async def test_a_failing_turn_raises_and_is_not_remembered(adapter, workflow, client):
    async def failing(**_):
        yield FinalAnswerEvent(content="partial")
        raise RuntimeError("model down")

    workflow.turns.append(failing)
    sid = await new_session(adapter)

    with pytest.raises(RuntimeError, match="model down"):
        await prompt(adapter, sid, "first")
    await prompt(adapter, sid, "second")

    assert client.messages == ["partial", "ok"]
    assert _summary(workflow.seen[1]) == [("Message", "second")]


@pytest.mark.parametrize("text", ["hi", "/cmd"])
async def test_prompt_on_an_unknown_session_is_refused(make_adapter, client, text):
    adapter = make_adapter(commands=_code_command("cmd", AsyncMock(return_value="x")))

    with pytest.raises(RequestError) as exc:
        await prompt(adapter, "never-created", text)

    _assert_unknown_session(exc, "never-created")
    assert client.updates == []
    assert (await adapter.list_sessions()).sessions == []


async def test_without_a_client_the_turn_still_runs(make_adapter, workflow):
    adapter = make_adapter(connect=False)
    sid = await new_session(adapter)

    assert (await prompt(adapter, sid, "hi")).stop_reason == "end_turn"
    assert len(workflow.seen) == 1


# --- client capabilities, cwd and permissions reach the ACP tools -------------


@pytest.mark.parametrize(
    ("can_read", "expected"),
    [(True, "contents"), (False, "fs/read_text_file")],
    ids=["read-allowed", "read-missing"],
)
async def test_turn_tools_see_the_client_capabilities_and_session_cwd(
    adapter, workflow, client, can_read, expected
):
    client.files["/project/a.txt"] = "contents"

    async def read_turn(**_):
        try:
            text = await acp_fs_read_file("a.txt")
        except RuntimeError as exc:
            text = str(exc)
        yield FinalAnswerEvent(content=text)

    workflow.turns.append(read_turn)
    caps = ClientCapabilities(fs=FileSystemCapabilities(read_text_file=can_read))
    await adapter.initialize(protocol_version=1, client_capabilities=caps)
    sid = await new_session(adapter, cwd="/project")

    await prompt(adapter, sid, "read it")

    assert expected in client.messages[0]
    assert client.read_paths == (["/project/a.txt"] if can_read else [])


async def test_forked_session_resolves_paths_against_its_cwd(adapter, workflow, client):
    client.files["/fork/a.txt"] = "forked"

    async def read_turn(**_):
        yield FinalAnswerEvent(content=await acp_fs_read_file("a.txt"))

    workflow.turns.append(read_turn)
    caps = ClientCapabilities(fs=FileSystemCapabilities(read_text_file=True))
    await adapter.initialize(protocol_version=1, client_capabilities=caps)
    parent = await new_session(adapter, cwd="/project")
    forked = (await adapter.fork_session(session_id=parent, cwd="/fork")).session_id

    await prompt(adapter, forked, "read it")

    assert client.read_paths == ["/fork/a.txt"]


async def test_always_answers_are_kept_per_session_and_copied_on_fork(
    adapter, workflow, client
):
    async def asking_turn(**_):
        yield FinalAnswerEvent(content=await request_permission("run `pytest`"))

    workflow.turns.extend([asking_turn] * 3)
    client.permission_outcomes += [
        AllowedOutcome(outcome="selected", option_id="allow_always"),
        AllowedOutcome(outcome="selected", option_id="reject_once"),
    ]
    parent = await new_session(adapter)
    other = await new_session(adapter)

    await prompt(adapter, parent, "go")
    forked = (await adapter.fork_session(session_id=parent, cwd="/tmp")).session_id
    await prompt(adapter, forked, "go")
    await prompt(adapter, other, "go")

    assert client.messages == ["allow_always", "allow_always", "reject_once"]
    assert len(client.permission_requests) == 2


async def test_fork_copies_history_without_sharing_it(adapter, workflow):
    parent = await new_session(adapter)
    await prompt(adapter, parent, "first")
    forked = (await adapter.fork_session(session_id=parent, cwd="/tmp")).session_id

    await prompt(adapter, forked, "in fork")
    await prompt(adapter, parent, "in parent")

    assert forked != parent
    assert [m.content for m in workflow.seen[1]] == ["first", "ok", "in fork"]
    assert [m.content for m in workflow.seen[2]] == ["first", "ok", "in parent"]


# --- slash commands ---------------------------------------------------------


async def test_slash_commands_are_advertised_on_the_first_prompt_only(
    make_adapter, client
):
    adapter = make_adapter(commands=[ACPCommand(name="test-cmd", description="A")])
    sid = await new_session(adapter)

    await prompt(adapter, sid, "hi")
    await prompt(adapter, sid, "hi again")

    (advertised,) = client.of_type(AvailableCommandsUpdate)
    assert [c.name for c in advertised.available_commands] == ["test-cmd"]


def _code_command(name: str, handler) -> list[ACPCommand]:
    return [ACPCommand(name=name, description="d", kind="code", handler=handler)]


async def test_code_command_runs_its_handler_instead_of_a_model_turn(
    make_adapter, workflow, client
):
    seen: list[ACPCommandContext] = []

    async def handler(ctx: ACPCommandContext) -> str:
        seen.append(ctx)
        return "did the thing"

    adapter = make_adapter(commands=_code_command("do", handler))
    sid = await new_session(adapter, cwd="/project")

    result = await prompt(adapter, sid, "/do the thing now")

    assert result.stop_reason == "end_turn"
    assert workflow.seen == []
    assert (seen[0].args, seen[0].session_id, seen[0].cwd) == (
        "the thing now",
        sid,
        "/project",
    )
    assert client.messages == ["did the thing"]


async def test_code_command_can_rewrite_the_history(make_adapter, workflow):
    async def compact(ctx: ACPCommandContext) -> str:
        ctx.history[:] = [Message(role="user", content="compacted")]
        return "compacted"

    adapter = make_adapter(commands=_code_command("compact", compact))
    sid = await new_session(adapter)
    await prompt(adapter, sid, "old turn")

    await prompt(adapter, sid, "/compact")
    await prompt(adapter, sid, "next")

    assert [m.content for m in workflow.seen[-1]] == ["compacted", "next"]


async def test_code_command_can_replace_the_session_agent(make_adapter, workflow):
    replacement = MagicMock()

    async def swap(ctx: ACPCommandContext) -> str:
        ctx.replace_agent(replacement)
        return "swapped"

    adapter = make_adapter(commands=_code_command("swap", swap))
    sid = await new_session(adapter)

    await prompt(adapter, sid, "/swap")
    await prompt(adapter, sid, "hi")

    assert workflow.agents == [replacement]


async def test_a_replaced_agent_survives_new_mcp_servers(
    make_adapter, workflow, mcp_loader
):
    replacement = MagicMock()

    async def swap(ctx: ACPCommandContext) -> str:
        ctx.replace_agent(replacement)
        return "swapped"

    adapter = make_adapter(commands=_code_command("swap", swap))
    sid = await new_session(adapter)
    await prompt(adapter, sid, "/swap")
    http = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])

    await adapter.load_session(cwd="/tmp", session_id=sid, mcp_servers=[http])
    await prompt(adapter, sid, "hi")

    assert workflow.agents == [replacement]


async def test_code_command_failure_is_reported_without_details(make_adapter, client):
    async def boom(ctx: ACPCommandContext) -> str:
        raise RuntimeError("secret path /etc/foo")

    adapter = make_adapter(commands=_code_command("boom", boom))
    sid = await new_session(adapter)

    result = await prompt(adapter, sid, "/boom")

    assert result.stop_reason == "end_turn"
    assert client.messages == ["/boom failed - see server logs."]


@pytest.mark.parametrize(
    ("text", "model_sees"),
    [
        ("/plan ship the feature", "PLAN:\nship the feature"),
        ("/unknown do stuff", "/unknown do stuff"),
    ],
    ids=["prompt-command-expands", "unknown-command-passes-through"],
)
async def test_prompt_text_reaching_the_model(make_adapter, workflow, text, model_sees):
    plan = ACPCommand(
        name="plan", description="d", kind="prompt", template="PLAN:\n{args}"
    )
    adapter = make_adapter(commands=[plan])
    sid = await new_session(adapter)

    await prompt(adapter, sid, text)

    assert workflow.seen[0][-1].content == model_sees


# --- per-session MCP servers -------------------------------------------------


@pytest.mark.parametrize(
    ("server", "expected_call"),
    [
        (
            HttpMcpServer(
                type="http",
                name="m",
                url="http://x/mcp",
                headers=[HttpHeader(name="Authorization", value="Bearer t")],
            ),
            (("http://x/mcp",), {"headers": {"Authorization": "Bearer t"}}),
        ),
        (
            HttpMcpServer(
                type="http",
                name="m",
                url="http://x/mcp",
                headers=[
                    HttpHeader(name="Cookie", value="a=1"),
                    HttpHeader(name="Cookie", value="b=2"),
                ],
            ),
            (("http://x/mcp",), {"headers": {"Cookie": "a=1; b=2"}}),
        ),
        (
            SseMcpServer(
                type="sse",
                name="m",
                url="http://x/sse",
                headers=[HttpHeader(name="Authorization", value="Bearer t")],
            ),
            (
                ("http://x/sse",),
                {"headers": {"Authorization": "Bearer t"}, "transport": "sse"},
            ),
        ),
    ],
    ids=["http", "http-repeated-header", "sse"],
)
async def test_mcp_servers_are_loaded_with_their_transport(
    adapter, mcp_loader, server, expected_call
):
    await adapter.new_session(cwd="/tmp", mcp_servers=[server])

    args, kwargs = expected_call
    mcp_loader.assert_awaited_once_with(*args, **kwargs)


class FakeStdioServer:
    def __init__(self, command, args=None, *, env=None, cwd=None) -> None:
        self.spawned = (command, args, env, cwd)
        self.open = AsyncMock(return_value=[])
        self.close = AsyncMock()


@pytest.fixture
def stdio_servers(monkeypatch) -> list[FakeStdioServer]:
    started: list[FakeStdioServer] = []

    def spawn(*args, **kwargs) -> FakeStdioServer:
        started.append(FakeStdioServer(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr("ant_ai.tools.MCPStdioServer", spawn)
    return started


def _stdio(command: str = "run") -> McpServerStdio:
    return McpServerStdio(
        type="stdio",
        name="m",
        command=command,
        args=["--flag"],
        env=[EnvVariable(name="TOKEN", value="t")],
    )


async def test_stdio_mcp_server_runs_in_the_session_cwd(adapter, stdio_servers):
    await new_session(adapter, cwd="/project", mcp_servers=[_stdio()])

    [server] = stdio_servers
    assert server.spawned == ("run", ["--flag"], {"TOKEN": "t"}, "/project")
    server.open.assert_awaited_once()


async def test_stdio_servers_stop_when_no_session_uses_them(adapter, stdio_servers):
    parent = await new_session(adapter, mcp_servers=[_stdio()])
    forked = (await adapter.fork_session(session_id=parent, cwd="/tmp")).session_id
    [server] = stdio_servers

    await adapter.close_session(session_id=parent)
    server.close.assert_not_awaited()

    await adapter.delete_session(session_id=forked)
    server.close.assert_awaited_once()


async def test_reloading_with_new_servers_stops_the_old_ones(adapter, stdio_servers):
    sid = await new_session(adapter, mcp_servers=[_stdio("old")])

    await adapter.load_session(cwd="/tmp", session_id=sid, mcp_servers=[_stdio("new")])

    old, new = stdio_servers
    old.close.assert_awaited_once()
    new.close.assert_not_awaited()


async def test_an_empty_server_list_stops_the_old_servers(adapter, stdio_servers):
    sid = await new_session(adapter, mcp_servers=[_stdio()])
    [server] = stdio_servers

    await adapter.resume_session(cwd="/tmp", session_id=sid)
    server.close.assert_not_awaited()

    await adapter.load_session(cwd="/tmp", session_id=sid, mcp_servers=[])
    server.close.assert_awaited_once()


async def test_a_session_closed_while_its_servers_load_stays_closed(
    adapter, mcp_loader, stdio_servers
):
    sid = await new_session(adapter)
    loading, release = asyncio.Event(), asyncio.Event()

    async def slow_load(*args, **kwargs):
        loading.set()
        await release.wait()
        return []

    mcp_loader.side_effect = slow_load
    http = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])
    load = asyncio.create_task(
        adapter.load_session(cwd="/b", session_id=sid, mcp_servers=[_stdio(), http])
    )
    await asyncio.wait_for(loading.wait(), 1)
    await adapter.close_session(session_id=sid)
    release.set()

    with pytest.raises(RequestError) as exc:
        await load
    _assert_unknown_session(exc, sid)
    stdio_servers[0].close.assert_awaited_once()
    assert (await adapter.list_sessions()).sessions == []


async def test_a_failed_new_session_stops_the_stdio_servers_it_started(
    adapter, mcp_loader, stdio_servers
):
    mcp_loader.side_effect = ConnectionError("mcp server down")
    http = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])

    with pytest.raises(ConnectionError):
        await adapter.new_session(cwd="/tmp", mcp_servers=[_stdio(), http])

    stdio_servers[0].close.assert_awaited_once()
    assert (await adapter.list_sessions()).sessions == []


async def test_new_session_fails_when_an_mcp_server_cannot_be_loaded(
    adapter, mcp_loader
):
    mcp_loader.side_effect = ConnectionError("mcp server down")
    srv = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])

    with pytest.raises(ConnectionError, match="mcp server down"):
        await adapter.new_session(cwd="/tmp", mcp_servers=[srv])
    assert (await adapter.list_sessions()).sessions == []


@tool
def base_tool(x: str) -> str:
    """Base tool."""
    return f"base {x}"


@tool
def runtime_tool(x: str) -> str:
    """Tool added after the agent was built."""
    return f"runtime {x}"


@tool
def mcp_tool(x: str) -> str:
    """Tool served by the MCP server."""
    return f"mcp {x}"


async def _run_agent(agent, state, ctx):
    async for event in agent.stream(state, ctx=ctx):
        yield event
    yield state


def _agent_workflow() -> Workflow:
    wf = Workflow()
    wf.add_node("run", _run_agent)
    wf.add_edge(START, "run")
    wf.add_edge("run", END)
    return wf


@pytest.mark.parametrize(
    ("built_with", "added", "session_tools"),
    [
        ([base_tool], [], ["base_tool", "mcp_tool"]),
        ([], [runtime_tool], ["mcp_tool", "runtime_tool"]),
    ],
    ids=["constructor-tools", "add_tool-tools"],
)
async def test_mcp_tools_are_offered_to_the_model_in_that_session_only(
    mcp_loader, built_with, added, session_tools
):
    mcp_loader.return_value = [mcp_tool]
    llm = ScriptedLLM(call("mcp_tool", {"x": "ok"}), "done", "plain")
    agent = Agent(name="a", system_prompt="s", llm=llm, tools=built_with)
    for t in added:
        agent.add_tool(t)
    adapter = ACPAdapter(agent=agent, workflow=_agent_workflow())
    adapter.on_connect(FakeClient())
    srv = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])
    with_mcp = await new_session(adapter, mcp_servers=[srv])
    without = await new_session(adapter)

    await prompt(adapter, with_mcp, "use it")
    await prompt(adapter, without, "hi")

    assert llm.requests[0].tool_names == session_tools
    assert llm.requests[1].contents[-1] == "mcp ok"
    assert llm.requests[2].tool_names == sorted(set(session_tools) - {"mcp_tool"})


@pytest.mark.parametrize("private", ["subagent", "PlanningTool_write_todos"])
async def test_subagents_get_the_mcp_tools_but_not_the_private_ones(
    mcp_loader, private
):
    def spawn(name: str, call_id: str):
        task = {"name": "s", "task": "t", "tools": [name]}
        return call("subagent", task, call_id)

    mcp_loader.return_value = [mcp_tool]
    llm = ScriptedLLM(spawn(private, "c1"), spawn("mcp_tool", "c2"), "sub", "done")
    agent = Agent(name="a", system_prompt="s", llm=llm)
    agent.add_tool(SubagentTool())
    agent.add_tool(PlanningTool(agent="a"))
    adapter = ACPAdapter(agent=agent, workflow=_agent_workflow())
    adapter.on_connect(FakeClient())
    srv = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])
    sid = await new_session(adapter, mcp_servers=[srv])

    await prompt(adapter, sid, "go")

    refused = f"ERROR: unknown tool '{private}': choose from mcp_tool"
    assert llm.requests[1].contents[-1] == refused
    assert llm.requests[2].tool_names == ["mcp_tool"]
    assert llm.requests[3].contents[-1] == "sub"


# --- context usage ----------------------------------------------------------


def _reported(reply, tokens: int):
    reply = answer(reply) if isinstance(reply, str) else reply
    usage = TokenUsage(input_tokens=tokens, output_tokens=1)
    return reply.model_copy(update={"usage": usage})


def _compressing_adapter(
    *replies, llm: ScriptedLLM | None = None, **options
) -> tuple[ACPAdapter, ScriptedLLM]:
    """An adapter whose agent compresses from 500 tokens, and its summariser."""
    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    hook = HistoryCompressionHook(
        llm=summariser, max_token_ratio=0.5, context_window=1_000, keep_last=1
    )
    agent = Agent(
        name="a",
        system_prompt="s",
        llm=llm or ScriptedLLM(*replies),
        tools=[base_tool],
        hooks=[hook],
    )
    adapter = ACPAdapter(agent=agent, workflow=_agent_workflow(), **options)
    adapter.on_connect(FakeClient())
    return adapter, summariser


@pytest.mark.parametrize("fork", [False, True])
@pytest.mark.parametrize(
    "turn",
    [
        [_reported("a", 600)],
        [_reported(call("base_tool", {"x": "1"}), 100), _reported("a", 600)],
    ],
    ids=["answer", "tool-call"],
)
async def test_the_reported_tokens_of_a_session_reach_its_next_turn(
    mcp_loader, turn, fork
):
    adapter, summariser = _compressing_adapter(*turn, "b", "c")
    sid = await new_session(adapter)
    other = await new_session(adapter)
    await prompt(adapter, sid, "q" * 400)

    await prompt(adapter, other, "q2")
    assert not summariser.requests

    # New tools build the agent of the session again.
    mcp_loader.return_value = [mcp_tool]
    srv = HttpMcpServer(type="http", name="m", url="http://x/mcp", headers=[])
    if fork:
        forked = await adapter.fork_session(session_id=sid, cwd="/tmp")
        sid = forked.session_id
    else:
        await adapter.load_session(session_id=sid, cwd="/tmp", mcp_servers=[srv])
    await prompt(adapter, sid, "q2")
    assert len(summariser.requests) == 1


async def _compressed_session(*replies, **options):
    """A session compressed in the middle of its first turn, and its two LLMs."""
    llm = ScriptedLLM(
        _reported(call("base_tool", {"x": "1"}, "c1"), 100),
        _reported(call("base_tool", {"x": "2"}, "c2"), 600),
        _reported("a", 100),
        *replies,
    )
    adapter, summariser = _compressing_adapter(llm=llm, **options)
    sid = await new_session(adapter)
    await prompt(adapter, sid, "q" * 400)
    assert len(summariser.requests) == 1
    return adapter, sid, llm, summariser


@pytest.mark.parametrize("fork", [False, True])
async def test_what_a_turn_compressed_stays_compressed_in_the_next(fork):
    adapter, sid, llm, summariser = await _compressed_session("b", "c")
    if fork:
        forked = await adapter.fork_session(session_id=sid, cwd="/tmp")
        sid = forked.session_id
    await prompt(adapter, sid, "q2")
    await prompt(adapter, sid, "q3")

    assert len(summariser.requests) == 1
    before, _, after = llm.seen[-3:]
    assert "SUMMARY" in before[1].content
    assert after[: len(before)] == before
    assert [m.content for m in after[len(before) :]] == ["a", "q2", "b", "q3"]


async def test_a_compressed_session_is_replayed_in_full():
    adapter, sid, _, _ = await _compressed_session("b")
    await prompt(adapter, sid, "q2")
    client = FakeClient()
    adapter.on_connect(client)

    await adapter.load_session(cwd="/tmp", session_id=sid)

    kinds = [type(u).__name__ for _, u in client.updates]
    assert (kinds.count("UserMessageChunk"), kinds.count("ToolCallStart")) == (2, 2)
    assert [text for text in client.messages if text] == ["a", "b"]


def _replace(history: list) -> None:
    history[:] = [Message(role="user", content="edited")]


def _edit_in_place(history: list) -> None:
    del history[1:]
    history[0].content = "edited"


def _redact(history: list) -> None:
    for message in history:
        message.content = "edited"


@pytest.mark.parametrize("edit", [_replace, _edit_in_place, _redact])
async def test_the_model_sees_what_a_command_makes_of_a_compressed_history(edit):
    async def handler(ctx: ACPCommandContext) -> None:
        assert len(ctx.history) == 6
        edit(ctx.history)

    adapter, sid, llm, summariser = await _compressed_session(
        "b", commands=_code_command("edit", handler)
    )
    await prompt(adapter, sid, "/edit")
    await prompt(adapter, sid, "q2")

    assert set(llm.requests[-1].contents) == {"s", "edited", "q2"}
    assert len(summariser.requests) == 1


async def test_a_prompt_sent_while_a_command_edits_sees_the_edited_history():
    edited, resume = asyncio.Event(), asyncio.Event()

    async def handler(ctx: ACPCommandContext) -> None:
        _replace(ctx.history)
        edited.set()
        await resume.wait()

    adapter, sid, llm, _ = await _compressed_session(
        "b", commands=_code_command("edit", handler)
    )
    command = asyncio.create_task(prompt(adapter, sid, "/edit"))
    await asyncio.wait_for(edited.wait(), 1)
    await prompt(adapter, sid, "q2")
    resume.set()
    await asyncio.wait_for(command, 1)

    assert llm.requests[-1].contents == ["s", "edited", "q2"]


async def test_a_command_that_only_reads_the_history_keeps_a_summary_made_meanwhile():
    started, resume = asyncio.Event(), asyncio.Event()

    async def handler(ctx: ACPCommandContext) -> None:
        started.set()
        await resume.wait()

    llm = ScriptedLLM(
        _reported(call("base_tool", {"x": "1"}, "c1"), 600), _reported("a", 100), "b"
    )
    adapter, _ = _compressing_adapter(llm=llm, commands=_code_command("read", handler))
    sid = await new_session(adapter)
    command = asyncio.create_task(prompt(adapter, sid, "/read"))
    await asyncio.wait_for(started.wait(), 1)
    await prompt(adapter, sid, "q" * 400)
    resume.set()
    await asyncio.wait_for(command, 1)
    await prompt(adapter, sid, "q2")

    assert "SUMMARY" in llm.requests[-1].contents[1]


async def test_a_history_edited_during_a_turn_is_not_replaced_by_its_summary():
    async def edit(ctx: ACPCommandContext) -> None:
        for message in ctx.history:
            message.content = "edited"

    started, edited = asyncio.Event(), asyncio.Event()
    replies = [
        _reported("a", 100),
        _reported(call("base_tool", {"x": "1"}, "c1"), 600),
        _reported("b", 100),
        "c",
    ]

    async def respond(request):
        if len(replies) == 2:
            started.set()
            await edited.wait()
        return replies.pop(0)

    llm = ScriptedLLM(respond=respond)
    adapter, _ = _compressing_adapter(llm=llm, commands=_code_command("edit", edit))
    sid = await new_session(adapter)
    await prompt(adapter, sid, "secret" * 100)

    turn = asyncio.create_task(prompt(adapter, sid, "q2"))
    await asyncio.wait_for(started.wait(), 1)
    await prompt(adapter, sid, "/edit")
    edited.set()
    await asyncio.wait_for(turn, 1)
    await prompt(adapter, sid, "q3")

    assert llm.requests[-1].contents[1:4] == ["edited", "edited", "q2"]


async def test_a_cancelled_command_keeps_what_it_changed_in_a_compressed_history():
    started = asyncio.Event()

    async def redact(ctx: ACPCommandContext) -> None:
        _redact(ctx.history)
        started.set()
        await asyncio.Event().wait()

    adapter, sid, llm, _ = await _compressed_session(
        "b", commands=_code_command("redact", redact)
    )
    command = asyncio.create_task(prompt(adapter, sid, "/redact"))
    await asyncio.wait_for(started.wait(), 1)
    await adapter.cancel(session_id=sid)
    assert (await asyncio.wait_for(command, 1)).stop_reason == "cancelled"
    await prompt(adapter, sid, "q2")

    assert set(llm.requests[-1].contents) == {"s", "edited", "q2"}


async def test_a_turn_between_two_overlapping_commands_is_kept():
    started, finish = asyncio.Event(), asyncio.Event()

    async def edit(ctx: ACPCommandContext) -> None:
        if ctx.args == "slow":
            started.set()
            await finish.wait()
        ctx.history[0].content = f"edited {ctx.args}"

    llm = ScriptedLLM("a", "b", "c")
    adapter, _ = _compressing_adapter(llm=llm, commands=_code_command("edit", edit))
    sid = await new_session(adapter)
    await prompt(adapter, sid, "q1")

    slow = asyncio.create_task(prompt(adapter, sid, "/edit slow"))
    await asyncio.wait_for(started.wait(), 1)
    await prompt(adapter, sid, "/edit fast")
    await prompt(adapter, sid, "q2")
    finish.set()
    await asyncio.wait_for(slow, 1)
    await prompt(adapter, sid, "q3")

    assert llm.requests[-1].contents == ["s", "edited slow", "a", "q2", "b", "q3"]


async def test_the_reported_tokens_of_a_rewritten_history_are_dropped():
    async def compact(ctx: ACPCommandContext) -> str:
        ctx.history[:] = [Message(role="user", content="r" * 400)]
        return "compacted"

    adapter, summariser = _compressing_adapter(
        _reported("a", 600), "b", commands=_code_command("compact", compact)
    )
    sid = await new_session(adapter)
    await prompt(adapter, sid, "q" * 400)

    # As long as the old question, so its size does not tell them apart.
    await prompt(adapter, sid, "/compact")
    await prompt(adapter, sid, "q2")

    assert not summariser.requests


# --- cancel -----------------------------------------------------------------


def _endless_turn(started: asyncio.Event):
    async def turn(**_):
        yield StartEvent()
        started.set()
        await asyncio.Event().wait()
        yield FinalAnswerEvent(content="never")

    return turn


async def test_cancel_stops_the_running_prompt(adapter, workflow):
    started = asyncio.Event()
    workflow.turns.append(_endless_turn(started))
    sid = await new_session(adapter)

    turn = asyncio.create_task(prompt(adapter, sid, "Hi"))
    await asyncio.wait_for(started.wait(), 1)
    await adapter.cancel(session_id=sid)

    result = await asyncio.wait_for(turn, 1)
    assert result.stop_reason == "cancelled"


async def test_cancel_while_sending_an_update_keeps_its_usage(
    adapter, workflow, client, monkeypatch
):
    sending = asyncio.Event()
    record = client.session_update

    async def slow_update(session_id, update, **_):
        if isinstance(update, SessionUpdateTokenUsage):
            return await record(session_id, update)
        sending.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(client, "session_update", slow_update)
    await adapter.initialize(protocol_version=1, client_capabilities=TOKEN_USAGE_CLIENT)
    workflow.turns.append(
        [
            ToolCallingEvent(
                tool_calls=(_ask_call(),),
                usage=TokenUsage(input_tokens=13, output_tokens=2),
            )
        ]
    )
    sid = await new_session(adapter)

    turn = asyncio.create_task(prompt(adapter, sid, "Hi"))
    await asyncio.wait_for(sending.wait(), 1)
    await adapter.cancel(session_id=sid)

    result = await asyncio.wait_for(turn, 1)
    assert result.stop_reason == "cancelled"
    assert _token_usage(client) == [
        {"input_tokens": 13, "output_tokens": 2, "total_tokens": 15}
    ]


@pytest.mark.parametrize("end", ["close_session", "delete_session"])
async def test_ending_a_session_stops_its_running_prompt(adapter, workflow, end):
    started = asyncio.Event()
    workflow.turns.append(_endless_turn(started))
    sid = await new_session(adapter)

    turn = asyncio.create_task(prompt(adapter, sid, "Hi"))
    await asyncio.wait_for(started.wait(), 1)
    await getattr(adapter, end)(session_id=sid)

    assert (await asyncio.wait_for(turn, 1)).stop_reason == "cancelled"


@pytest.mark.parametrize("end", ["close_session", "delete_session"])
async def test_ending_a_session_stops_its_running_code_command(make_adapter, end):
    started = asyncio.Event()

    async def endless(ctx: ACPCommandContext) -> str:
        started.set()
        await asyncio.Event().wait()
        return "never"

    adapter = make_adapter(commands=_code_command("wait", endless))
    sid = await new_session(adapter)

    turn = asyncio.create_task(prompt(adapter, sid, "/wait"))
    await asyncio.wait_for(started.wait(), 1)
    await getattr(adapter, end)(session_id=sid)

    assert (await asyncio.wait_for(turn, 1)).stop_reason == "cancelled"


async def test_cancelling_the_prompt_itself_is_not_swallowed(adapter, workflow):
    started = asyncio.Event()
    workflow.turns.append(_endless_turn(started))
    sid = await new_session(adapter)

    turn = asyncio.create_task(prompt(adapter, sid, "Hi"))
    await asyncio.wait_for(started.wait(), 1)
    turn.cancel()

    with pytest.raises(asyncio.CancelledError):
        await turn


async def test_a_finished_prompt_does_not_unregister_a_later_one(adapter, workflow):
    release_first = asyncio.Event()
    second_started = asyncio.Event()

    async def first_turn(**_):
        yield StartEvent()
        await release_first.wait()
        yield FinalAnswerEvent(content="first")

    workflow.turns += [first_turn, _endless_turn(second_started)]
    sid = await new_session(adapter)

    first = asyncio.create_task(prompt(adapter, sid, "Hi"))
    await asyncio.sleep(0)
    second = asyncio.create_task(prompt(adapter, sid, "Hi"))
    await asyncio.wait_for(second_started.wait(), 1)
    release_first.set()
    await asyncio.wait_for(first, 1)
    await adapter.cancel(session_id=sid)

    assert (await asyncio.wait_for(second, 1)).stop_reason == "cancelled"
