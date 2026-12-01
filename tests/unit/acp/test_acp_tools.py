from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from acp.schema import (
    AgentPlanUpdate,
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    EnvVariable,
    FileSystemCapabilities,
    ReadTextFileResponse,
    RequestPermissionResponse,
    TerminalOutputResponse,
    WaitForTerminalExitResponse,
)

from ant_ai.acp.tools import (
    _acp_capabilities,
    _acp_client,
    _acp_cwd,
    _acp_permissions,
    _acp_session_id,
    acp_fs_read_file,
    acp_fs_write_file,
    acp_get_cwd,
    acp_list_directory,
    acp_send_plan,
    acp_terminal_run,
    request_permission,
)
from ant_ai.core.message import ToolCall, ToolCallMessage, ToolFunction
from ant_ai.core.types import State
from ant_ai.steps.tool_step import ToolStep
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import current_tool_call, tool


def _caps(*, read=True, write=True, terminal=True) -> ClientCapabilities:
    return ClientCapabilities(
        fs=FileSystemCapabilities(read_text_file=read, write_text_file=write),
        terminal=terminal,
    )


@pytest.fixture
def acp_turn():
    """Enter an ACP prompt turn, as the adapter does.

    Each async test runs in its own task, so the context is dropped with it.
    """

    def enter(client=None, *, caps=None, cwd=None, permissions=None, call_id=None):
        client = client or MagicMock()
        _acp_client.set(client)
        _acp_session_id.set("sess-1")
        _acp_capabilities.set(caps or _caps())
        _acp_cwd.set(cwd)
        if permissions is not None:
            _acp_permissions.set(permissions)
        if call_id is not None:
            current_tool_call.set(
                ToolCall(id=call_id, function=ToolFunction(name="run", arguments="{}"))
            )
        return client

    return enter


@pytest.mark.parametrize(
    "use",
    [
        lambda: acp_fs_read_file("/tmp/foo.txt"),
        lambda: acp_terminal_run("ls"),
        lambda: acp_send_plan(
            [{"content": "x", "priority": "low", "status": "pending"}]
        ),
        lambda: acp_get_cwd(),
        lambda: request_permission("edit a.py"),
    ],
    ids=["fs", "terminal", "plan", "cwd", "permission"],
)
async def test_tools_refuse_to_run_outside_a_prompt_turn(use):
    with pytest.raises(RuntimeError, match="Not running inside an ACP prompt turn"):
        await use()


@pytest.mark.parametrize(
    ("caps", "use", "capability"),
    [
        (_caps(read=False), lambda: acp_fs_read_file("/a"), "fs/read_text_file"),
        (
            _caps(write=False),
            lambda: acp_fs_write_file("/a", "x"),
            "fs/write_text_file",
        ),
        (_caps(terminal=False), lambda: acp_terminal_run("ls"), "terminal"),
    ],
    ids=["read", "write", "terminal"],
)
async def test_tools_refuse_what_the_client_did_not_advertise(
    acp_turn, caps, use, capability
):
    acp_turn(caps=caps)
    with pytest.raises(RuntimeError, match=capability):
        await use()


# --- filesystem -------------------------------------------------------------


@pytest.mark.parametrize(
    ("cwd", "path", "window", "sent_path"),
    [
        ("/proj", "/etc/hosts", {}, "/etc/hosts"),
        ("/proj", "README.md", {}, "/proj/README.md"),
        ("/proj", "src/main.py", {}, "/proj/src/main.py"),
        ("/proj", "file.py", {"line": 10, "limit": 5}, "/proj/file.py"),
        ("IDeA", "README.md", {}, "IDeA/README.md"),
        (None, "README.md", {}, "README.md"),
    ],
    ids=["absolute", "relative", "nested", "line-limit", "relative-cwd", "no-cwd"],
)
async def test_read_file_sends_the_resolved_path(
    acp_turn, cwd, path, window, sent_path
):
    client = acp_turn(cwd=cwd)
    client.read_text_file = AsyncMock(return_value=ReadTextFileResponse(content="hi"))

    assert await acp_fs_read_file(path, **window) == "hi"
    client.read_text_file.assert_awaited_once_with(
        path=sent_path,
        session_id="sess-1",
        line=window.get("line"),
        limit=window.get("limit"),
    )


async def test_write_file_sends_the_resolved_path(acp_turn):
    client = acp_turn(cwd="/proj")
    client.write_text_file = AsyncMock(return_value=None)

    await acp_fs_write_file("output.txt", "hello")

    client.write_text_file.assert_awaited_once_with(
        path="/proj/output.txt", content="hello", session_id="sess-1"
    )


@pytest.mark.parametrize(
    ("method", "use", "error"),
    [
        (
            "read_text_file",
            lambda: acp_fs_read_file("/a"),
            RuntimeError("file is gone"),
        ),
        (
            "write_text_file",
            lambda: acp_fs_write_file("/a", "x"),
            PermissionError("ro"),
        ),
    ],
    ids=["read", "write"],
)
async def test_client_file_errors_reach_the_caller(acp_turn, method, use, error):
    client = acp_turn()
    setattr(client, method, AsyncMock(side_effect=error))
    with pytest.raises(type(error), match=str(error)):
        await use()


async def test_get_cwd_returns_the_session_cwd(acp_turn):
    acp_turn(cwd="/Users/alice/project")
    assert await acp_get_cwd() == "/Users/alice/project"


@pytest.fixture
def project(tmp_path):
    (tmp_path / "README.md").write_text("hello")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("")
    return tmp_path


@pytest.mark.parametrize(
    ("path", "listing"),
    [
        (None, "README.md\nsrc/"),
        ("src", "main.py"),
        ("<abs>/src", "main.py"),
    ],
    ids=["cwd", "relative", "absolute"],
)
async def test_list_directory(acp_turn, project, path, listing):
    acp_turn(cwd=str(project))
    if path:
        path = path.replace("<abs>", str(project))
    assert await acp_list_directory(path) == listing


async def test_list_directory_of_an_empty_dir(acp_turn, tmp_path):
    acp_turn(cwd=str(tmp_path))
    assert await acp_list_directory() == "(empty directory)"


@pytest.mark.parametrize(
    ("path", "error"),
    [("does_not_exist", FileNotFoundError), ("README.md", NotADirectoryError)],
    ids=["missing", "file"],
)
async def test_list_directory_errors(acp_turn, project, path, error):
    acp_turn(cwd=str(project))
    with pytest.raises(error):
        await acp_list_directory(path)


# --- terminal ---------------------------------------------------------------


def _terminal_client(acp_turn, *, wait=None, output="ls output") -> MagicMock:
    client = acp_turn()
    client.create_terminal = AsyncMock(return_value=MagicMock(terminal_id="term-1"))
    client.wait_for_terminal_exit = AsyncMock(
        side_effect=wait,
        return_value=WaitForTerminalExitResponse(exit_code=0, signal=None),
    )
    client.terminal_output = AsyncMock(
        return_value=TerminalOutputResponse(output=output, truncated=False)
    )
    client.kill_terminal = AsyncMock(return_value=None)
    client.release_terminal = AsyncMock(return_value=None)
    return client


async def test_terminal_run_returns_the_output_and_releases(acp_turn):
    client = _terminal_client(acp_turn)

    result = await acp_terminal_run(
        "ls", args=["-la"], cwd="/tmp", env=[{"name": "A", "value": "1"}]
    )

    assert result == "ls output"
    client.create_terminal.assert_awaited_once_with(
        command="ls",
        session_id="sess-1",
        args=["-la"],
        cwd="/tmp",
        env=[EnvVariable(name="A", value="1")],
        output_byte_limit=None,
    )
    client.kill_terminal.assert_not_awaited()
    client.release_terminal.assert_awaited_once_with(
        session_id="sess-1", terminal_id="term-1"
    )


async def test_terminal_run_kills_on_timeout(acp_turn):
    async def hang(**_):
        await asyncio.sleep(9999)

    client = _terminal_client(acp_turn, wait=hang, output="partial")

    assert await acp_terminal_run("sleep", timeout_sec=0.05) == "partial"
    client.kill_terminal.assert_awaited_once_with(
        session_id="sess-1", terminal_id="term-1"
    )
    client.release_terminal.assert_awaited_once()


async def test_terminal_is_released_when_waiting_fails(acp_turn):
    client = _terminal_client(acp_turn, wait=ConnectionError("client gone"))

    with pytest.raises(ConnectionError, match="client gone"):
        await acp_terminal_run("ls")
    client.release_terminal.assert_awaited_once()


# --- plan -------------------------------------------------------------------


async def test_send_plan_sends_a_plan_update(acp_turn):
    client = acp_turn()
    client.session_update = AsyncMock(return_value=None)

    result = await acp_send_plan(
        [{"content": "Step 1", "priority": "high", "status": "pending"}]
    )

    assert result == "plan sent"
    update = client.session_update.call_args.kwargs["update"]
    assert client.session_update.call_args.kwargs["session_id"] == "sess-1"
    assert isinstance(update, AgentPlanUpdate)
    assert [(e.content, e.priority, e.status) for e in update.entries] == [
        ("Step 1", "high", "pending")
    ]


# --- permission -------------------------------------------------------------


def _permission_client(acp_turn, *outcomes, **turn) -> MagicMock:
    client = acp_turn(**turn)
    client.request_permission = AsyncMock(
        side_effect=[RequestPermissionResponse(outcome=o) for o in outcomes]
    )
    return client


def _selected(option_id: str) -> AllowedOutcome:
    return AllowedOutcome(outcome="selected", option_id=option_id)


@pytest.mark.parametrize(
    "option_id", ["allow_once", "allow_always", "reject_once", "reject_always"]
)
async def test_request_permission_returns_the_chosen_option(acp_turn, option_id):
    client = _permission_client(acp_turn, _selected(option_id))

    choice = await request_permission("run `pytest`", kind="execute")

    assert choice == option_id
    kwargs = client.request_permission.call_args.kwargs
    assert kwargs["session_id"] == "sess-1"
    assert (kwargs["tool_call"].title, kwargs["tool_call"].kind) == (
        "run `pytest`",
        "execute",
    )
    assert [o.kind for o in kwargs["options"]] == [
        "allow_once",
        "allow_always",
        "reject_once",
        "reject_always",
    ]


@pytest.mark.parametrize(
    ("outcome", "choice"),
    [
        (DeniedOutcome(outcome="cancelled"), "cancelled"),
        (_selected("maybe"), "reject_once"),
    ],
    ids=["cancelled", "unknown-option"],
)
async def test_request_permission_without_a_clear_answer(acp_turn, outcome, choice):
    _permission_client(acp_turn, outcome)
    assert await request_permission("edit a.py") == choice


async def test_request_permission_is_shown_on_the_tool_call_that_asks(acp_turn):
    client = _permission_client(acp_turn, _selected("allow_once"), call_id="tc-7")

    await request_permission("run `pytest`", kind="execute")

    sent = client.request_permission.call_args.kwargs["tool_call"]
    assert (sent.tool_call_id, sent.status) == ("tc-7", None)


@pytest.mark.parametrize("answer", ["allow_always", "reject_always"])
async def test_an_always_answer_holds_for_that_exact_action(acp_turn, answer):
    client = _permission_client(
        acp_turn, _selected(answer), _selected(answer), permissions={}, call_id="t"
    )

    first = await request_permission("run `pytest`")
    again = await request_permission("run `pytest`")
    other = await request_permission("run `rm -rf /`")

    assert first == again == other == answer
    assert client.request_permission.await_count == 2


@pytest.mark.parametrize(
    ("option_id", "asks"),
    [("allow_always", 1), ("allow_once", 2)],
    ids=["always-covers-the-key", "once-is-not-kept"],
)
async def test_answers_kept_for_a_key(acp_turn, option_id, asks):
    client = _permission_client(
        acp_turn, _selected(option_id), _selected(option_id), permissions={}
    )

    await request_permission("run `pytest -x`", key="run:pytest")
    await request_permission("run `pytest -k foo`", key="run:pytest")

    assert client.request_permission.await_count == asks


async def test_the_always_options_name_what_they_cover(acp_turn):
    client = _permission_client(
        acp_turn, _selected("allow_once"), _selected("allow_once")
    )

    await request_permission("run `pytest -x`")
    await request_permission("run `pytest -x`", key="every pytest run")

    exact, wider = (
        {o.kind: o.name for o in c.kwargs["options"]}
        for c in client.request_permission.call_args_list
    )
    assert exact == {
        "allow_once": "Allow",
        "allow_always": "Always allow run `pytest -x`",
        "reject_once": "Reject",
        "reject_always": "Always reject run `pytest -x`",
    }
    assert wider["allow_always"] == "Always allow every pytest run"


async def test_tool_step_tells_each_tool_its_own_call():
    seen: list[str | None] = []

    @tool
    async def act() -> str:
        """Act."""
        call = current_tool_call.get()
        seen.append(call.id if call else None)
        return "ok"

    step = ToolStep(registry=ToolRegistry(tools=[act]))
    calls = [
        ToolCall(id=i, function=ToolFunction(name="act", arguments="{}"))
        for i in ("c1", "c2")
    ]
    async for _ in step.run(State(messages=[ToolCallMessage(tool_calls=calls)]), None):
        pass

    assert sorted(seen) == ["c1", "c2"]
    assert current_tool_call.get() is None
