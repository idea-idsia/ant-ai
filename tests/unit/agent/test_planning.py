from __future__ import annotations

from pathlib import Path

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.events import ContentDeltaEvent
from ant_ai.core.message import Message, ToolCallResultMessage
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks.builtins import HistoryCompressionHook
from ant_ai.tools.builtins.planning_tool import PlanningTool
from tests.fakes import ScriptedLLM, call

WRITE = "PlanningTool_write_todos"
PLAN = [
    {"content": "read the code", "status": "completed"},
    {"content": "fix the bug", "status": "in_progress"},
]
CTX = InvocationContext(session_id="s1")


@pytest.fixture(autouse=True)
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Plans are written to .plans in the working directory.
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write(cid: str, todos: list[dict]):
    return call(WRITE, {"todos": todos}, cid)


def agent_with(llm: ScriptedLLM, *hooks, name: str = "a") -> Agent:
    return Agent(
        name=name, system_prompt="sys", llm=llm, hooks=list(hooks), planning=True
    )


def ask(text: str) -> State:
    return State(messages=[Message(role="user", content=text)])


def has_plan(messages) -> bool:
    return any("[Current plan]" in (m.content or "") for m in messages)


async def test_during_the_run_the_plan_is_only_in_the_write_todos_result(in_tmp: Path):
    llm = ScriptedLLM(
        write("c1", PLAN),
        write("c2", [PLAN[0], {"content": "fix the bug", "status": "in_progress"}]),
        "fixed",
    )

    assert (
        await agent_with(llm, name="worker").ainvoke(ask("fix it"), ctx=CTX) == "fixed"
    )

    assert llm.requests[0].tool_names == [WRITE]
    # Nothing is added, so every call starts with the messages of the call before.
    assert not any(has_plan(seen) for seen in llm.seen)
    assert llm.seen[1][: len(llm.seen[0])] == llm.seen[0]
    assert llm.seen[2][: len(llm.seen[1])] == llm.seen[1]
    assert (in_tmp / ".plans" / "worker" / "s1.md").is_file()


async def test_on_the_next_message_the_plan_is_added_at_the_end():
    await agent_with(ScriptedLLM(write("c1", PLAN), "started")).ainvoke(
        ask("fix it"), ctx=CTX
    )

    # A new State with only the next message, from a caller that keeps only the session_id.
    llm = ScriptedLLM("going on")
    state = ask("continue")
    await agent_with(llm).ainvoke(state, ctx=CTX)

    assert llm.requests[0].contents[-1] == (
        "continue\n\n[Current plan]\n- [x] read the code\n- [~] fix the bug"
    )
    assert not has_plan(state.messages)


async def test_two_runs_without_a_context_do_not_share_a_plan():
    await agent_with(ScriptedLLM(write("c1", PLAN), "done")).ainvoke(ask("task one"))
    llm = ScriptedLLM("ok")

    await agent_with(llm).ainvoke(ask("task two"))

    assert not has_plan(llm.seen[0])


async def test_the_plan_is_back_after_history_compression():
    llm = ScriptedLLM(write("c1", PLAN), "done")
    # The write_todos call and its result are summarised before the second call.
    compression = HistoryCompressionHook(
        llm=ScriptedLLM("earlier work, summarised"), max_messages=3, keep_last=0
    )

    await agent_with(llm, compression).ainvoke(ask("task"), ctx=CTX)

    last = llm.seen[-1]
    assert not any(isinstance(m, ToolCallResultMessage) for m in last)
    assert last[1].content.startswith("[Conversation summary]")
    assert last[-1].content.endswith(
        "[Current plan]\n- [x] read the code\n- [~] fix the bug"
    )


async def test_planning_keeps_live_streaming():
    events = [e async for e in agent_with(ScriptedLLM("hi")).stream(ask("x"), ctx=CTX)]

    assert [e.delta for e in events if isinstance(e, ContentDeltaEvent)] == ["hi"]


def test_planning_true_with_a_planning_tool_in_tools_is_refused():
    with pytest.raises(ValueError, match="already registered"):
        Agent(
            name="worker",
            system_prompt="sys",
            llm=ScriptedLLM(),
            tools=[PlanningTool(agent="worker")],
            planning=True,
        )


def test_an_agent_rebuilt_from_its_fields_keeps_one_planning_tool():
    # The ACP adapter rebuilds the agent of a session this way to add MCP tools.
    agent = agent_with(ScriptedLLM(), name="worker")
    rebuilt = agent.model_validate({**dict(agent), "tools": list(agent.tools)})
    assert [t.name for t in rebuilt.registry.tools] == [WRITE]
