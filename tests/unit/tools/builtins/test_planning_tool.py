from __future__ import annotations

from pathlib import Path

import pytest

from ant_ai.core.types import InvocationContext
from ant_ai.tools.builtins.planning_tool import PlanningTool, PlanStore, Todo
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import ToolError

PLAN = [
    Todo(content="read the code", status="completed"),
    Todo(content="fix the bug", status="in_progress"),
]
RENDERED = "- [x] read the code\n- [~] fix the bug"
CTX = InvocationContext(session_id="s1")
STORE = PlanStore()


@pytest.fixture(autouse=True)
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Plans are written to .plans in the working directory.
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_write_todos_saves_the_plan_in_the_file_of_the_conversation(in_tmp: Path):
    assert PlanningTool(agent="a").write_todos(PLAN, ctx=CTX) == RENDERED

    assert [p.relative_to(in_tmp) for p in in_tmp.rglob("*.md")] == [
        Path(".plans/a/s1.md")
    ]
    assert STORE.read("a", "s1") == RENDERED


@pytest.mark.parametrize(
    ("other_agent", "other_ctx"),
    [("a", InvocationContext(session_id="s2")), ("called", CTX)],
    ids=["other-conversation", "other-agent-same-conversation"],
)
def test_each_agent_and_conversation_keeps_its_own_plan(other_agent, other_ctx):
    PlanningTool(agent="a").write_todos(PLAN, ctx=CTX)
    PlanningTool(agent=other_agent).write_todos([Todo(content="other")], ctx=other_ctx)

    assert STORE.read("a", "s1") == RENDERED
    assert STORE.read(other_agent, other_ctx.session_id) == "- [ ] other"
    assert STORE.read("a", "s3") is None


@pytest.mark.parametrize(
    ("name", "start"),
    [
        ("mario@gmail.com", "mario_gmail_com."),
        ("../../.bashrc", "_______bashrc."),
        ("/etc/passwd", "_etc_passwd."),
        ("", "."),
    ],
)
def test_a_changed_name_stays_readable_and_gets_a_short_hash(name: str, start: str):
    by_session = STORE.path("a", name)
    by_agent = STORE.path(name, "s1")

    assert by_session.parent == Path(".plans", "a")
    assert by_session.name.startswith(start)
    assert len(by_session.stem) == len(start) + 8
    assert by_agent.parent.parent == Path(".plans")


def test_a_plain_name_is_kept_and_two_names_never_share_a_file():
    assert STORE.path("a", "3f2a9c1e-7b4d") == Path(".plans", "a", "3f2a9c1e-7b4d.md")
    assert STORE.path("a", "a b") != STORE.path("a", "a_b")
    # Not even an id written like the changed name of another one.
    changed = STORE.path("a", "a/b")
    assert STORE.path("a", changed.stem) != changed


def test_a_long_session_id_is_cut_and_its_plan_is_kept():
    long_id = "s" * 300
    path = STORE.path("a", long_id)
    assert len(path.name) < 100
    assert path != STORE.path("a", "s" * 301)

    PlanningTool(agent="a").write_todos(PLAN, ctx=InvocationContext(session_id=long_id))

    assert STORE.read("a", long_id) == RENDERED


def test_without_a_context_the_plan_is_only_returned(in_tmp: Path):
    planning = PlanningTool(agent="a")

    assert planning.write_todos(PLAN) == RENDERED
    assert planning.write_todos([]) == "Plan cleared."
    assert not (in_tmp / ".plans").exists()


def test_two_items_in_progress_are_refused_and_the_plan_is_kept():
    planning = PlanningTool(agent="a")
    planning.write_todos(PLAN, ctx=CTX)
    busy = [Todo(content=c, status="in_progress") for c in "ab"]

    with pytest.raises(ToolError, match="only one item"):
        planning.write_todos(busy, ctx=CTX)
    assert STORE.read("a", "s1") == RENDERED


@pytest.mark.parametrize(
    ("todos", "reply"),
    [
        ([], "Plan cleared."),
        (
            [t.model_copy(update={"status": "completed"}) for t in PLAN],
            "- [x] read the code\n- [x] fix the bug\n\n"
            "All items are completed, so the plan is cleared.",
        ),
    ],
    ids=["empty", "all-completed"],
)
def test_a_finished_plan_removes_the_file(todos: list[Todo], reply: str):
    planning = PlanningTool(agent="a")
    planning.write_todos(PLAN, ctx=CTX)

    assert planning.write_todos(todos, ctx=CTX) == reply
    assert STORE.read("a", "s1") is None


def test_the_model_sees_the_todos_but_not_the_context():
    registry = ToolRegistry([PlanningTool(agent="a")])
    [only] = registry.tools
    assert only.name == "PlanningTool_write_todos"
    assert only.wants_context
    assert list(only.parameters["properties"]) == ["todos"]
