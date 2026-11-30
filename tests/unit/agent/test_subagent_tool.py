from __future__ import annotations

import pytest

from ant_ai.agent import Agent, SubagentTool
from ant_ai.core.events import FinalAnswerEvent, ToolResultEvent
from ant_ai.core.message import Message
from ant_ai.core.types import InvocationContext, State
from ant_ai.tools.builtins.planning_tool import PlanningTool, PlanStore
from ant_ai.tools.tool import tool
from tests.fakes import ScriptedLLM, call


@tool
def lookup(key: str) -> str:
    """Look a key up."""
    return f"value of {key}"


@tool
def delete(key: str) -> str:
    """Delete a key."""
    return "deleted"


def spawn(tools=("lookup",), name: str = "finder", call_id: str = "c1"):
    return call(
        "subagent", {"name": name, "task": "find k", "tools": list(tools)}, call_id
    )


def lead_with(llm: ScriptedLLM, *tools, **fields) -> Agent:
    return Agent(
        name="lead", system_prompt="lead", llm=llm, tools=list(tools), **fields
    )


async def run(lead: Agent, ctx: InvocationContext | None = None) -> list:
    state = State(messages=[Message(role="user", content="what is k?")])
    return [e async for e in lead.stream(state, ctx=ctx)]


def results(events: list) -> list[tuple[str, str, bool]]:
    return [
        (e.name, e.content, e.is_error)
        for e in events
        if isinstance(e, ToolResultEvent)
    ]


async def test_the_model_creates_a_subagent_with_some_of_its_tools():
    llm = ScriptedLLM(spawn(), call("lookup", {"key": "k"}), "k is value of k", "done")
    lead = lead_with(llm, lookup, delete, SubagentTool())

    events = await run(lead)

    assert results(events) == [("subagent", "k is value of k", False)]
    assert isinstance(events[-1], FinalAnswerEvent) and events[-1].content == "done"
    assert [r.tool_names for r in llm.requests] == [
        ["lookup", "delete", "subagent"],
        ["lookup"],
        ["lookup"],
        ["lookup", "delete", "subagent"],
    ]
    assert llm.requests[1].contents == [SubagentTool().system_prompt, "find k"]


async def test_a_custom_system_prompt_is_given_to_the_subagent():
    llm = ScriptedLLM(spawn(), "k", "done")

    await run(lead_with(llm, lookup, SubagentTool(system_prompt="Answer in one line.")))

    assert llm.requests[1].contents[0] == "Answer in one line."


async def test_the_subagent_runs_with_the_callers_context():
    seen = []

    @tool
    def whoami(ctx: InvocationContext | None = None) -> str:
        """Return the session."""
        seen.append(ctx)
        return "ok"

    llm = ScriptedLLM(spawn(["whoami"]), call("whoami", {}), "checked", "done")
    ctx = InvocationContext(session_id="s1")

    await run(lead_with(llm, whoami, SubagentTool()), ctx)

    assert seen == [ctx]


@pytest.mark.parametrize(
    ("lead", "asked", "error"),
    [
        (
            lambda llm: lead_with(llm, lookup, SubagentTool()),
            "rm",
            "ERROR: unknown tool 'rm': choose from lookup",
        ),
        (
            lambda llm: lead_with(llm, SubagentTool(), planning=True),
            "subagent",
            "ERROR: unknown tool 'subagent': choose from no tool",
        ),
        (
            lambda llm: lead_with(llm, SubagentTool(), planning=True),
            "PlanningTool_write_todos",
            "ERROR: unknown tool 'PlanningTool_write_todos': choose from no tool",
        ),
        (
            lambda llm: lead_with(
                llm,
                lookup,
                PlanningTool(agent="lead", store=PlanStore()),
                SubagentTool(),
            ),
            "PlanningTool_write_todos",
            "ERROR: unknown tool 'PlanningTool_write_todos': choose from lookup",
        ),
    ],
    ids=["unknown", "subagent-tool", "planning-true", "planning-tool-given"],
)
async def test_a_tool_the_subagent_may_not_have_is_refused(
    lead, asked: str, error: str
):
    llm = ScriptedLLM(spawn([asked]), "ok")

    events = await run(lead(llm), InvocationContext(session_id="s1"))

    assert results(events) == [("subagent", error, True)]
    assert len(llm.requests) == 2


async def test_tools_added_later_follow_the_same_rules():
    llm = ScriptedLLM(
        spawn(["PlanningTool_write_todos"]), spawn(call_id="c2"), "k", "done"
    )
    lead = Agent(name="lead", system_prompt="lead", llm=llm)
    lead.add_tool(SubagentTool())
    lead.add_tool(PlanningTool(agent="lead", store=PlanStore()))
    lead.add_tool(lookup)

    events = await run(lead)

    assert results(events) == [
        (
            "subagent",
            "ERROR: unknown tool 'PlanningTool_write_todos': choose from lookup",
            True,
        ),
        ("subagent", "k", False),
    ]
    assert llm.requests[2].tool_names == ["lookup"]


async def test_a_name_freed_by_a_subagent_tool_can_be_delegated_again():
    llm = ScriptedLLM(spawn(), "k", "done")
    lead = lead_with(llm, SubagentTool(), SubagentTool(name="lookup"))
    lead.registry.remove("lookup")
    lead.add_tool(lookup)

    events = await run(lead)

    assert results(events) == [("subagent", "k", False)]


async def test_name_and_step_budget_can_be_changed():
    llm = ScriptedLLM(
        call("helper", {"name": "s", "task": "spin", "tools": ["lookup"]}),
        *(call("lookup", {"key": "k"}, f"s{i}") for i in range(2)),
        "done",
    )
    lead = lead_with(llm, lookup, SubagentTool(name="helper", max_steps=2))

    events = await run(lead)

    [(name, content, is_error)] = results(events)
    assert (name, is_error) == ("helper", True)
    assert "stopped after 2 steps" in content


def test_the_model_sees_name_task_and_tools():
    params = lead_with(ScriptedLLM(), SubagentTool()).registry["subagent"].parameters
    assert list(params["properties"]) == ["name", "task", "tools"]
    assert params["required"] == ["name", "task", "tools"]
