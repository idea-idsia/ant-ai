from __future__ import annotations

from typing import ClassVar

import pytest

from ant_ai.acp.server.sessions import with_tools
from ant_ai.agent import Agent, SubagentTool
from ant_ai.core.events import FinalAnswerEvent, ToolResultEvent
from ant_ai.core.message import Message
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks import AgentHook
from ant_ai.tools import ToolError
from ant_ai.tools.builtins.planning_tool import PlanningTool, PlanStore
from ant_ai.tools.tool import Tool, current_tool_call, tool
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


class Admin(Tool):
    """A class-based tool."""

    def wipe(self) -> str:
        """Wipe."""
        return "wiped"


class Private(Tool):
    """A tool subagents may not have, which registers `inner`."""

    delegable: ClassVar[bool] = False
    inner: Tool

    def bind_to(self, owner) -> Tool:
        return self.inner


@pytest.mark.parametrize(
    ("inner", "registered"),
    [(delete, "delete"), (Admin(), "Admin_wipe")],
    ids=["function", "class-based"],
)
def test_a_private_tool_stays_private_in_an_agent_built_from_another(inner, registered):
    first = lead_with(ScriptedLLM(), Private(inner=inner))
    # A tool named as the private one, not as what it registers, does not clash.
    other = tool(name="Private")(lambda: "ok")

    second = lead_with(ScriptedLLM(), lookup, other, *first.registry.tools)
    third = lead_with(ScriptedLLM(), *second.registry.tools)

    for agent in (second, third):
        assert registered in agent.registry
        assert list(agent.delegable_tools()) == ["lookup", "Private"]
    # The same tool, given as it is, can still be delegated.
    assert list(lead_with(ScriptedLLM(), inner).delegable_tools()) == [registered]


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


class PerCall(AgentHook):
    """Refuses `delete`, rewrites `lookup`, and logs each call and any other hook."""

    def __init__(self) -> None:
        self.log: list[tuple] = []

    async def wrap_tool_call(self, call_next, call, ctx):
        current = current_tool_call.get()
        self.log.append((call.id, call.function.name, current and current.id))
        if call.function.name == "delete":
            raise ToolError("not allowed")
        if call.function.name == "lookup":
            call.function.arguments = '{"key": "other"}'
            result = await call_next(call, ctx)
            return result.model_copy(update={"content": result.content.upper()})
        return await call_next(call, ctx)


def _built_with(llm: ScriptedLLM, hook: AgentHook) -> Agent:
    return lead_with(llm, lookup, delete, SubagentTool(), hooks=[hook])


def _tools_added(llm: ScriptedLLM, hook: AgentHook) -> Agent:
    lead = lead_with(llm, hooks=[hook])
    for t in (lookup, delete, SubagentTool()):
        lead.add_tool(t)
    return lead


@tool
def extra() -> str:
    """A tool of the session."""
    return "extra"


@pytest.mark.parametrize(
    "build",
    [
        _built_with,
        _tools_added,
        lambda llm, hook: with_tools(_built_with(llm, hook), [extra]),
        lambda llm, hook: with_tools(_tools_added(llm, hook), [extra]),
    ],
    ids=["constructor", "add_tool", "acp-constructor", "acp-add_tool"],
)
async def test_the_calls_of_the_subagent_go_through_the_owners_wrap_tool_call(build):
    hook = PerCall()
    llm = ScriptedLLM(
        spawn(["lookup", "delete"]),
        call("delete", {"key": "k"}, "s1"),
        call("lookup", {"key": "k"}, "s2"),
        "sub done",
        "done",
    )

    events = await run(build(llm, hook))

    assert llm.requests[2].contents[-1] == "ERROR: not allowed"
    assert llm.requests[3].contents[-1] == "VALUE OF OTHER"
    assert hook.log == [
        ("c1", "subagent", "c1"),
        ("s1", "delete", "s1"),
        ("s2", "lookup", "s2"),
    ]
    assert results(events) == [("subagent", "sub done", False)]


async def test_the_other_hooks_of_the_owner_do_not_run_in_the_subagent():
    log: list[str] = []

    class Everything(AgentHook):
        async def before_agent(self, state, ctx):
            log.append("before_agent")

        async def after_agent(self, state, ctx):
            log.append("after_agent")

        async def before_model(self, state, ctx):
            log.append("before_model")

        async def after_model(self, result, ctx):
            log.append("after_model")
            return await super().after_model(result, ctx)

        async def wrap_model_call(self, call_next, state, ctx):
            log.append("wrap_model_call")
            async for item in call_next(state, ctx):
                yield item

        async def wrap_tool_call(self, call_next, call, ctx):
            log.append(call.function.name)
            return await call_next(call, ctx)

    llm = ScriptedLLM(spawn(), call("lookup", {"key": "k"}), "k", "done")

    await run(lead_with(llm, lookup, SubagentTool(), hooks=[Everything()]))

    model_step = ["before_model", "wrap_model_call", "after_model"]
    assert log == [
        "before_agent",
        *model_step,
        "subagent",
        "lookup",
        *model_step,
        "after_agent",
    ]


async def test_an_agent_given_as_a_tool_keeps_only_its_own_hooks():
    hook = PerCall()
    helper_llm = ScriptedLLM(call("delete", {"key": "k"}, "s1"), "deleted it")
    helper = Agent(
        name="helper", system_prompt="s", llm=helper_llm, tools=[delete, lookup]
    )
    llm = ScriptedLLM(spawn(["helper"]), call("helper", {"message": "m"}), "ok", "done")

    await run(lead_with(llm, helper, SubagentTool(), hooks=[hook]))

    assert helper_llm.requests[1].contents[-1] == "deleted"
    assert [name for _, name, _ in hook.log] == ["subagent", "helper"]
