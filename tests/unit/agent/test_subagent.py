from __future__ import annotations

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.events import FinalAnswerEvent, ToolResultEvent
from ant_ai.core.message import Message
from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks.protocol import AgentHook
from ant_ai.tools.tool import Tool, ToolError, tool
from tests.fakes import ScriptedLLM, call


@tool
def spin() -> str:
    """Spin."""
    return "again"


def agent(llm: ScriptedLLM, **kwargs) -> Agent:
    fields = {"name": "sub", "description": "Does a task.", "system_prompt": "s"}
    return Agent(llm=llm, **(fields | kwargs))


async def test_subagent_starts_from_the_task_and_returns_only_its_answer():
    seen_ctx: list[InvocationContext | None] = []

    @tool
    def lookup(key: str, ctx: InvocationContext | None = None) -> str:
        """Look a key up."""
        seen_ctx.append(ctx)
        return f"value of {key}"

    sub_llm = ScriptedLLM(call("lookup", {"key": "k"}), "k is value of k")
    researcher = agent(sub_llm, name="researcher", tools=[lookup])
    lead_llm = ScriptedLLM(call("researcher", {"message": "find k"}), "done")
    lead = Agent(name="lead", system_prompt="lead", llm=lead_llm, tools=[researcher])

    ctx = InvocationContext(session_id="s1")
    state = State(messages=[Message(role="user", content="what is k?")])
    events = [e async for e in lead.stream(state, ctx=ctx)]

    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert [(r.name, r.content, r.is_error) for r in results] == [
        ("researcher", "k is value of k", False)
    ]
    assert isinstance(events[-1], FinalAnswerEvent) and events[-1].content == "done"
    assert sub_llm.requests[0].contents == ["s", "find k"]
    assert not any(getattr(m, "name", None) == "lookup" for m in state.messages)
    assert seen_ctx == [ctx]


def test_the_tool_takes_its_name_and_description_from_the_agent_by_default():
    sub = agent(ScriptedLLM(), name="writer", description="Writes text.")

    default = sub.as_tool()
    custom = sub.as_tool(name="w2", description="Other.")

    assert (default.name, default.description) == ("writer", "Writes text.")
    assert (custom.name, custom.description) == ("w2", "Other.")
    params = default.parameters
    assert (list(params["properties"]), params["required"]) == (
        ["message"],
        ["message"],
    )
    assert "ctx" not in str(params)


async def test_an_agent_given_as_a_tool_becomes_its_default_tool():
    sub_llm = ScriptedLLM()
    sub = agent(sub_llm, name="writer", description="Writes text.")
    given = agent(
        ScriptedLLM(call("writer", {"message": "w"}), "done"), name="g", tools=[sub]
    )
    added = agent(ScriptedLLM(call("writer", {"message": "w"}), "done"), name="a")
    added.add_tool(sub)

    for lead in (given, added):
        assert all(isinstance(t, Tool) for t in lead.registry.tools)
        assert lead.registry["writer"].parameters == sub.as_tool().parameters
        sub_llm.replies.append("written")
        assert (
            await lead.ainvoke(State(messages=[Message(role="user", content="go")]))
            == "done"
        )
    assert [r.contents for r in sub_llm.requests] == [["s", "w"], ["s", "w"]]


@pytest.mark.parametrize(
    "make",
    [
        lambda: agent(ScriptedLLM(), planning=True).as_tool(),
        lambda: agent(
            ScriptedLLM(), name="lead", tools=[agent(ScriptedLLM(), planning=True)]
        ),
    ],
    ids=["as_tool", "in-tools"],
)
def test_an_agent_with_planning_cannot_be_a_tool(make):
    with pytest.raises(ValueError, match="does not keep a plan"):
        make()


def test_a_name_providers_reject_is_refused():
    sub = agent(ScriptedLLM(), name="Code Explorer")

    with pytest.raises(ValueError, match="not valid"):
        sub.as_tool()
    assert sub.as_tool(name="code_explorer").name == "code_explorer"


async def test_running_out_of_steps_is_an_error_raised_after_the_run_is_closed():
    closed: list[str] = []

    class Record(AgentHook):
        async def after_agent(self, state, ctx):
            closed.append("after_agent")

    llm = ScriptedLLM(*(call("spin", {}, f"c{i}") for i in range(2)))
    sub = agent(llm, tools=[spin], hooks=[Record()]).as_tool(max_steps=2)

    with pytest.raises(ToolError, match="stopped after 2 steps"):
        await sub.ainvoke(message="loop")
    assert closed == ["after_agent"]


async def test_a_question_to_the_user_is_an_error_for_the_caller():
    @tool
    def ask() -> ClarificationNeededOutput:
        """Ask the user."""
        return ClarificationNeededOutput(question="Which file?")

    sub = agent(ScriptedLLM(call("ask", {})), tools=[ask]).as_tool()

    with pytest.raises(ToolError, match="needs more information: Which file"):
        await sub.ainvoke(message="fix it")
