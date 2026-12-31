from __future__ import annotations

import asyncio
import time

import pytest
from pydantic import BaseModel, ValidationError

from ant_ai.agent.agent import Agent
from ant_ai.core.exceptions import NoAnswerError
from ant_ai.core.message import Message
from ant_ai.core.response import TokenUsage
from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.core.types import InvocationContext, State
from ant_ai.hooks.builtins.history_compression import HistoryCompressionHook
from ant_ai.hooks.builtins.llm_guardrail import LLMGuardrailHook
from ant_ai.hooks.protocol import AgentHook
from ant_ai.tools.tool import tool
from tests.fakes import ScriptedLLM, answer, call, calls


class City(BaseModel):
    name: str


class Trip(State):
    budget: int = 0
    stops: list[str] = []


@tool
def spin() -> str:
    """Spin."""
    return "again"


@tool
def ask(question: str) -> ClarificationNeededOutput:
    """Ask the user."""
    return ClarificationNeededOutput(question=question)


def agent(*replies, name: str = "lead", **fields) -> Agent:
    return Agent(name=name, system_prompt="s", llm=ScriptedLLM(*replies), **fields)


def used(reply, tokens: int):
    """`reply` as a model that reports `tokens` input tokens and one output token."""
    reply = answer(reply) if isinstance(reply, str) else reply
    usage = TokenUsage(input_tokens=tokens, output_tokens=1)
    return reply.model_copy(update={"usage": usage})


def user(text: str) -> Message:
    return Message(role="user", content=text)


@pytest.mark.parametrize(
    "prompt",
    ["hi", [user("hi")], State(messages=[user("hi")])],
    ids=["text", "messages", "state"],
)
async def test_a_run_takes_text_messages_or_a_state(prompt):
    ctx = InvocationContext(session_id="s1")
    lead = agent("hello")

    result = await lead.run(prompt, ctx=ctx)

    assert (result.output, result.stop_reason, result.question) == (
        "hello",
        "answer",
        None,
    )
    assert [m.content for m in result.state.messages] == ["hi", "hello"]
    assert lead.llm.requests[0].ctx == ctx


async def test_a_conversation_continues_from_a_result_without_changing_it():
    lead = agent("sunny", "rain", "snow")
    first = await lead.run("Today?", state=Trip(budget=5))

    second = await lead.run("Tomorrow?", state=first.state)
    await lead.run("Next week?", state=first.state)

    assert [m.content for m in first.state.messages] == ["Today?", "sunny"]
    assert isinstance(second.state, Trip) and second.state.budget == 5
    assert [r.contents[1:] for r in lead.llm.requests] == [
        ["Today?"],
        ["Today?", "sunny", "Tomorrow?"],
        ["Today?", "sunny", "Next week?"],
    ]


@pytest.mark.parametrize("as_prompt", [True, False], ids=["prompt", "state"])
async def test_changes_made_during_a_run_do_not_reach_the_state_it_started_from(
    as_prompt,
):
    class AddStop(AgentHook):
        async def before_agent(self, state, ctx):
            state.stops.append("Lugano")
            state.artefacts[0]["seen"] = True
            state.messages[0].content = "changed"

    start = Trip(messages=[user("go")], stops=["Bern"], artefacts=[{}])
    before = start.model_copy(deep=True)
    lead = agent("done", hooks=[AddStop()])

    result = await (lead.run(start) if as_prompt else lead.run("now", state=start))

    assert start == before
    assert isinstance(result.state, Trip)
    assert result.state.stops == ["Bern", "Lugano"]


async def test_two_conversations_at_once_are_refused():
    with pytest.raises(TypeError, match="either as `prompt` or as `state`"):
        await agent().run(State(), state=State())


@pytest.mark.parametrize("tools", [[], [spin]], ids=["no-tools", "tools"])
async def test_the_output_is_an_instance_of_the_schema(tools):
    result = await agent('{"name": "Lugano"}', tools=tools).run(
        "Where?", response_schema=City
    )

    assert result.output == City(name="Lugano")


async def test_an_answer_that_does_not_match_the_schema_raises():
    with pytest.raises(ValidationError):
        await agent("Lugano").run("Where?", response_schema=City)


async def test_running_out_of_steps_is_told_apart_from_an_answer():
    result = await agent(call("spin"), tools=[spin]).run("go", max_steps=1)

    assert (result.stop_reason, result.question) == ("max_steps", None)
    with pytest.raises(NoAnswerError, match="all its steps") as exc:
        _ = result.output
    assert exc.value.stop_reason == "max_steps"


async def test_questions_to_the_user_are_in_the_result_and_can_be_answered():
    asks = calls(
        ("ask", {"question": "Which env?"}, "c1"), ("ask", {"question": "When?"}, "c2")
    )
    lead = agent(asks, "deployed", tools=[ask])

    result = await lead.run("deploy")

    assert result.stop_reason == "needs_input"
    assert sorted((result.question or "").split("\n")) == ["When?", "Which env?"]
    with pytest.raises(NoAnswerError, match=r"Which env\?"):
        _ = result.output
    resumed = await lead.run("prod, now", state=result.state)
    assert resumed.output == "deployed"


@pytest.mark.parametrize(
    ("reply", "kwargs", "stop_reason", "question"),
    [
        (call("spin"), {"max_steps": 1}, "max_steps", None),
        (call("ask", {"question": "Which?"}), {}, "needs_input", "Which?"),
    ],
    ids=["max-steps", "question"],
)
def test_invoke_raises_when_the_run_ends_without_an_answer(
    reply, kwargs, stop_reason, question
):
    with pytest.raises(NoAnswerError) as exc:
        agent(reply, tools=[spin, ask]).invoke(State(messages=[user("go")]), **kwargs)

    assert (exc.value.stop_reason, exc.value.question) == (stop_reason, question)


async def test_usage_is_unknown_when_the_model_does_not_report_it():
    assert (await agent("hi").run("hi")).usage is None


async def test_usage_adds_up_the_calls_of_one_run_only():
    lead = agent(
        used(call("spin"), 10), used("done", 20), used("again", 5), tools=[spin]
    )

    first = await lead.run("go")
    second = await lead.run("again", state=first.state)

    assert first.usage == TokenUsage(input_tokens=30, output_tokens=2)
    assert second.usage == TokenUsage(input_tokens=5, output_tokens=1)


async def test_usage_includes_subagents_at_any_depth_even_when_they_fail():
    deep = agent(used("found", 1), name="deep")
    middle = agent(
        used(call("deep", {"message": "m"}), 10),
        used("ok", 20),
        name="middle",
        tools=[deep],
    )
    stuck = agent(used(call("spin"), 100), name="stuck", tools=[spin])
    delegate = calls(
        ("middle", {"message": "m"}, "c1"), ("stuck", {"message": "m"}, "c2")
    )
    lead = agent(
        used(delegate, 1000),
        used("done", 2000),
        tools=[middle, stuck.as_tool(max_steps=1)],
    )

    result = await lead.run("go")

    assert result.usage == TokenUsage(input_tokens=3131, output_tokens=6)


async def test_a_run_inside_a_tool_counts_for_both_runs():
    helper = agent(used("42", 7), name="helper")
    inner = []

    @tool
    def compute() -> str:
        """Compute."""
        inner.append(helper.run_sync("compute"))
        return inner[0].output

    @tool
    async def compute_async() -> str:
        """Compute."""
        return await asyncio.to_thread(compute.invoke)

    lead = agent(
        used(call("compute_async"), 10), used("done", 20), tools=[compute_async]
    )

    result = await lead.run("go")

    assert inner[0].usage == TokenUsage(input_tokens=7, output_tokens=1)
    assert result.usage == TokenUsage(input_tokens=37, output_tokens=3)


async def test_usage_counts_runs_in_parallel_threads(monkeypatch):
    add = TokenUsage.__add__

    def slow_add(self, other):
        time.sleep(0.02)
        return add(self, other)

    monkeypatch.setattr(TokenUsage, "__add__", slow_add)

    @tool
    def compute(tokens: int) -> str:
        """Compute."""
        return agent(used("42", tokens), name="helper").run_sync("compute").output

    parallel = calls(*(("compute", {"tokens": 10**i}, f"c{i}") for i in range(4)))
    lead = agent(used(parallel, 10_000), used("done", 20_000), tools=[compute])

    result = await lead.run("go")

    assert result.usage == TokenUsage(input_tokens=31_111, output_tokens=6)


async def test_usage_includes_the_guardrail_judge_and_the_compression_summary():
    judge = ScriptedLLM(used('{"passed": true, "reason": ""}', 100))
    summariser = ScriptedLLM(used("summary", 1000))
    lead = agent(
        used("fine", 1),
        hooks=[
            LLMGuardrailHook(judge_llm=judge, criteria="polite"),
            HistoryCompressionHook(llm=summariser, max_messages=2, keep_last=1),
        ],
    )

    result = await lead.run(
        [user("a"), Message(role="assistant", content="b"), user("c")]
    )

    assert result.usage == TokenUsage(input_tokens=1101, output_tokens=3)


async def test_usage_of_a_repaired_structured_answer_includes_the_repair():
    lead = agent(used("It is Lugano", 3), used('{"name": "Lugano"}', 4), tools=[spin])

    result = await lead.run("Where?", response_schema=City)

    assert result.output == City(name="Lugano")
    assert result.usage == TokenUsage(input_tokens=7, output_tokens=2)


def test_run_sync_runs_the_agent():
    assert agent("hello").run_sync("hi").output == "hello"


async def test_run_sync_inside_a_running_event_loop_is_refused():
    with pytest.raises(RuntimeError, match=r"Use `await run\("):
        agent("unused").run_sync("hi")
