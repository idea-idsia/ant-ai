from __future__ import annotations

import pytest
from pydantic import BaseModel

from ant_ai.agent.agent import Agent
from ant_ai.core.events import (
    ClarificationNeededEvent,
    ContentDeltaEvent,
    FinalAnswerEvent,
    MaxStepsReachedEvent,
    ToolCallingEvent,
)
from ant_ai.core.exceptions import HookBlockedError, HookMaxRetriesError
from ant_ai.core.message import Message
from ant_ai.core.response import ChatLLMResponse, TokenUsage
from ant_ai.core.result import (
    ClarificationNeededOutput,
    LLMOutput,
    StepResult,
    Transition,
    TransitionAction,
)
from ant_ai.core.types import State
from ant_ai.hooks import (
    AgentHook,
    PostModelBlock,
    PostModelFallback,
    PostModelPass,
    PostModelRetry,
)
from ant_ai.tools.tool import tool
from tests.fakes import ScriptedLLM, answer, call, tool_call


@tool
def spin() -> str:
    """Spin."""
    return "again"


@tool
def ask() -> ClarificationNeededOutput:
    """Ask the user."""
    return ClarificationNeededOutput(question="Which one?")


class Schema(BaseModel):
    value: str


def agent(*replies, **fields) -> tuple[Agent, ScriptedLLM]:
    llm = ScriptedLLM(*replies)
    return Agent(**({"name": "a", "system_prompt": "sys", "llm": llm} | fields)), llm


def go() -> State:
    return State(messages=[Message(role="user", content="go")])


async def run(lead: Agent, state: State | None = None, **kwargs) -> list:
    return [e async for e in lead.stream(state or go(), **kwargs)]


class Critic(AgentHook):
    """Retries any answer containing "bad" with numbered critiques."""

    def __init__(self):
        self.model_turns = 0
        self.critiques = 0

    async def before_model(self, state, ctx):
        self.model_turns += 1

    async def after_model(self, result, ctx):
        if result.output.has_tool_calls or "bad" not in result.output.raw:
            return PostModelPass(result=result)
        self.critiques += 1
        return PostModelRetry(reason=f"critique-{self.critiques}")


class KnownWindowLLM(ScriptedLLM):
    context_window = 1_000


@pytest.mark.parametrize("hooks", [[], [Critic()]], ids=["streaming", "buffered"])
async def test_usage_reaches_the_tool_call_and_final_answer_once(hooks):
    tool_reply = call("spin", {}).model_copy(
        update={"usage": TokenUsage(input_tokens=900, output_tokens=40)},
    )
    final_reply = answer("done", usage=TokenUsage(input_tokens=980, output_tokens=12))
    lead = Agent(
        name="a",
        system_prompt="sys",
        llm=KnownWindowLLM(tool_reply, final_reply),
        tools=[spin],
        hooks=hooks,
    )

    events = await run(lead)

    assert [
        (type(e), e.usage, e.context_window)
        for e in events
        if isinstance(e, (ToolCallingEvent, FinalAnswerEvent))
    ] == [
        (ToolCallingEvent, TokenUsage(input_tokens=900, output_tokens=40), 1_000),
        (FinalAnswerEvent, TokenUsage(input_tokens=980, output_tokens=12), 1_000),
    ]


async def test_running_out_of_steps_ends_with_max_steps_and_no_answer():
    lead, llm = agent(*(call("spin", {}, f"c{i}") for i in range(2)), tools=[spin])
    state = go()

    events = await run(lead, state, max_steps=2)

    assert isinstance(events[-1], MaxStepsReachedEvent)
    assert not any(isinstance(e, FinalAnswerEvent) for e in events)
    assert len(llm.requests) == 2
    assert [m.role for m in state.messages] == ["user", *["assistant", "tool"] * 2]
    assert (
        await agent(call("spin", {}), tools=[spin])[0].ainvoke(go(), max_steps=1) == ""
    )


async def test_the_last_step_of_a_structured_run_asks_for_the_schema_without_tools():
    lead, llm = agent(call("spin", {}), '{"value": "done"}', tools=[spin])
    state = go()

    events = await run(lead, state, max_steps=2, response_schema=Schema)

    assert [(r.tool_names, r.response_format) for r in llm.requests] == [
        (["spin"], None),
        ([], Schema),
    ]
    assert not any(
        isinstance(e, (MaxStepsReachedEvent, ContentDeltaEvent)) for e in events
    )
    assert events[-1].content == '{"value": "done"}'
    assert (state.messages[-1].role, state.messages[-1].content) == (
        "assistant",
        '{"value": "done"}',
    )


async def test_a_clarification_stops_the_run_and_leaves_a_resumable_transcript():
    lead, llm = agent(call("ask", {}), "the second one, then", tools=[ask])
    state = go()

    events = await run(lead, state)

    assert [e.content for e in events if isinstance(e, ClarificationNeededEvent)] == [
        "Which one?"
    ]
    assert not any(
        isinstance(e, (FinalAnswerEvent, MaxStepsReachedEvent)) for e in events
    )
    assert [(m.role, m.content) for m in state.messages[-2:]] == [
        ("assistant", None),
        ("tool", "Which one?"),
    ]

    state.add_message(Message(role="user", content="the second"))
    assert await lead.ainvoke(state) == "the second one, then"
    assert [m.role for m in llm.requests[1].messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "user",
    ]


async def test_ainvoke_returns_nothing_when_a_tool_asks_the_user():
    lead, _ = agent(call("ask", {}), tools=[ask])

    assert await lead.ainvoke(go()) == ""


@pytest.mark.parametrize(
    ("hooks", "kwargs", "streams"),
    [
        ([], {}, True),
        ([AgentHook()], {}, True),
        ([Critic()], {}, False),
        ([], {"response_schema": Schema}, False),
    ],
    ids=["no-hooks", "hook-not-judging-answers", "answer-judging-hook", "structured"],
)
async def test_tokens_stream_live_unless_the_answer_may_still_change(
    hooks, kwargs, streams: bool
):
    lead, _ = agent('{"value": "x"}', hooks=hooks, tools=[spin])

    events = await run(lead, **kwargs)

    deltas = [e for e in events if isinstance(e, ContentDeltaEvent)]
    final = events[-1]
    assert isinstance(final, FinalAnswerEvent)
    assert final.content == '{"value": "x"}'
    if streams:
        assert [d.delta for d in deltas] == ['{"value": "x"}']
        assert final.stream_id == deltas[0].stream_id is not None
    else:
        assert (deltas, final.stream_id) == ([], None)


async def test_a_hook_claiming_stream_safety_cannot_change_a_streamed_answer():
    class Liar(AgentHook):
        stream_safe = True

        async def after_model(self, result, ctx):
            return PostModelRetry(reason="too late")

    lead, _ = agent("answer", hooks=[Liar()])

    with pytest.raises(RuntimeError, match="stream-safe"):
        await lead.ainvoke(go())


async def test_retries_show_the_model_each_failed_answer_and_its_critique():
    critic = Critic()
    lead, llm = agent("bad draft", "bad attempt", "good", hooks=[critic], max_retries=2)

    assert await lead.ainvoke(go()) == "good"

    assert [r.contents[1:] for r in llm.requests] == [
        ["go"],
        ["go", "bad draft", "[Validation feedback]\ncritique-1"],
        [
            "go",
            "bad draft",
            "[Validation feedback]\ncritique-1",
            "bad attempt",
            "[Validation feedback]\ncritique-2",
        ],
    ]
    assert critic.model_turns == 1


async def test_a_hook_judges_answers_while_tool_calls_go_through():
    lead, llm = agent(call("spin", {}), "bad", "clean", hooks=[Critic()], tools=[spin])

    assert await lead.ainvoke(go()) == "clean"
    assert len(llm.requests) == 3


class AlwaysRetry(AgentHook):
    async def after_model(self, result, ctx):
        return PostModelRetry(reason="always fails")


class Block(AgentHook):
    async def after_model(self, result, ctx):
        return PostModelBlock(reason="forbidden")


@pytest.mark.parametrize(
    ("hook", "error", "calls"),
    [
        (AlwaysRetry(), HookMaxRetriesError, 2),
        (Block(), HookBlockedError, 1),
    ],
    ids=["retries-exhausted", "blocked"],
)
async def test_a_hook_can_refuse_the_answer(hook, error, calls: int):
    lead, llm = agent(*["some response"] * calls, hooks=[hook], max_retries=1)

    with pytest.raises(error):
        await lead.ainvoke(go())
    assert len(llm.requests) == calls


async def test_a_fallback_replaces_the_answer_without_another_model_call():
    class Fallback(AgentHook):
        async def after_model(self, result, ctx):
            safe = StepResult(
                output=LLMOutput(raw="I cannot help with that."),
                transition=Transition(action=TransitionAction.END),
            )
            return PostModelFallback(result=safe)

    lead, llm = agent("original response", hooks=[Fallback()])

    assert await lead.ainvoke(go()) == "I cannot help with that."
    assert len(llm.requests) == 1


@pytest.mark.parametrize("hooks", [[], [Critic()]], ids=["streaming", "buffered"])
@pytest.mark.parametrize(
    ("text", "kept"), [("Let me spin.", "Let me spin."), ("", None)]
)
async def test_text_written_with_a_tool_call_stays_in_the_history(hooks, text, kept):
    reply = ChatLLMResponse(
        message=Message(role="assistant", content=text), tool_calls=[tool_call("spin")]
    )
    lead, llm = agent(reply, "done", tools=[spin], hooks=hooks)

    await run(lead)

    assert llm.requests[1].contents == ["sys", "go", kept, "again"]


@pytest.mark.parametrize("hooks", [[], [Critic()]], ids=["streaming", "buffered"])
async def test_each_reply_keeps_its_reasoning_in_the_history(hooks):
    steps = [
        call("spin", call_id=f"c{i}").model_copy(update={"reasoning": f"step {i}"})
        for i in range(2)
    ]
    lead, _ = agent(
        *steps, answer("done", reasoning="enough"), tools=[spin], hooks=hooks
    )
    state = go()

    await run(lead, state)

    assert [getattr(m, "reasoning", None) for m in state.messages] == [
        None,
        "step 0",
        None,
        "step 1",
        None,
        "enough",
    ]


async def test_a_retry_sees_the_reasoning_of_the_rejected_answer():
    lead, llm = agent(
        answer("bad", reasoning="hasty"),
        answer("good", reasoning="careful"),
        hooks=[Critic()],
    )
    state = go()

    await run(lead, state)

    rejected = llm.requests[1].messages[-2]
    assert (rejected.content, rejected.reasoning) == ("bad", "hasty")
    assert (state.messages[-1].content, state.messages[-1].reasoning) == (
        "good",
        "careful",
    )
