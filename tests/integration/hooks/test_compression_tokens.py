"""When `HistoryCompressionHook` compresses by tokens, seen through whole runs."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from ant_ai.agent.agent import Agent
from ant_ai.core.events import FinalAnswerEvent
from ant_ai.core.message import Message
from ant_ai.core.response import TokenUsage
from ant_ai.core.types import State
from ant_ai.hooks.builtins import (
    HistoryCompressionHook,
    LLMGuardrailHook,
    ToolResultClearingHook,
)
from ant_ai.hooks.protocol import (
    AgentHook,
    PostModelFallback,
    PostModelPass,
    PostModelRetry,
)
from ant_ai.tools.tool import tool
from tests.fakes import ScriptedLLM, answer, call, llm_result

WINDOW = 1_000
"""With a ratio of one half, a conversation is compressed from 500 tokens."""

QUESTION = "q" * 400
"""A tenth of the window: enough to be worth a summary."""


class City(BaseModel):
    name: str


class Buffered(AgentHook):
    """Needs whole responses, so the agent does not stream."""

    async def after_model(self, result, ctx):
        return PostModelPass(result=result)


class OnACopy(AgentHook):
    """Calls the model on a copy of the state."""

    stream_safe = True

    async def wrap_model_call(self, call_next, state, ctx):
        async for item in call_next(state.model_copy(), ctx):
            yield item


class Clears(AgentHook):
    """Sends the model the messages without their tool results."""

    stream_safe = True

    async def wrap_model_call(self, call_next, state, ctx):
        cleared = [
            m.model_copy(update={"content": "cleared"}) if m.role == "tool" else m
            for m in state.messages
        ]
        copy = state.model_copy(update={"messages": cleared})
        async for item in call_next(copy, ctx):
            yield item


class Hides(AgentHook):
    """Shows the model the messages without their tool results."""

    def model_view(self, messages):
        return [
            m.model_copy(update={"content": "hidden"}) if m.role == "tool" else m
            for m in messages
        ]


class Rejects(AgentHook):
    """Gives `decision` for the first response and accepts the others."""

    def __init__(self, decision) -> None:
        self.decisions = [decision]

    async def after_model(self, result, ctx):
        return self.decisions.pop() if self.decisions else PostModelPass(result=result)


@tool
def look() -> str:
    """Look."""
    return "seen"


@tool
def read() -> str:
    """Read."""
    return "x" * 400


def used(reply, tokens: int, output: int = 1, reasoning: int = 0):
    """`reply` as a model that reports `tokens` input tokens."""
    reply = answer(reply) if isinstance(reply, str) else reply
    usage = TokenUsage(
        input_tokens=tokens, output_tokens=output, reasoning_tokens=reasoning
    )
    return reply.model_copy(update={"usage": usage})


def measuring(steps: int, reported: list[int], overhead: int = 0, per_token: int = 4):
    """A model that calls a tool `steps` times and reports the size of its prompt."""

    def respond(request):
        text = sum(len(content or "") for content in request.contents)
        reported.append(overhead + text // per_token)
        done = len(reported) > steps
        reply = "done" if done else call("read", call_id=f"c{len(reported)}")
        return used(reply, reported[-1])

    return ScriptedLLM(respond=respond)


def user(text: str) -> Message:
    return Message(role="user", content=text)


def compressing(*replies, hooks=(), summariser=None, tools=(), llm=None, **options):
    """An agent that compresses, and the LLM that writes its summaries."""
    summariser = summariser or ScriptedLLM(respond=lambda _: "SUMMARY")
    options = {"context_window": WINDOW, "keep_last": 1} | options
    hook = HistoryCompressionHook(llm=summariser, max_token_ratio=0.5, **options)
    lead = Agent(
        system_prompt="s",
        llm=llm or ScriptedLLM(*replies),
        hooks=[*hooks, hook],
        tools=list(tools),
    )
    return lead, summariser


@pytest.mark.parametrize("hooks", [[], [Buffered()], [OnACopy()]])
@pytest.mark.parametrize(
    ("first", "compresses"),
    [
        (used("a", 490), False),
        (used("a", 500), True),
        (used("a", 0), False),
        (answer("a"), False),
        (answer("a" * 2_000), True),
    ],
    ids=["under", "over", "zeros", "unreported-short", "unreported-long"],
)
async def test_the_reported_tokens_decide_and_the_estimate_without_them(
    hooks, first, compresses
):
    lead, summariser = compressing(first, "b", hooks=hooks)

    result = await lead.run(QUESTION)
    assert not summariser.requests
    await lead.run("q2", state=result.state)

    assert bool(summariser.requests) is compresses


async def test_the_reported_tokens_decide_between_the_steps_of_a_run():
    lead, summariser = compressing(used(call("look"), 600), "done", tools=[look])

    await lead.run(QUESTION)

    assert len(summariser.requests) == 1


@pytest.mark.parametrize(("characters", "compresses"), [(300, False), (500, True)])
async def test_messages_added_since_the_last_call_are_estimated(characters, compresses):
    lead, summariser = compressing(used("a", 400), "b")

    result = await lead.run(QUESTION)
    await lead.run("x" * characters, state=result.state)

    assert bool(summariser.requests) is compresses


@pytest.mark.parametrize(
    ("reply", "options", "compresses"),
    [
        (used("a" * 1_000, 200, output=250), {}, False),
        (used("a", 200, output=320), {}, True),
        (used("a", 200, output=320, reasoning=300), {}, False),
        (used("a", 200, output=320, reasoning=300), {"count_reasoning": True}, True),
        (used("a", 600, output=20, reasoning=300), {}, True),
    ],
    ids=[
        "counted-once",
        "counted",
        "without-reasoning",
        "with-reasoning",
        "reasoning-reported-apart",
    ],
)
async def test_the_reported_tokens_of_the_reply_are_counted_once(
    reply, options, compresses
):
    lead, summariser = compressing(reply, "b", **options)

    result = await lead.run(QUESTION)
    await lead.run("q2", state=result.state)

    assert bool(summariser.requests) is compresses


async def test_a_last_step_without_tools_does_not_hide_their_tokens():
    lead, summariser = compressing(
        used(call("look"), 600),
        used('{"name": "Lugano"}', 100),
        "b",
        tools=[look],
        keep_last=4,
    )

    result = await lead.run(QUESTION, max_steps=2, response_schema=City)
    assert not summariser.requests
    await lead.run("q2", state=result.state)

    assert len(summariser.requests) == 1


def _with_judge():
    judge = ScriptedLLM(respond=lambda _: used('{"passed": true, "reason": ""}', 5_000))
    return {"hooks": [LLMGuardrailHook(judge_llm=judge, criteria="polite")]}, "a", {}


def _with_subagent():
    llm = ScriptedLLM(used("found", 5_000))
    helper = Agent(name="helper", system_prompt="s", llm=llm)
    return {"tools": [helper]}, call("helper", {"message": "go"}), {}


def _with_repair():
    return {"tools": [look]}, "It is Lugano", {"response_schema": City}


@pytest.mark.parametrize("case", [_with_judge, _with_subagent, _with_repair])
async def test_only_the_calls_of_the_agent_itself_count(case):
    fields, first, options = case()
    lead, summariser = compressing(
        used(first, 100),
        used('{"name": "Lugano"}', 5_000) if options else used("b", 100),
        *[used("c", 100)] * 2,
        **fields,
    )

    result = await lead.run(QUESTION, **options)
    await lead.run("q2", state=result.state)

    assert result.usage.input_tokens >= 5_000
    assert not summariser.requests


@pytest.mark.parametrize(
    "decision",
    [
        PostModelRetry(reason="No."),
        PostModelFallback(result=llm_result("safe")),
    ],
    ids=["retry", "fallback"],
)
@pytest.mark.parametrize(("tokens", "compresses"), [(100, False), (600, True)])
async def test_a_rejected_reply_does_not_count(decision, tokens, compresses):
    replies = [used("bad", tokens, output=5_000)]
    if isinstance(decision, PostModelRetry):
        replies.append(used("good", 5_600))
    lead, summariser = compressing(*replies, "b", hooks=[Rejects(decision)])

    result = await lead.run(QUESTION)
    await lead.run("q2", state=result.state)

    assert bool(summariser.requests) is compresses


@pytest.mark.parametrize("after", [answer("b"), used("b", 200)])
async def test_a_compressed_conversation_is_not_compressed_again_at_once(after):
    summariser = ScriptedLLM(respond=lambda _: used("SUMMARY", 5_000))
    lead, _ = compressing(used("a", 600), after, "c", "d", summariser=summariser)

    result = await lead.run(QUESTION)
    for question in ("q2", "q3", "q4"):
        result = await lead.run(question, state=result.state)

    assert len(summariser.requests) == 1


def _emptied(state: State) -> State:
    state.messages[0].content = ""
    return state


@pytest.mark.parametrize(
    ("change", "compresses"),
    [
        (lambda state: state, True),
        (lambda state: state.model_copy(deep=True), True),
        (lambda state: State(messages=state.messages), False),
        (lambda state: State(messages=state.messages[-1:]), False),
        (lambda state: state.model_copy(update={"messages": []}), False),
        (_emptied, False),
    ],
    ids=["same", "copied", "rebuilt", "rebuilt-shorter", "cleared", "edited-in-place"],
)
async def test_the_reported_tokens_hold_only_for_the_messages_they_cover(
    change, compresses
):
    lead, summariser = compressing(used("a", 600), "b", keep_last=0)

    result = await lead.run(QUESTION)
    await lead.run("q2", state=change(result.state))

    assert bool(summariser.requests) is compresses


@pytest.mark.parametrize("keep_first", [0, 1])
@pytest.mark.parametrize(
    ("overhead", "per_token", "most"),
    [(0, 4, 5), (4_000, 4, 20), (6_000, 4, 20), (8_000, 4, 20), (6_000, 1, 25)],
    ids=["no-overhead", "near", "over", "nearly-full", "dense-text"],
)
async def test_a_long_run_is_summarised_seldom_and_never_fills_the_window(
    overhead, per_token, most, keep_first
):
    reported: list[int] = []
    lead, summariser = compressing(
        llm=measuring(100, reported, overhead, per_token),
        tools=[read],
        context_window=10_000,
        keep_last=4,
        keep_first=keep_first,
    )

    await lead.run("task", max_steps=101)

    assert len(reported) == 101
    assert 1 <= len(summariser.requests) <= most
    assert max(reported) < 10_000


@pytest.mark.parametrize(("hooks", "compresses"), [([Clears()], False), ([], True)])
async def test_what_a_hook_keeps_from_the_model_does_not_count(hooks, compresses):
    lead, summariser = compressing(
        llm=measuring(8, []), tools=[read], hooks=hooks, keep_last=2
    )

    result = await lead.run("task")

    assert bool(summariser.requests) is compresses
    if not compresses:
        assert sum(len(m.content or "") for m in result.state.messages) > 2_000


@pytest.mark.parametrize(
    ("other", "compresses"),
    [({}, True), ({"tools": [look]}, True), ({"name": "b"}, False)]
    + [({"system_prompt": "t"}, False)],
    ids=["same", "other-tools", "other-name", "other-prompt"],
)
async def test_the_usage_of_another_agent_on_the_same_state_is_dropped(
    other, compresses
):
    lead, summariser = compressing("b")
    first = Agent(
        **{"name": lead.name, "system_prompt": "s"} | other,
        llm=ScriptedLLM(used("a", 600)),
    )
    state = State(messages=[user(QUESTION)])

    await first.ainvoke(state)
    state.add_message(user("q2"))
    await lead.ainvoke(state)

    assert bool(summariser.requests) is compresses


async def test_sessions_that_share_an_agent_do_not_affect_each_other():
    lead, summariser = compressing(used("a", 600), used("a", 100), "b", "b")

    long = await lead.run(QUESTION)
    short = await lead.run(QUESTION)

    await lead.run("q2", state=short.state)
    assert not summariser.requests
    await lead.run("q2", state=long.state)
    assert len(summariser.requests) == 1


async def test_the_reported_tokens_are_not_part_of_a_saved_state():
    lead, _ = compressing(used("a", 600))

    state = (await lead.run(QUESTION)).state

    assert state.context_usage is not None
    assert set(state.model_dump()) == {"messages", "artefacts"}


@pytest.mark.parametrize(
    ("hook_window", "llm_window", "compresses"),
    [(None, 1_000, True), (None, 2_000, False), (2_000, 1_000, False)],
    ids=["llm-small", "llm-large", "hook-wins"],
)
async def test_the_window_is_the_one_given_or_that_of_the_llm_of_the_agent(
    hook_window, llm_window, compresses
):
    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    summariser.context_window = 100_000
    llm = ScriptedLLM(used("a", 600), "b")
    llm.context_window = llm_window
    hook = HistoryCompressionHook(
        llm=summariser, max_token_ratio=0.5, context_window=hook_window, keep_last=1
    )
    lead = Agent(system_prompt="s", llm=llm, hooks=[hook])

    result = await lead.run(QUESTION)
    await lead.run("q2", state=result.state)

    assert bool(summariser.requests) is compresses


async def test_a_hook_shared_by_two_agents_uses_the_window_of_each():
    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    hook = HistoryCompressionHook(llm=summariser, max_token_ratio=0.5, keep_last=1)
    agents = []
    for window in (10_000, 1_000):
        llm = ScriptedLLM(used("a", 600), "b")
        llm.context_window = window
        agents.append(Agent(system_prompt="s", llm=llm, hooks=[hook]))

    summaries = []
    for lead in agents:
        result = await lead.run(QUESTION)
        await lead.run("q2", state=result.state)
        summaries.append(len(summariser.requests))

    assert summaries == [0, 1]


def test_an_agent_is_not_built_when_no_window_is_known():
    summariser = ScriptedLLM()
    summariser.context_window = 1_000
    hook = HistoryCompressionHook(llm=summariser, max_token_ratio=0.5)

    with pytest.raises(ValidationError, match="set context_window on the hook"):
        Agent(system_prompt="s", llm=ScriptedLLM(), hooks=[hook])


@pytest.mark.parametrize(
    ("params", "compresses"),
    [
        ({}, False),
        ({"max_tokens": 300}, False),
        ({"max_tokens": 450}, True),
        ({"max_completion_tokens": 450, "max_tokens": 1}, True),
        ({"max_tokens": WINDOW}, False),
    ],
    ids=["unset", "fits", "too-large", "completion-tokens", "whole-window"],
)
async def test_the_prompt_leaves_room_for_the_max_tokens_of_the_llm(params, compresses):
    llm = ScriptedLLM(used("a", 600), "b")
    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    hook = HistoryCompressionHook(
        llm=summariser, max_token_ratio=0.65, context_window=WINDOW, keep_last=1
    )
    lead = Agent(system_prompt="s", llm=llm, hooks=[hook])
    llm.default_params = params  # also when set after the agent is built

    result = await lead.run(QUESTION)
    await lead.run("q2", state=result.state)

    assert bool(summariser.requests) is compresses


async def test_the_summary_is_made_from_what_the_model_was_sent():
    reported: list[int] = []
    lead, summariser = compressing(
        llm=measuring(200, reported, overhead=4_800),
        tools=[read],
        hooks=[Hides()],
        context_window=10_000,
        keep_last=2,
    )

    result = await lead.run("task", max_steps=201)

    [request] = summariser.requests
    [content] = request.contents
    assert content.count("tool [read]: hidden") > 100
    assert "x" * 400 not in content
    assert result.state.messages[-2].content == "x" * 400


async def test_a_view_must_keep_every_message():
    class Drops(AgentHook):
        def model_view(self, messages):
            return messages[1:]

    lead = Agent(system_prompt="s", llm=ScriptedLLM("a"), hooks=[Drops()])

    with pytest.raises(ValueError, match="model_view of Drops"):
        await lead.run("q")


@pytest.mark.parametrize(("window", "compresses"), [(1_000, True), (2_000, False)])
async def test_the_conversation_has_to_fit_the_summariser_too(window, compresses):
    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    summariser.context_window = window
    lead, _ = compressing(
        used("a", 600), "b", summariser=summariser, context_window=10_000
    )

    result = await lead.run(QUESTION)
    await lead.run("q2", state=result.state)

    assert bool(summariser.requests) is compresses


@pytest.mark.parametrize("send_reasoning", [False, True])
async def test_reasoning_the_llm_sends_back_counts(send_reasoning):
    llm = ScriptedLLM(used("a", 200, output=320, reasoning=300), "b")
    llm.send_reasoning = send_reasoning
    lead, summariser = compressing(llm=llm)

    state = State(messages=[user(QUESTION)])
    [event] = [e async for e in lead.stream(state) if isinstance(e, FinalAnswerEvent)]
    await lead.run("q2", state=state)

    assert event.context_tokens == (520 if send_reasoning else 220)
    assert bool(summariser.requests) is send_reasoning


@pytest.mark.parametrize(("grown", "summaries"), [(650, 1), (800, 2)])
async def test_the_next_summary_waits_until_the_conversation_has_grown(
    grown, summaries
):
    # What is kept already takes 600 of the 1000 tokens after the first summary.
    lead, summariser = compressing(
        used("a", 700), used("b", 600), used("c", grown), "d"
    )

    state = (await lead.run(QUESTION)).state
    for question in ("q2", "q3", "q4"):
        state = (await lead.run(question, state=state)).state

    assert len(summariser.requests) == summaries


async def test_a_limit_of_messages_needs_no_window():
    hook = HistoryCompressionHook(llm=ScriptedLLM(), max_messages=5)
    lead = Agent(system_prompt="s", llm=ScriptedLLM("a"), hooks=[hook])

    assert (await lead.run(QUESTION)).output == "a"


@pytest.mark.parametrize("reported", [True, False])
async def test_clearing_old_results_postpones_summaries(reported):
    @tool
    def fetch() -> str:
        """Fetch a page."""
        return "x" * 400

    replies = iter([call("fetch")] * 12)

    def respond(request):
        reply = next(replies, answer("done"))
        size = sum(len(m.content or "") for m in request.messages) // 4
        return used(reply, size) if reported else reply

    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    clearing = ToolResultClearingHook(min_tokens=100, keep_last=1)
    compression = HistoryCompressionHook(
        llm=summariser, max_token_ratio=0.5, context_window=WINDOW, keep_last=2
    )
    lead = Agent(
        system_prompt="s",
        llm=ScriptedLLM(respond=respond),
        hooks=[clearing, compression],
        tools=[fetch],
    )

    await lead.run("go", max_steps=20)

    assert not summariser.requests


async def test_summaries_fit_the_window_when_old_results_are_cleared():
    reported: list[int] = []
    lead, summariser = compressing(
        llm=measuring(150, reported),
        tools=[read],
        hooks=[ToolResultClearingHook(min_tokens=300, keep_last=1)],
        context_window=2_000,
        keep_last=2,
    )

    result = await lead.run("task", max_steps=151)
    in_run = len(summariser.requests)
    # Without its usage, as when the conversation is rebuilt over A2A.
    await lead.run("q2", state=State(messages=result.state.messages))

    sizes = [len(r.contents[0]) // 4 for r in summariser.requests]
    assert in_run >= 1
    assert max(sizes) <= 2_000
    assert max(reported) <= 2_000
