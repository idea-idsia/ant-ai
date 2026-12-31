from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from ant_ai.agent.agent import Agent
from ant_ai.core.events import ContentDeltaEvent
from ant_ai.core.message import Message, ToolCallMessage, ToolCallResultMessage
from ant_ai.core.types import InvocationContext
from ant_ai.hooks import AgentHook, PostModelPass, PostModelRetry
from ant_ai.hooks.builtins import HistoryCompressionHook, ToolResultClearingHook
from ant_ai.tools.tool import tool
from tests.fakes import ScriptedLLM, call, calls, user_state

NOTE = "[Result cleared. Call the tool again if you need it.]"
SIZE = 100


@tool
def fetch(page: str) -> str:
    """Fetch a page."""
    return page * SIZE


@tool
def rules(page: str) -> str:
    """Read the rules."""
    return page * SIZE


@tool
def ping(page: str) -> str:
    """Answer briefly."""
    return page


def clearing(**settings) -> ToolResultClearingHook:
    """Clears whenever two old results of `SIZE` characters are waiting."""
    return ToolResultClearingHook(
        **{"min_tokens": 2 * SIZE // 4, "keep_last": 1, **settings}
    )


def agent_with(llm: ScriptedLLM, *hooks: AgentHook, **fields) -> Agent:
    return Agent(
        name="a",
        system_prompt="sys",
        llm=llm,
        tools=[fetch, rules, ping],
        hooks=list(hooks),
        **fields,
    )


def fetches(pages: str, name: str = "fetch") -> list:
    """One model turn for each page, calling the tool `name` on it."""
    return [call(name, {"page": p}, f"{name}-{p}") for p in pages]


def results(messages: list) -> str:
    """The results in `messages`, one letter each: that of its page, or `-` if cleared."""
    return "".join(
        "-" if m.content == NOTE else m.content[0]
        for m in messages
        if isinstance(m, ToolCallResultMessage)
    )


async def test_old_results_are_cleared_in_steps():
    llm = ScriptedLLM(*fetches("abcdef"), "done")

    await agent_with(llm, clearing()).ainvoke(user_state("go"))

    assert [results(seen) for seen in llm.seen] == [
        "",
        "a",
        "ab",
        "--c",
        "--cd",
        "----e",
        "----ef",
    ]
    # Between two steps, each call starts with exactly what the one before was sent.
    for before, after in [(0, 1), (1, 2), (3, 4), (5, 6)]:
        assert llm.seen[after][: len(llm.seen[before])] == llm.seen[before]


async def test_the_state_keeps_the_full_results():
    plain, cleared = user_state("go"), user_state("go")

    await agent_with(ScriptedLLM(*fetches("abcd"), "done")).ainvoke(plain)
    llm = ScriptedLLM(*fetches("abcd"), "done")
    await agent_with(llm, clearing()).ainvoke(cleared)

    assert results(llm.seen[-1]) == "--cd"
    assert cleared.messages == plain.messages


async def test_only_the_content_of_a_result_changes():
    llm = ScriptedLLM(*fetches("abc"), "done")
    state = user_state("go")

    await agent_with(llm, clearing()).ainvoke(state)

    sent = llm.seen[-1][1:]
    kept = state.messages[: len(sent)]
    assert [m.model_dump(exclude={"content"}) for m in sent] == [
        m.model_dump(exclude={"content"}) for m in kept
    ]
    assert [m for m in sent if isinstance(m, ToolCallMessage)] == [
        m for m in kept if isinstance(m, ToolCallMessage)
    ]


@pytest.mark.parametrize(
    ("settings", "replies", "expected"),
    [
        ({"keep_last": 3}, fetches("abcde"), "--cde"),
        ({"keep_last": 0}, fetches("abc"), "--c"),
        ({"min_tokens": 1000}, fetches("abcde"), "abcde"),
        (
            {"keep_tools": {"rules"}},
            [*fetches("r", "rules"), *fetches("abc")],
            "r--c",
        ),
        # Results shorter than the note are left alone.
        ({}, [*fetches("p", "ping"), *fetches("abc")], "p--c"),
    ],
    ids=["keep_last", "keep_none", "below_threshold", "keep_tools", "short_results"],
)
async def test_settings(settings, replies, expected):
    llm = ScriptedLLM(*replies, "done")

    await agent_with(llm, clearing(**settings)).ainvoke(user_state("go"))

    assert results(llm.seen[-1]) == expected


async def test_results_of_the_last_calls_are_kept_even_beyond_keep_last():
    parallel = calls(*[("fetch", {"page": p}, p) for p in "abcd"])
    llm = ScriptedLLM(parallel, *fetches("e"), "done")

    await agent_with(llm, clearing()).ainvoke(user_state("go"))

    # Parallel results come in the order they end.
    assert [sorted(results(seen)) for seen in llm.seen] == [
        sorted(r) for r in ["", "abcd", "----e"]
    ]


async def test_the_cleared_part_stays_on_the_next_message_of_the_conversation():
    llm = ScriptedLLM(*fetches("abcd"), "done", *fetches("e"), "done again")
    state = user_state("go")
    await agent_with(llm, clearing()).ainvoke(state)
    state.add_message(Message(role="user", content="go on"))

    # Nothing is kept in the hook, so a new agent goes on where the first one was.
    await agent_with(llm, clearing()).ainvoke(state)

    assert [results(seen) for seen in llm.seen[4:]] == ["--cd", "--cd", "----e"]
    assert llm.seen[5][: len(llm.seen[4])] == llm.seen[4]


async def test_a_retry_is_sent_the_same_results():
    class RetryBad(AgentHook):
        async def after_model(self, result, ctx):
            if result.output.raw == "bad":
                return PostModelRetry(reason="no")
            return PostModelPass(result=result)

    parallel = calls(*[("fetch", {"page": p}, p) for p in "abcd"])
    llm = ScriptedLLM(parallel, "bad", "good")

    await agent_with(llm, clearing(), RetryBad()).ainvoke(user_state("go"))

    # Parallel results come in the order they end.
    assert [sorted(results(seen)) for seen in llm.seen] == [
        sorted(r) for r in ["", "abcd", "abcd"]
    ]


async def test_sessions_that_share_an_agent_do_not_affect_each_other():
    def respond(request):
        task = request.messages[1].content
        done = len(results(request.messages))
        return fetches(task)[done] if done < len(task) else "done"

    async def run(agent: Agent, task: str) -> None:
        await agent.ainvoke(user_state(task), ctx=InvocationContext(session_id=task))

    def seen(llm: ScriptedLLM, task: str) -> list[list]:
        return [s for s in llm.seen if s[1].content == task]

    shared = ScriptedLLM(respond=respond)
    agent = agent_with(shared, clearing())
    await asyncio.gather(run(agent, "abcdef"), run(agent, "xyz"))

    for task in ("abcdef", "xyz"):
        alone = ScriptedLLM(respond=respond)
        await run(agent_with(alone, clearing()), task)
        assert seen(shared, task) == alone.seen


async def test_cleared_results_do_not_count_again():
    llm = ScriptedLLM(*fetches("abcd"), "done")

    # The second hook gets what the first one already cleared.
    await agent_with(llm, clearing(), clearing()).ainvoke(user_state("go"))

    assert [results(seen) for seen in llm.seen] == ["", "a", "ab", "--c", "--cd"]


async def test_replies_still_stream_live():
    answer_seen = asyncio.Event()

    class LiveLLM(ScriptedLLM):
        async def stream(self, messages, **kwargs):
            async for chunk in super().stream(messages, **kwargs):
                yield chunk
            if results(messages) == "--c":
                # The reply ends only once the caller has its text.
                await asyncio.wait_for(answer_seen.wait(), timeout=5)

    llm = LiveLLM(*fetches("abc"), "done")
    async for event in agent_with(llm, clearing()).stream(user_state("go")):
        if isinstance(event, ContentDeltaEvent) and event.delta == "done":
            answer_seen.set()

    assert answer_seen.is_set()
    assert results(llm.seen[-1]) == "--c"


async def test_history_compression_does_not_see_the_cleared_results():
    summariser = ScriptedLLM("SUMMARY")
    llm = ScriptedLLM(*fetches("abcd"), "done")
    compression = HistoryCompressionHook(llm=summariser, max_messages=9, keep_last=2)

    await agent_with(llm, clearing(), compression).ainvoke(user_state("go"))

    assert [results(seen) for seen in llm.seen] == ["", "a", "ab", "--c", "d"]
    request = summariser.seen[0][0].content
    assert request.count(NOTE) == 2
    assert "a" * SIZE not in request
    assert "c" * SIZE in request


async def test_a_plan_whose_result_is_cleared_is_still_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    todos = [{"content": "read " + "x" * SIZE, "status": "in_progress"}]
    llm = ScriptedLLM(
        call("PlanningTool_write_todos", {"todos": todos}, "plan"),
        *fetches("abc"),
        "done",
    )

    await agent_with(llm, clearing(), planning=True).ainvoke(
        user_state("go"), ctx=InvocationContext(session_id="s1")
    )

    assert results(llm.seen[-1]).startswith("-")
    assert "[Current plan]\n- [~] read" in llm.seen[-1][-1].content


@pytest.mark.parametrize("settings", [{"min_tokens": 0}, {"keep_last": -1}])
def test_invalid_settings_are_refused(settings):
    with pytest.raises(ValidationError):
        ToolResultClearingHook(**settings)
