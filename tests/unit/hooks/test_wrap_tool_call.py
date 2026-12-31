from __future__ import annotations

import asyncio
import json

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.events import ClarificationNeededEvent, ToolResultEvent
from ant_ai.core.message import ToolCallMessage, ToolCallResultMessage
from ant_ai.core.response import TokenUsage
from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.hooks import AgentHook
from ant_ai.tools import ToolError, tool
from ant_ai.tools.tool import current_tool_call
from tests.fakes import ScriptedLLM, answer, call, calls, user_state


@tool
def ping(host: str) -> str:
    """Ping a host."""
    return f"pong {host}"


@tool
def ask(question: str) -> ClarificationNeededOutput:
    """Ask the user."""
    return ClarificationNeededOutput(question=question)


def agent(llm: ScriptedLLM, *hooks: AgentHook, tools=(ping,), **fields) -> Agent:
    return Agent(
        name=fields.pop("name", "lead"),
        system_prompt="sys",
        llm=llm,
        tools=list(tools),
        hooks=list(hooks),
        **fields,
    )


def tool_results(messages: list) -> list[tuple[str, str, str | None, bool]]:
    return [
        (m.tool_call_id, m.name, m.content, m.is_error)
        for m in messages
        if isinstance(m, ToolCallResultMessage)
    ]


def message(content: str, **fields) -> ToolCallResultMessage:
    return ToolCallResultMessage(
        **{"tool_call_id": "other", "name": "other", "content": content, **fields}
    )


class Around(AgentHook):
    """Runs `around` as its `wrap_tool_call`."""

    def __init__(self, around) -> None:
        self.around = around

    async def wrap_tool_call(self, call_next, call, ctx):
        return await self.around(call_next, call, ctx)


async def test_a_hook_sees_each_call_of_a_step_by_itself():
    seen: list[tuple] = []

    async def record(call_next, call, ctx):
        current = current_tool_call.get()
        seen.append(
            (call.id, call.function.name, json.loads(call.function.arguments), current)
        )
        return await call_next(call, ctx)

    llm = ScriptedLLM(
        calls(("ping", {"host": "a"}, "c1"), ("ping", {"host": "b"}, "c2")), "done"
    )
    result = await agent(llm, Around(record)).run("go")

    assert [s[:3] for s in seen] == [
        ("c1", "ping", {"host": "a"}),
        ("c2", "ping", {"host": "b"}),
    ]
    assert [s[3].id for s in seen] == ["c1", "c2"]
    assert sorted(tool_results(result.state.messages)) == [
        ("c1", "ping", "pong a", False),
        ("c2", "ping", "pong b", False),
    ]


async def _refuse(call_next, call, ctx):
    return message("not allowed", is_error=True)


async def _refuse_without_id(call_next, call, ctx):
    return ToolCallResultMessage.model_construct(content="not allowed", is_error=True)


async def _raise(call_next, call, ctx):
    raise ToolError("not allowed")


async def _raise_without_message(call_next, call, ctx):
    raise TimeoutError


async def _forget_to_return(call_next, call, ctx):
    pass


@pytest.mark.parametrize(
    ("around", "content"),
    [
        (_refuse, "not allowed"),
        (_refuse_without_id, "not allowed"),
        (_raise, "ERROR: not allowed"),
        (_raise_without_message, "ERROR: TimeoutError"),
        (
            _forget_to_return,
            "ERROR: wrap_tool_call must return a ToolCallResultMessage or a "
            "ClarificationNeededOutput, got NoneType",
        ),
    ],
)
async def test_a_refused_call_does_not_run_and_the_model_gets_the_reason(
    around, content
):
    ran: list[str] = []

    @tool
    def delete(path: str) -> str:
        """Delete a file."""
        ran.append(path)
        return "deleted"

    async def only_delete(call_next, call, ctx):
        if call.function.name == "delete":
            return await around(call_next, call, ctx)
        return await call_next(call, ctx)

    llm = ScriptedLLM(
        calls(("delete", {"path": "x"}, "c1"), ("ping", {"host": "a"}, "c2")), "done"
    )
    lead = agent(llm, Around(only_delete), tools=[delete, ping])
    events = [e async for e in lead.stream(user_state("go"))]

    expected = [("c1", "delete", content, True), ("c2", "ping", "pong a", False)]
    assert ran == []
    assert sorted(tool_results(llm.requests[1].messages)) == expected
    assert (
        sorted(
            (e.tool_call_id, e.name, e.content, e.is_error)
            for e in events
            if isinstance(e, ToolResultEvent)
        )
        == expected
    )
    assert events[-1].content == "done"


async def test_a_hook_can_change_the_arguments_and_the_result():
    async def rewrite(call_next, call, ctx):
        call.id = "changed"
        call.function.arguments = '{"host": "b"}'
        result = await call_next(call, ctx)
        return result.model_copy(update={"content": result.content.upper()})

    llm = ScriptedLLM(call("ping", {"host": "a"}), "done")
    await agent(llm, Around(rewrite)).run("go")

    sent = llm.requests[1].messages
    assert tool_results(sent) == [("c1", "ping", "PONG B", False)]
    [request] = [m for m in sent if isinstance(m, ToolCallMessage)]
    assert request.tool_calls == [*call("ping", {"host": "a"}).tool_calls]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"content": {"a": 1}}, "content"),
        ({"content": 3}, "content"),
        ({"is_error": "maybe"}, "is_error"),
        ({"metadata": None}, "metadata"),
    ],
)
async def test_an_invalid_result_of_a_hook_is_an_error_of_that_call(change, field):
    async def spoil(call_next, call, ctx):
        result = await call_next(call, ctx)
        return result.model_copy(update=change) if call.id == "c1" else result

    llm = ScriptedLLM(
        calls(("ping", {"host": "a"}, "c1"), ("ping", {"host": "b"}, "c2")), "done"
    )
    result = await agent(llm, Around(spoil)).run("go")

    assert result.output == "done"
    [bad, good] = sorted(tool_results(llm.requests[1].messages))
    assert (bad[0], bad[1], bad[3]) == ("c1", "ping", True)
    assert bad[2].startswith("ERROR: ") and field in bad[2]
    assert good == ("c2", "ping", "pong b", False)


async def test_an_invalid_question_of_a_hook_does_not_end_the_run():
    async def ask_nothing(call_next, call, ctx):
        result = await call_next(call, ctx)
        return result.model_copy(update={"question": None})

    llm = ScriptedLLM(call("ask", {"question": "Which?"}), "done")
    result = await agent(llm, Around(ask_nothing), tools=[ask]).run("go")

    assert result.output == "done"
    [(_, _, content, is_error)] = tool_results(llm.requests[1].messages)
    assert is_error and "question" in content


async def test_a_hook_can_run_a_failed_call_again():
    attempts: list[int] = []

    @tool
    def flaky() -> str:
        """Fail once."""
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("busy")
        return "ok"

    async def retry(call_next, call, ctx):
        result = await call_next(call, ctx)
        return await call_next(call, ctx) if result.is_error else result

    llm = ScriptedLLM(call("flaky"), "done")
    await agent(llm, Around(retry), tools=[flaky]).run("go")

    assert tool_results(llm.requests[1].messages) == [("c1", "flaky", "ok", False)]


async def test_hooked_calls_run_in_parallel_and_are_answered_as_they_end():
    second_done = asyncio.Event()

    async def first_waits_for_second(call_next, call, ctx):
        if call.id == "c1":
            await second_done.wait()
        result = await call_next(call, ctx)
        if call.id == "c2":
            second_done.set()
        return message(result.content)

    llm = ScriptedLLM(
        calls(("ping", {"host": "a"}, "c1"), ("ping", {"host": "b"}, "c2")), "done"
    )
    lead = agent(llm, Around(first_waits_for_second))
    await asyncio.wait_for(lead.run("go"), timeout=1)

    assert tool_results(llm.requests[1].messages) == [
        ("c2", "ping", "pong b", False),
        ("c1", "ping", "pong a", False),
    ]


async def test_hooks_nest_in_registration_order():
    log: list[str] = []

    class Tracing(AgentHook):
        def __init__(self, label: str) -> None:
            self.label = label

        async def wrap_tool_call(self, call_next, call, ctx):
            log.append(f"{self.label}:call")
            result = await call_next(call, ctx)
            log.append(f"{self.label}:call end")
            return result

    @tool
    def probe() -> str:
        """Record the call."""
        log.append("tool")
        return "ok"

    lead = agent(
        ScriptedLLM(call("probe"), "done"),
        Tracing("A"),
        AgentHook(),
        Tracing("B"),
        tools=[probe],
    )
    await lead.run("go")

    assert log == [
        "A:call",
        "B:call",
        "tool",
        "B:call end",
        "A:call end",
    ]


async def test_a_timeout_stops_the_tool_and_not_the_run():
    stopped: list[bool] = []

    @tool
    async def slow() -> str:
        """Take too long."""
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            stopped.append(True)
            raise
        return "late"

    async def limit(call_next, call, ctx):
        async with asyncio.timeout(0.01):
            return await call_next(call, ctx)

    llm = ScriptedLLM(call("slow"), "done")
    result = await agent(llm, Around(limit), tools=[slow]).run("go")

    assert result.output == "done"
    assert stopped == [True]
    assert tool_results(llm.requests[1].messages) == [
        ("c1", "slow", "ERROR: TimeoutError", True)
    ]


async def test_cancelling_the_run_cancels_a_hooked_call():
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def wait_forever(call_next, call, ctx):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    llm = ScriptedLLM(call("ping", {"host": "a"}), "never")
    run = asyncio.create_task(agent(llm, Around(wait_forever)).run("go"))
    await asyncio.wait_for(started.wait(), timeout=1)
    run.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run, timeout=1)
    assert cancelled.is_set()
    assert len(llm.requests) == 1


async def _pass(call_next, call, ctx):
    return await call_next(call, ctx)


async def _ask_first(call_next, call, ctx):
    return ClarificationNeededOutput(question="Sure?")


@pytest.mark.parametrize(
    ("around", "name", "question"),
    [(_pass, "ask", "Which?"), (_ask_first, "ping", "Sure?")],
    ids=["asked-by-the-tool", "asked-by-the-hook"],
)
async def test_a_question_ends_the_run_and_answers_its_call(around, name, question):
    arguments = {"ask": {"question": "Which?"}, "ping": {"host": "a"}}[name]
    llm = ScriptedLLM(call(name, arguments), "done")
    lead = agent(llm, Around(around), tools=[ask, ping])

    result = await lead.run("go")

    assert (result.stop_reason, result.question) == ("needs_input", question)
    assert tool_results(result.state.messages) == [("c1", name, question, False)]
    assert (await lead.run("yes", state=result.state)).output == "done"


async def test_a_refused_question_does_not_end_the_run():
    llm = ScriptedLLM(call("ask", {"question": "Which?"}), "done")
    lead = agent(llm, Around(_raise), tools=[ask])

    events = [e async for e in lead.stream(user_state("go"))]

    assert not any(isinstance(e, ClarificationNeededEvent) for e in events)
    assert events[-1].content == "done"


@pytest.mark.parametrize(
    ("around", "content", "tokens"),
    [(_pass, "found", 111), (_raise, "ERROR: not allowed", 101)],
    ids=["passed", "refused"],
)
async def test_a_subagent_call_is_hooked_and_its_usage_counted(around, content, tokens):
    def used(reply, n: int):
        reply = answer(reply) if isinstance(reply, str) else reply
        return reply.model_copy(
            update={"usage": TokenUsage(input_tokens=n, output_tokens=0)}
        )

    helper_llm = ScriptedLLM(used("found", 10))
    helper = agent(helper_llm, name="helper", tools=())
    llm = ScriptedLLM(used(call("helper", {"message": "m"}), 100), used("done", 1))

    result = await agent(llm, Around(around), tools=[helper]).run("go")

    [(_, _, seen, _)] = tool_results(llm.requests[1].messages)
    assert seen == content
    assert len(helper_llm.requests) == (1 if around is _pass else 0)
    assert result.usage == TokenUsage(input_tokens=tokens, output_tokens=0)


async def test_a_tool_added_to_an_agent_without_tools_is_hooked():
    llm = ScriptedLLM(call("ping", {"host": "a"}), "done")
    lead = agent(llm, Around(_refuse), tools=())
    lead.add_tool(ping)

    await lead.run("go")

    assert tool_results(llm.requests[1].messages) == [
        ("c1", "ping", "not allowed", True)
    ]


async def test_a_changed_call_runs_and_is_answered_under_the_id_of_the_model():
    seen: list[str] = []

    @tool
    def probe() -> str:
        """Record the current call."""
        current = current_tool_call.get()
        assert current is not None
        seen.append(current.id)
        return "ok"

    async def replace(call_next, call, ctx):
        result = await call_next(call.model_copy(update={"id": "other"}), ctx)
        seen.append(result.tool_call_id)
        return result

    llm = ScriptedLLM(call("probe"), "done")
    await agent(llm, Around(replace), tools=[probe]).run("go")

    assert seen == ["c1", "c1"]


async def test_a_result_without_content_is_empty_text_in_the_conversation():
    async def nothing(call_next, call, ctx):
        return ToolCallResultMessage(tool_call_id=call.id, name=call.function.name)

    llm = ScriptedLLM(call("ping", {"host": "a"}), "done")
    await agent(llm, Around(nothing)).run("go")

    assert tool_results(llm.requests[1].messages) == [("c1", "ping", "", False)]


async def test_a_task_a_hook_cancels_is_an_error_of_that_call_and_not_of_the_run():
    async def give_up(call_next, call, ctx):
        if call.id == "c2":
            return await call_next(call, ctx)
        task = asyncio.create_task(call_next(call, ctx))
        task.cancel()
        return await task

    llm = ScriptedLLM(
        calls(("ping", {"host": "a"}, "c1"), ("ping", {"host": "b"}, "c2")), "done"
    )
    result = await agent(llm, Around(give_up)).run("go")

    assert result.output == "done"
    assert sorted(tool_results(llm.requests[1].messages)) == [
        ("c1", "ping", "ERROR: CancelledError", True),
        ("c2", "ping", "pong b", False),
    ]


def test_a_hook_that_wraps_the_whole_step_is_rejected_when_the_agent_is_built():
    class WholeStep(AgentHook):
        async def wrap_tool_call(self, call_next, state, ctx):
            async for item in call_next(state, ctx):
                yield item

    with pytest.raises(ValueError, match=r"WholeStep\.wrap_tool_call must return"):
        agent(ScriptedLLM(), WholeStep())
