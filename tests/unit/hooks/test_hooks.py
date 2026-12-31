from __future__ import annotations

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.events import ContentDeltaEvent, FinalAnswerEvent
from ant_ai.core.exceptions import HookBlockedError
from ant_ai.core.message import Message
from ant_ai.core.result import (
    LLMOutput,
    StepResult,
    ToolOutput,
    Transition,
    TransitionAction,
)
from ant_ai.hooks import (
    AgentHook,
    PostModelBlock,
    PostModelFallback,
    PostModelPass,
    PostModelRetry,
)
from ant_ai.tools.tool import tool
from tests.fakes import ScriptedLLM, call, user_state


def _agent(llm, *hooks: AgentHook, tools=()) -> Agent:
    return Agent(
        name="test-agent",
        system_prompt="sys",
        llm=llm,
        tools=list(tools),
        hooks=list(hooks),
    )


def _end(raw: str) -> StepResult:
    return StepResult(
        output=LLMOutput(raw=raw), transition=Transition(action=TransitionAction.END)
    )


@tool
def ping(host: str) -> str:
    """Ping a host."""
    return f"pong {host}"


class _Tracing(AgentHook):
    """Logs every lifecycle call as `label:method`."""

    def __init__(self, label: str, log: list[str]) -> None:
        self.label, self.log = label, log

    async def before_agent(self, state, ctx):
        self.log.append(f"{self.label}:before_agent")

    async def before_model(self, state, ctx):
        self.log.append(f"{self.label}:before_model")

    async def after_model(self, result, ctx):
        self.log.append(f"{self.label}:after_model")
        return PostModelPass(result=result)

    async def after_agent(self, state, ctx):
        self.log.append(f"{self.label}:after_agent")

    async def wrap_model_call(self, call_next, state, ctx):
        self.log.append(f"{self.label}:model_enter")
        async for item in call_next(state, ctx):
            yield item
        self.log.append(f"{self.label}:model_exit")

    async def wrap_tool_call(self, call_next, state, ctx):
        self.log.append(f"{self.label}:tool_enter")
        async for item in call_next(state, ctx):
            yield item
        self.log.append(f"{self.label}:tool_exit")


async def test_lifecycle_runs_before_hooks_inward_and_after_hooks_outward():
    log: list[str] = []
    llm = ScriptedLLM(respond=lambda _: log.append("llm") or "done")

    answer = await _agent(llm, _Tracing("A", log), _Tracing("B", log)).ainvoke(
        user_state("hi")
    )

    assert answer == "done"
    assert log == [
        "A:before_agent",
        "B:before_agent",
        "A:before_model",
        "B:before_model",
        "A:model_enter",
        "B:model_enter",
        "llm",
        "B:model_exit",
        "A:model_exit",
        "B:after_model",
        "A:after_model",
        "B:after_agent",
        "A:after_agent",
    ]


async def test_wrap_tool_call_wraps_tool_execution_outermost_first():
    log: list[str] = []

    @tool
    def probe() -> str:
        """Record the call."""
        log.append("tool")
        return "ok"

    llm = ScriptedLLM(call("probe"), "done")
    agent = _agent(llm, _Tracing("A", log), _Tracing("B", log), tools=[probe])

    assert await agent.ainvoke(user_state("go")) == "done"
    tool_part = [e for e in log if "tool" in e]
    assert tool_part == [
        "A:tool_enter",
        "B:tool_enter",
        "tool",
        "B:tool_exit",
        "A:tool_exit",
    ]


async def test_wrap_tool_call_can_substitute_the_tool_result():
    class CachedTools(AgentHook):
        async def wrap_tool_call(self, call_next, state, ctx):
            yield StepResult(
                output=ToolOutput(
                    results=(
                        {"tool_call_id": "c1", "name": "ping", "content": "cached"},
                    )
                ),
                transition=Transition(action=TransitionAction.CONTINUE),
            )

    llm = ScriptedLLM(call("ping", {"host": "a"}), "done")
    await _agent(llm, CachedTools(), tools=[ping]).ainvoke(user_state("go"))

    assert "cached" in llm.requests[1].contents
    assert "pong a" not in llm.requests[1].contents


async def test_before_model_can_inject_messages_the_llm_sees():
    class Inject(AgentHook):
        async def before_model(self, state, ctx):
            state.add_message(Message(role="system", content="[injected]"))

    llm = ScriptedLLM("ok")
    await _agent(llm, Inject()).ainvoke(user_state("question"))

    assert "[injected]" in llm.requests[0].contents


async def test_before_agent_can_truncate_history():
    class SlidingWindow(AgentHook):
        async def before_agent(self, state, ctx):
            state.messages = state.messages[-2:]

    llm = ScriptedLLM("done")
    await _agent(llm, SlidingWindow()).ainvoke(user_state("m1", "m2", "m3", "m4"))

    assert llm.requests[0].contents == ["sys", "m3", "m4"]


async def test_wrap_model_call_can_short_circuit_the_llm():
    class Cache(AgentHook):
        async def wrap_model_call(self, call_next, state, ctx):
            yield _end("cached response")

    llm = ScriptedLLM()
    events = [
        e async for e in _agent(llm, Cache()).stream(user_state("hi"), max_steps=1)
    ]

    assert llm.requests == []
    assert isinstance(events[-1], FinalAnswerEvent)
    assert events[-1].content == "cached response"


async def test_block_raises_without_retrying():
    class Block(AgentHook):
        async def after_model(self, result, ctx):
            return PostModelBlock(reason="policy")

    llm = ScriptedLLM("bad", "never")
    with pytest.raises(HookBlockedError):
        await _agent(llm, Block()).ainvoke(user_state("hi"))
    assert len(llm.requests) == 1


async def test_retry_reruns_the_model_with_the_critique_but_not_before_model():
    log: list[str] = []

    class RetryOnce(_Tracing):
        async def after_model(self, result, ctx):
            self.log.append("after_model")
            if self.log.count("after_model") == 1:
                return PostModelRetry(reason="CRITIQUE_MARKER")
            return PostModelPass(result=result)

    llm = ScriptedLLM("first", "second")
    answer = await _agent(llm, RetryOnce("A", log)).ainvoke(
        user_state("q"), max_steps=1
    )

    assert answer == "second"
    assert any("CRITIQUE_MARKER" in (c or "") for c in llm.requests[1].contents)
    assert log.count("A:before_model") == 1
    assert log.count("after_model") == 2


async def test_fallback_returns_the_prebuilt_answer_without_retrying():
    class Fallback(AgentHook):
        async def after_model(self, result, ctx):
            return PostModelFallback(result=_end("safe fallback"))

    llm = ScriptedLLM("original")
    assert await _agent(llm, Fallback()).ainvoke(user_state("hi")) == "safe fallback"
    assert len(llm.requests) == 1


async def test_before_model_fires_once_per_llm_call():
    calls = 0

    class Counting(AgentHook):
        async def before_model(self, state, ctx):
            nonlocal calls
            calls += 1

    llm = ScriptedLLM(call("ping", {"host": "a"}), "done")
    agent = _agent(llm, Counting(), tools=[ping])

    assert await agent.ainvoke(user_state("go"), max_steps=5) == "done"
    assert calls == 2
    assert "pong a" in llm.requests[1].contents


class _NoOverride(AgentHook):
    async def before_agent(self, state, ctx):
        pass


class _Judging(AgentHook):
    async def after_model(self, result, ctx):
        return PostModelPass(result=result)


class _Wrapping(AgentHook):
    async def wrap_model_call(self, call_next, state, ctx):
        async for item in call_next(state, ctx):
            yield item


class _AroundTool(AgentHook):
    async def around_tool(self, call_next, call, ctx):
        return await call_next(call, ctx)


class _DeclaredSafe(_Judging):
    stream_safe = True


@pytest.mark.parametrize(
    ("hook", "streams"),
    [
        (_NoOverride(), True),
        (_Judging(), False),
        (_Wrapping(), False),
        (_AroundTool(), True),
        (_DeclaredSafe(), True),
    ],
    ids=[
        "no-override",
        "after_model",
        "wrap_model_call",
        "around_tool",
        "stream_safe-opt-in",
    ],
)
async def test_live_token_streaming_only_with_stream_safe_hooks(hook, streams):
    events = [
        e async for e in _agent(ScriptedLLM("hello"), hook).stream(user_state("hi"))
    ]

    assert any(isinstance(e, ContentDeltaEvent) for e in events) is streams
    assert events[-1].content == "hello"
