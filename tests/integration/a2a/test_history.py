"""What the model sees on each A2A turn: history rebuilt from the context and referenced tasks."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from a2a.types import TaskState

from ant_ai.a2a.client import A2AClient
from ant_ai.a2a.client.connection import AgentClientError
from ant_ai.core.events import (
    ClarificationNeededEvent,
    ContentDeltaEvent,
    Event,
    FinalAnswerEvent,
)
from ant_ai.core.response import TokenUsage
from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.hooks.builtins.history_compression import HistoryCompressionHook
from ant_ai.tools.tool import tool
from tests.fakes import ScriptedLLM, answer, call
from tests.integration.a2a.hive import (
    STICKY_AGENT_SYS,
    a2a_client,
    drain_loop,
    make_colony,
)
from tests.integration.support import (
    make_text_response,
    make_tool_response,
    serving,
    stream_chunk,
)

pytestmark = pytest.mark.a2a

SYSTEM = ("system", STICKY_AGENT_SYS)


async def _send_turn(
    client: A2AClient,
    message: str,
    *,
    context_id: str,
    reference_task_ids: list[str] | None = None,
) -> tuple[list[Event], str]:
    """Send one turn; return its events and its task id."""
    events: list[Event] = [
        ev
        async for ev in client.send_message(
            message, context_id=context_id, reference_task_ids=reference_task_ids
        )
    ]
    task_id = next((e.task_id for e in events if e.task_id), None)
    assert task_id is not None
    return events, task_id


def _transcript(messages: list) -> list[tuple[str, str]]:
    return [(m["role"], m.get("content") or "") for m in messages]


def _all_text(messages: list) -> str:
    return " ".join(m.get("content") or "" for m in messages)


def _recording(scripted_llm, reply=None) -> list[list]:
    """Answer every model call with "Reply N." (or `reply(n, messages)`); record what it saw."""
    seen: list[list] = []

    async def dispatch(*, messages, **_):
        seen.append(list(messages))
        if reply is not None:
            return reply(len(seen), messages)
        return make_text_response(f"Reply {len(seen)}.")

    scripted_llm.install(dispatch)
    return seen


async def _chain(
    client: A2AClient, ctx: str, *questions: str, references: str = "previous"
) -> list[str]:
    """Send `questions` as one conversation, each turn referencing the previous
    one (`"previous"`), every earlier turn oldest first (`"all"`), or none
    (`"none"`)."""
    task_ids: list[str] = []
    for question in questions:
        refs = {"previous": task_ids[-1:], "all": task_ids, "none": []}[references]
        _, task_id = await _send_turn(
            client,
            question,
            context_id=ctx,
            reference_task_ids=list(refs) or None,
        )
        task_ids.append(task_id)
    return task_ids


# --- context and references -----------------------------------------------------


@pytest.mark.parametrize(
    "references",
    ["none", "previous", "all"],
    ids=["context-only", "previous-turn", "every-earlier-turn"],
)
async def test_each_turn_sees_the_whole_conversation_in_order(
    single_agent_hive, scripted_llm, references
):
    seen = _recording(scripted_llm)
    async with a2a_client(single_agent_hive["port"]) as client:
        await _chain(client, str(uuid4()), "Q1", "Q2", "Q3", references=references)

    assert [len(s) for s in seen] == [2, 4, 6]
    assert _transcript(seen[2]) == [
        SYSTEM,
        ("user", "Q1"),
        ("assistant", "Reply 1."),
        ("user", "Q2"),
        ("assistant", "Reply 2."),
        ("user", "Q3"),
    ]


async def test_a_new_context_starts_fresh(single_agent_hive, scripted_llm):
    seen = _recording(scripted_llm)
    async with a2a_client(single_agent_hive["port"]) as client:
        await _chain(client, str(uuid4()), "Earlier turn one.", "Earlier turn two.")
        await _send_turn(client, "New question.", context_id=str(uuid4()))

    assert _transcript(seen[-1]) == [SYSTEM, ("user", "New question.")]


async def test_an_unknown_reference_is_ignored(single_agent_hive, scripted_llm):
    seen = _recording(scripted_llm)
    ctx = str(uuid4())
    async with a2a_client(single_agent_hive["port"]) as client:
        await _send_turn(client, "Earlier turn.", context_id=ctx)
        await _send_turn(
            client, "New question.", context_id=ctx, reference_task_ids=["unknown"]
        )

    assert _transcript(seen[-1]) == [
        SYSTEM,
        ("user", "Earlier turn."),
        ("assistant", "Reply 1."),
        ("user", "New question."),
    ]


async def test_branches_in_their_own_contexts_stay_apart_until_merged(
    single_agent_hive, scripted_llm
):
    seen = _recording(scripted_llm)
    async with a2a_client(single_agent_hive["port"]) as client:
        _, a = await _send_turn(client, "Ancestor.", context_id=str(uuid4()))
        _, b = await _send_turn(
            client, "Branch B.", context_id=str(uuid4()), reference_task_ids=[a]
        )
        _, c = await _send_turn(
            client, "Branch C.", context_id=str(uuid4()), reference_task_ids=[a]
        )
        await _send_turn(
            client, "Merge.", context_id=str(uuid4()), reference_task_ids=[b, c]
        )

    assert "Branch B." not in _all_text(seen[2])

    assert _transcript(seen[3]) == [
        SYSTEM,
        ("user", "Ancestor."),
        ("assistant", "Reply 1."),
        ("user", "Branch B."),
        ("assistant", "Reply 2."),
        ("user", "Branch C."),
        ("assistant", "Reply 3."),
        ("user", "Merge."),
    ]


async def _assert_conversations_are_isolated(port: int, scripted_llm) -> None:
    seen = _recording(scripted_llm)
    async with a2a_client(port) as client:
        await _send_turn(client, "SENTINEL is a secret.", context_id=str(uuid4()))
        await _chain(client, str(uuid4()), "Hello from B.", "What did I say?")

    assert "SENTINEL" not in _all_text(seen[-1])
    assert "Hello from B." in _all_text(seen[-1])


async def test_conversations_are_isolated(single_agent_hive, scripted_llm):
    await _assert_conversations_are_isolated(single_agent_hive["port"], scripted_llm)


@pytest.mark.postgres
async def test_postgres_conversations_are_isolated(pg_hive, scripted_llm):
    await _assert_conversations_are_isolated(pg_hive["port"], scripted_llm)


@pytest.mark.postgres
async def test_postgres_history_survives_a_server_restart(postgres_url, scripted_llm):
    seen = _recording(scripted_llm)
    ctx = str(uuid4())

    async def serve_one_turn(message: str, refs: list[str] | None) -> str:
        colony, _, sock = make_colony(db_url=postgres_url)
        async with (
            serving(colony.asgi(agent_name="sticky"), sock) as port,
            a2a_client(port) as client,
        ):
            _, task_id = await _send_turn(
                client, message, context_id=ctx, reference_task_ids=refs
            )
        await colony.aclose()
        await drain_loop()
        return task_id

    first = await serve_one_turn("Persistent question?", None)
    await serve_one_turn("What did I ask before?", [first])

    assert _transcript(seen[1])[1:3] == [
        ("user", "Persistent question?"),
        ("assistant", "Reply 1."),
    ]


# --- streaming and tool calls ---------------------------------------------------


async def test_a_streamed_answer_lands_in_history_as_one_message(
    streaming_agent_hive, scripted_llm
):
    parts = ["Hel", "lo ", "world"]
    seen: list[list] = []

    async def dispatch(*, messages, stream=False, **_):
        seen.append(list(messages))
        if len(seen) > 1:
            return make_text_response("Got it.")

        async def gen():
            for part in parts:
                yield stream_chunk(part)

        return gen()

    scripted_llm.install(dispatch)
    async with a2a_client(streaming_agent_hive["port"]) as client:
        events, task_id = await _send_turn(client, "Say hello.", context_id="c1")
        await _send_turn(
            client, "What did you say?", context_id="c2", reference_task_ids=[task_id]
        )

    deltas = [e.delta for e in events if isinstance(e, ContentDeltaEvent)]
    finals = [e.content for e in events if isinstance(e, FinalAnswerEvent)]
    assert "".join(deltas) == "Hello world"
    assert len(deltas) >= len(parts)
    assert finals == ["Hello world"]
    assert _transcript(seen[1]) == [
        SYSTEM,
        ("user", "Say hello."),
        ("assistant", "Hello world"),
        ("user", "What did you say?"),
    ]


@tool
def echo(message: str) -> str:
    """Echo the message back."""
    return f"echoed: {message}"


def _tool_call_chunk(call_id: str | None, name: str | None, arguments: str):
    return stream_chunk(
        None,
        [
            SimpleNamespace(
                index=0,
                id=call_id,
                function=SimpleNamespace(name=name, arguments=arguments),
            )
        ],
    )


async def test_a_tool_call_streamed_in_fragments_keeps_its_structure(scripted_llm):
    arguments = '{"message": "hello"}'
    seen: list[list] = []

    async def dispatch(*, messages, stream=False, **_):
        seen.append(list(messages))
        if len(seen) > 1:
            return make_text_response("Echo done.")

        async def gen():
            yield _tool_call_chunk("tc-1", "echo", arguments[:8])
            yield _tool_call_chunk(None, None, arguments[8:])

        return gen()

    scripted_llm.install(dispatch)
    colony, _, sock = make_colony(stream_artifacts=True, tools=[echo])
    async with (
        serving(colony.asgi(agent_name="sticky"), sock) as port,
        a2a_client(port) as client,
    ):
        _, task_id = await _send_turn(client, "Call echo.", context_id="c1")
        await _send_turn(
            client, "What happened?", context_id="c2", reference_task_ids=[task_id]
        )

    history = seen[-1]
    assert [m["role"] for m in history] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    (call,) = history[2]["tool_calls"]
    assert (call["id"], call["function"]["name"], call["function"]["arguments"]) == (
        "tc-1",
        "echo",
        arguments,
    )
    assert history[3]["content"] == "echoed: hello"


# --- compression ----------------------------------------------------------------


@pytest.mark.parametrize("references", ["none", "previous"])
async def test_compression_keeps_the_history_bounded_across_turns(
    scripted_llm, references
):
    seen = _recording(scripted_llm)
    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    hook = HistoryCompressionHook(llm=summariser, max_messages=4, keep_last=2)
    colony, _, sock = make_colony(hooks=[hook])
    async with (
        serving(colony.asgi(agent_name="sticky"), sock) as port,
        a2a_client(port) as client,
    ):
        await _chain(
            client,
            str(uuid4()),
            *[f"Turn {n}." for n in range(8)],
            references=references,
        )

    counts = [len(s) for s in seen]
    assert max(counts) <= 6, counts
    assert "SUMMARY" in _all_text(seen[-1])


def _used(reply, tokens: int):
    reply = answer(reply) if isinstance(reply, str) else reply
    usage = TokenUsage(input_tokens=tokens, output_tokens=1)
    return reply.model_copy(update={"usage": usage})


def _compressing(*replies, respond=None, **options):
    """A colony whose agent compresses from 500 tokens, its LLM and its summariser."""
    llm = ScriptedLLM(*replies, respond=respond)
    summariser = ScriptedLLM(respond=lambda _: "SUMMARY")
    hook = HistoryCompressionHook(
        llm=summariser, max_token_ratio=0.5, context_window=1_000, keep_last=1
    )
    colony, _, sock = make_colony(
        llm=llm, hooks=[hook], tools=[echo, ask_city], **options
    )
    return colony.asgi(agent_name="sticky"), sock, llm, summariser


@pytest.mark.parametrize("stream_artifacts", [False, True])
async def test_the_reported_tokens_of_a_turn_reach_the_next_one(stream_artifacts):
    reasoned = call("echo", {"message": "hi"}).model_copy(update={"reasoning": "why"})
    app, sock, llm, summariser = _compressing(
        _used(reasoned, 100),
        _used("a", 600),
        "b",
        stream_artifacts=stream_artifacts,
    )
    async with serving(app, sock) as port, a2a_client(port) as client:
        ctx = str(uuid4())
        await _send_turn(client, "q" * 400, context_id=ctx)
        assert not summariser.requests
        await _send_turn(client, "q2", context_id=ctx)

    assert len(summariser.requests) == 1
    assert "SUMMARY" in llm.requests[-1].contents[1]


async def test_what_a_turn_compressed_stays_compressed_in_the_next():
    app, sock, llm, summariser = _compressing(
        _used(call("echo", {"message": "1"}, "c1"), 100),
        _used(call("echo", {"message": "2"}, "c2"), 600),
        _used("done", 100),
        "bye",
    )
    async with serving(app, sock) as port, a2a_client(port) as client:
        await _chain(client, str(uuid4()), "q" * 400, "q2")

    assert len(summariser.requests) == 1
    before, after = llm.seen[-2:]
    assert "SUMMARY" in before[1].content
    assert [m.role for m in before] == ["system", "user", "assistant", "tool"]
    assert [m.to_provider_dict() for m in after[: len(before)]] == [
        m.to_provider_dict() for m in before
    ]
    assert [m.content for m in after[len(before) :]] == ["done", "q2"]


_FILLS_THE_CONTEXT = _used(call("echo", {"message": "big"}), 600)
"""A reply after which the next model call of the run compresses first."""


def _seen(llm: ScriptedLLM) -> str:
    """What the model received on its last call, without the system prompt."""
    return " | ".join(c for c in llm.requests[-1].contents[1:] if c)


async def test_a_task_served_while_another_compresses_is_not_lost():
    compressed, release = asyncio.Event(), asyncio.Event()

    async def respond(request):
        last = request.contents[-1]
        if last == "q1":
            return _FILLS_THE_CONTEXT
        if last == "echoed: big":
            compressed.set()
            await release.wait()
            return "a1"
        return f"re: {last}"

    app, sock, llm, summariser = _compressing(respond=respond)
    ctx = str(uuid4())
    async with serving(app, sock) as port, a2a_client(port) as client:
        await _send_turn(client, "q0", context_id=ctx)
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            group.create_task(_send_turn(client, "q1", context_id=ctx))
            await compressed.wait()
            await _send_turn(client, "q2", context_id=ctx)
            release.set()
        await _send_turn(client, "q3", context_id=ctx)

    assert len(summariser.requests) == 1
    assert _seen(llm) == (
        "q2 | re: q2 | [Conversation summary] SUMMARY | echoed: big | a1 | q3"
    )


async def test_a_run_that_fails_after_compressing_keeps_its_summary():
    app, sock, llm, summariser = _compressing(
        "a0", _FILLS_THE_CONTEXT, RuntimeError("boom"), "a2"
    )
    ctx = str(uuid4())
    async with serving(app, sock) as port, a2a_client(port) as client:
        await _send_turn(client, "q0", context_id=ctx)
        with pytest.raises(AgentClientError):
            await _send_turn(client, "q1", context_id=ctx)
        await _send_turn(client, "q2", context_id=ctx)

    assert len(summariser.requests) == 1
    assert _seen(llm) == "[Conversation summary] SUMMARY | echoed: big | q2"


async def test_a_run_canceled_after_compressing_keeps_its_summary():
    compressed = asyncio.Event()
    started: asyncio.Queue[str] = asyncio.Queue()

    async def respond(request):
        last = request.contents[-1]
        if last == "q1":
            return _FILLS_THE_CONTEXT
        if last == "echoed: big":
            compressed.set()
            await asyncio.Event().wait()
        return f"re: {last}"

    app, sock, llm, summariser = _compressing(respond=respond)
    ctx = str(uuid4())
    async with serving(app, sock) as port, a2a_client(port) as client:
        await _send_turn(client, "q0", context_id=ctx)

        async def run() -> None:
            async for event in client.send_message("q1", context_id=ctx):
                if event.task_id:
                    started.put_nowait(event.task_id)

        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            group.create_task(run())
            await compressed.wait()
            canceled = await client.cancel_task(await started.get())
        await _send_turn(client, "q2", context_id=ctx)

    assert canceled.status.state == TaskState.TASK_STATE_CANCELED
    assert len(summariser.requests) == 1
    assert _seen(llm) == "[Conversation summary] SUMMARY | echoed: big | q2"


async def test_a_task_sent_before_answering_a_compressed_one_is_not_lost():
    app, sock, llm, summariser = _compressing(
        "a0", _FILLS_THE_CONTEXT, call("ask_city", {}, "c2"), "a2", "a1", "a3"
    )
    ctx = str(uuid4())
    async with serving(app, sock) as port, a2a_client(port) as client:
        await _send_turn(client, "q0", context_id=ctx)
        waiting = await _ask(client, "q1", context_id=ctx)
        await _send_turn(client, "q2", context_id=ctx)
        async for _ in client.send_message("Lugano", context_id=ctx, task_id=waiting):
            pass
        answering = _seen(llm)
        await _send_turn(client, "q3", context_id=ctx)

    assert len(summariser.requests) == 1
    compressed = "[Conversation summary] SUMMARY | echoed: big | Which city? | Lugano"
    assert answering.endswith(compressed)
    assert "q2 | a2" in answering
    assert _seen(llm) == f"q2 | a2 | {compressed} | a1 | q3"


async def test_an_answer_follows_its_question_when_another_task_summed_it_up():
    app, sock, llm, _ = _compressing(
        call("ask_city", {}), _FILLS_THE_CONTEXT, "a2", "a1", "a3"
    )
    ctx = str(uuid4())
    async with serving(app, sock) as port, a2a_client(port) as client:
        waiting = await _ask(client, "q1", context_id=ctx)
        await _send_turn(client, "q2", context_id=ctx)
        async for _ in client.send_message("Lugano", context_id=ctx, task_id=waiting):
            pass
        answering = _seen(llm)
        await _send_turn(client, "q3", context_id=ctx)

    told = "SUMMARY | echoed: big | a2 | q1 | Which city? | Lugano"
    assert answering == f"[Conversation summary] {told}"
    assert _seen(llm) == f"[Conversation summary] {told} | a1 | q3"


async def test_a_compressed_task_of_another_context_hides_no_earlier_turn():
    app, sock, llm, summariser = _compressing(
        "b0", _FILLS_THE_CONTEXT, "b1", "a0", "a1", "a2"
    )
    ctx, other = str(uuid4()), str(uuid4())
    async with serving(app, sock) as port, a2a_client(port) as client:
        await _send_turn(client, "p0", context_id=other)
        _, task_id = await _send_turn(client, "p1", context_id=other)
        await _send_turn(client, "q0", context_id=ctx)
        await _send_turn(client, "q1", context_id=ctx, reference_task_ids=[task_id])
        first = _seen(llm)
        await _send_turn(client, "q2", context_id=ctx)

    assert len(summariser.requests) == 1
    summed_up = "[Conversation summary] SUMMARY | echoed: big | b1"
    assert first == f"q0 | a0 | {summed_up} | q1"
    assert _seen(llm) == f"q0 | a0 | {summed_up} | q1 | a1 | q2"


# --- clarifications -------------------------------------------------------------


@tool
def ask_city() -> ClarificationNeededOutput:
    """Ask the user which city they mean."""
    return ClarificationNeededOutput(question="Which city?")


def _asks_on(call: int):
    def reply(n: int, _messages):
        if n == call:
            return make_tool_response("ask_city", "{}", call_id=f"tc-{n}")
        return make_text_response(f"Reply {n}.")

    return reply


async def _ask(client: A2AClient, message: str, **kwargs) -> str:
    """Send `message`; the agent asks a question; return the waiting task's id."""
    events = [ev async for ev in client.send_message(message, **kwargs)]
    (asked,) = [e for e in events if isinstance(e, ClarificationNeededEvent)]
    assert asked.content == "Which city?"
    assert asked.task_id
    return asked.task_id


async def test_an_answer_continues_the_task_that_asked(scripted_llm):
    seen = _recording(scripted_llm, _asks_on(2))
    colony, _, sock = make_colony(tools=[ask_city])
    ctx = str(uuid4())
    async with (
        serving(colony.asgi(agent_name="sticky"), sock) as port,
        a2a_client(port) as client,
    ):
        _, first = await _send_turn(client, "My name is Ada.", context_id=ctx)
        waiting = await _ask(
            client, "Weather tomorrow?", context_id=ctx, reference_task_ids=[first]
        )
        events = [
            ev
            async for ev in client.send_message(
                "Lugano", context_id=ctx, task_id=waiting
            )
        ]

    assert [e.content for e in events if isinstance(e, FinalAnswerEvent)] == [
        "Reply 3."
    ]
    assert {e.task_id for e in events if e.task_id} == {waiting}
    text = _all_text(seen[2])
    for said in ("My name is Ada.", "Weather tomorrow?", "Which city?"):
        assert said in text
    assert text.count("Lugano") == 1


async def test_a_new_task_referencing_a_task_that_asked_sees_the_question(
    scripted_llm,
):
    seen = _recording(scripted_llm, _asks_on(1))
    colony, _, sock = make_colony(tools=[ask_city])
    ctx = str(uuid4())
    async with (
        serving(colony.asgi(agent_name="sticky"), sock) as port,
        a2a_client(port) as client,
    ):
        waiting = await _ask(client, "Weather tomorrow?", context_id=ctx)
        await _send_turn(client, "Lugano", context_id=ctx, reference_task_ids=[waiting])

    text = _all_text(seen[1])
    assert "Weather tomorrow?" in text
    assert "Which city?" in text
    assert text.count("Lugano") == 1
