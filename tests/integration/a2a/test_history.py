"""What the model sees on each A2A turn: history rebuilt from the context and referenced tasks."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from ant_ai.a2a.client import A2AClient
from ant_ai.a2a.colony import Colony
from ant_ai.agent.agent import Agent
from ant_ai.core.events import (
    ClarificationNeededEvent,
    ContentDeltaEvent,
    Event,
    FinalAnswerEvent,
)
from ant_ai.core.message import Message
from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.hooks.builtins.history_compression import HistoryCompressionHook
from ant_ai.tools.tool import tool
from ant_ai.workflow import handoff_workflow
from tests.fakes import ScriptedLLM, call
from tests.integration.a2a.hive import (
    STICKY_AGENT_SYS,
    a2a_client,
    drain_loop,
    make_colony,
)
from tests.integration.support import (
    agent_card,
    bound_socket,
    make_text_response,
    make_tool_response,
    port_of,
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


class _SummaryLLM:
    async def ainvoke(self, messages, **_):
        return SimpleNamespace(message=Message(role="assistant", content="SUMMARY"))


@pytest.mark.parametrize("references", ["none", "previous"])
async def test_compression_keeps_the_history_bounded_across_turns(
    scripted_llm, references
):
    seen = _recording(scripted_llm)
    hook = HistoryCompressionHook(llm=_SummaryLLM(), max_messages=4, keep_last=2)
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


@pytest.mark.parametrize("compress", [False, True], ids=["replayed", "compressed"])
async def test_the_agent_handed_to_gets_the_answer_to_its_question_and_later_turns(
    compress,
):
    summariser = HistoryCompressionHook(
        llm=ScriptedLLM(respond=lambda _: "S"), max_messages=4, keep_last=1
    )
    billing_llm = ScriptedLLM(
        call("ask_city", call_id="q"), "Refunded.", "That too.", "Bye."
    )
    billing = Agent(
        name="billing",
        system_prompt="b",
        llm=billing_llm,
        tools=[ask_city],
        hooks=[summariser] if compress else [],
    )
    triage_llm = ScriptedLLM(call("transfer_to_billing", {"note": "order 42"}))
    triage = Agent(
        name="triage", system_prompt="t", llm=triage_llm, tools=[billing.as_handoff()]
    )
    sock = bound_socket()
    colony = Colony()
    colony.agent(
        "triage",
        agent=triage,
        workflow=handoff_workflow(triage, billing),
        card=agent_card("triage", port_of(sock)),
    )
    ctx = str(uuid4())
    async with (
        serving(colony.asgi(agent_name="triage"), sock) as port,
        a2a_client(port) as client,
    ):
        waiting = await _ask(client, "Refund me", context_id=ctx)
        answered = [
            ev
            async for ev in client.send_message(
                "Lugano", context_id=ctx, task_id=waiting
            )
        ]
        later, _ = await _send_turn(client, "And the other one?", context_id=ctx)
        last, _ = await _send_turn(client, "Thanks", context_id=ctx)

    assert [e.content for e in answered if isinstance(e, FinalAnswerEvent)] == [
        "Refunded."
    ]
    assert [e.content for e in later if isinstance(e, FinalAnswerEvent)] == [
        "That too."
    ]
    assert [e.content for e in last if isinstance(e, FinalAnswerEvent)] == ["Bye."]
    assert len(triage_llm.requests) == 1
    assert ("[Conversation summary] S" in billing_llm.requests[-1].contents) is compress
