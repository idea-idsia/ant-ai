"""Test doubles shared across the suite.

`ScriptedLLM` stands in for any `ChatLLM`: it answers with scripted
responses and records every request, so a test can drive an `Agent` end to
end and assert on what the model was sent.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ant_ai.core.message import Message, ToolCall, ToolFunction
from ant_ai.core.response import ChatLLMResponse
from ant_ai.core.result import (
    LLMOutput,
    StepResult,
    ToolOutput,
    Transition,
    TransitionAction,
)
from ant_ai.core.types import State
from ant_ai.llm.protocol import ChatLLM

Reply = ChatLLMResponse | str | BaseException
Responder = Callable[["Request"], Reply | Awaitable[Reply]]


@dataclass
class Request:
    """One request the model received."""

    messages: list
    tools: list[dict] | None
    response_format: Any
    ctx: Any

    @property
    def tool_names(self) -> list[str]:
        return [t["function"]["name"] for t in self.tools or []]

    @property
    def contents(self) -> list[str | None]:
        return [getattr(m, "content", None) for m in self.messages]


class ScriptedLLM(ChatLLM):
    """A `ChatLLM` that replies from a script and records each request.

    Each reply is a `ChatLLMResponse`, a string (a plain answer), or an
    exception to raise. Pass `respond` instead of replies to compute each
    reply from the request. Streaming uses the protocol's default, which
    replays the reply as chunks.
    """

    model = "scripted"
    api_key = None
    api_base = None

    def __init__(self, *replies: Reply, respond: Responder | None = None) -> None:
        self.replies: list[Reply] = list(replies)
        self.respond = respond
        self.requests: list[Request] = []

    @property
    def seen(self) -> list[list]:
        """The messages of each request, in order."""
        return [r.messages for r in self.requests]

    async def ainvoke(
        self, messages, *, ctx=None, tools=None, response_format=None
    ) -> ChatLLMResponse:
        request = Request(list(messages), tools, response_format, ctx)
        self.requests.append(request)
        if self.respond is not None:
            reply = self.respond(request)
            if isinstance(reply, Awaitable):
                reply = await reply
        elif self.replies:
            reply = self.replies.pop(0)
        else:
            raise AssertionError(f"ScriptedLLM has no reply for request {request}")
        if isinstance(reply, BaseException):
            raise reply
        return answer(reply) if isinstance(reply, str) else reply


def answer(text: str, **fields: Any) -> ChatLLMResponse:
    """A plain assistant answer."""
    return ChatLLMResponse(message=Message(role="assistant", content=text), **fields)


def call(name: str, arguments: str | dict | None = None, call_id: str = "c1"):
    """An assistant turn that calls one tool."""
    return calls((name, arguments, call_id))


def calls(*specs: tuple[str, str | dict | None, str]) -> ChatLLMResponse:
    """An assistant turn that calls several tools: `(name, arguments, id)` each."""
    return ChatLLMResponse(
        message=Message(role="assistant", content=""),
        tool_calls=[tool_call(*spec) for spec in specs],
    )


def tool_call(
    name: str, arguments: str | dict | None = None, call_id: str = "c1"
) -> ToolCall:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments or {})
    return ToolCall(id=call_id, function=ToolFunction(name=name, arguments=arguments))


def llm_result(raw: str = "", *tool_args: str) -> StepResult:
    """A model step with `raw` text and one tool call per entry of `tool_args`."""
    return StepResult(
        output=LLMOutput(
            raw=raw,
            tool_calls=tuple(
                tool_call("t", args, f"c{i}") for i, args in enumerate(tool_args)
            ),
        ),
        transition=Transition(action=TransitionAction.END),
    )


def tool_result() -> StepResult:
    return StepResult(
        output=ToolOutput(
            results=({"tool_call_id": "c1", "name": "my_tool", "content": "ok"},)
        ),
        transition=Transition(action=TransitionAction.CONTINUE),
    )


def user_state(*contents: str) -> State:
    return State(messages=[Message(role="user", content=c) for c in contents])
