"""What the host and the worker in the sandbox say to each other.

One JSON object per line: the worker appends `OutcomeMessage`s to `OUTBOX`, the
host appends `HostMessage`s to `INBOX`, both in the run's directory. Everything
from the worker is untrusted: any process in the sandbox can write to its files.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

from ant_ai.core.message import ToolCall

REQUEST = "request.json"
INBOX = "inbox.jsonl"
OUTBOX = "outbox.jsonl"


class ContextData(BaseModel):
    """An `InvocationContext`."""

    cls: str
    fields: dict[str, Any]


class ServeRequest(BaseModel):
    """What a worker may do, written to `REQUEST` before it starts."""

    models: bool = Field(
        default=False, description="Whether tools may call models from there."
    )


class DefineMessage(BaseModel):
    """Tools to serve, answered like a call."""

    type: Literal["define"] = "define"
    id: str
    tools: str = Field(description="Packed by `shipping.ship`, in base 64.")
    main: str | None = Field(
        default=None, description="Name of the script that the host runs."
    )
    paths: list[str] = Field(
        default_factory=list,
        description="Directories to import from, relative to the project.",
    )


class CallMessage(BaseModel):
    """A tool call, for the worker to run."""

    type: Literal["call"] = "call"
    id: str
    key: str = Field(description="The tool's key in its `DefineMessage`.")
    tool: str = Field(description="Its name, as a class has a tool for each method.")
    args: list[Any] = Field(default_factory=list)
    kwargs: dict[str, Any] = Field(default_factory=dict)
    ctx: ContextData | None = None
    paths: list[str] = Field(
        default_factory=list, description="As in `DefineMessage`, for `ctx`."
    )
    call: ToolCall | None = Field(
        default=None, description="The model's call, for `current_tool_call`."
    )


class CancelMessage(BaseModel):
    """Stop the call `id`."""

    type: Literal["cancel"] = "cancel"
    id: str


class OutcomeMessage(BaseModel):
    """The end of a `CallMessage` or `DefineMessage`: its `value`, `error` or `question`."""

    type: Literal["outcome"] = "outcome"
    id: str
    value: str | None = Field(default=None, description="The result, as JSON.")
    error: str | None = None
    question: str | None = None
    unavailable: bool = Field(
        default=False, description="The tool could not be run: not for the model."
    )


type HostMessage = Annotated[
    DefineMessage | CallMessage | CancelMessage, Field(discriminator="type")
]

worker_message: TypeAdapter[OutcomeMessage] = TypeAdapter(OutcomeMessage)
host_message: TypeAdapter[HostMessage] = TypeAdapter(HostMessage)
